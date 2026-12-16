"""Příkazová řádka (smoke test, dávkové zpracování).

  python -m alphagen_studio.cli check
  python -m alphagen_studio.cli plan  vstup.mp4 [--long-side 960]
  python -m alphagen_studio.cli run   vstup.mp4 [--in 0 --out 49 --long-side 768 --segment 49 --formats prores4444,matte_png]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

from .backend.client import check_environment
from .config import AppSettings
from .engine import Engine, JobListener, JobSettings
from .export import FORMAT_LABELS
from .gpu import list_gpus, ram_info, recommend
from .logging_setup import setup_logging
from .models import ENGINES, ModelManager
from .segmentation import compute_geometry, plan_segments
from .video_io import probe


class PrintListener(JobListener):
    def __init__(self) -> None:
        self.done = threading.Event()
        self.ok = False
        self.report: dict = {}

    def log(self, level, msg):
        if level != "PROGRESS":
            print(f"[{level}] {msg}", flush=True)

    def stage(self, text):
        print(f"== {text}", flush=True)

    def progress(self, done, total, eta_s, detail):
        eta = f", ~{eta_s / 60:.1f} min left" if eta_s else ""
        print(f"   {done}/{total} {detail}{eta}", flush=True)

    def finished(self, report):
        self.ok, self.report = True, report
        print(json.dumps(report, indent=2, ensure_ascii=False))
        self.done.set()

    def failed(self, message, kind, suggestions):
        print(f"!! ERROR ({kind}): {message}", flush=True)
        for s in suggestions:
            print(f"   → {s}")
        self.done.set()


class JsonListener(PrintListener):
    """Jeden JSON na řádek s prefixem ``@@AGE`` – pro panel v After Effects (a jiné nadstavby)."""

    def _emit(self, **ev) -> None:
        print("@@AGE " + json.dumps(ev, ensure_ascii=False), flush=True)

    def log(self, level, msg):
        if level != "PROGRESS":
            self._emit(ev="log", level=level, msg=msg)

    def stage(self, text):
        self._emit(ev="stage", text=text)

    def progress(self, done, total, eta_s, detail):
        self._emit(ev="progress", done=done, total=total, eta=eta_s, detail=detail)

    def finished(self, report):
        self.ok, self.report = True, report
        self._emit(ev="finished", report=report)
        self.done.set()

    def failed(self, message, kind, suggestions):
        self._emit(ev="failed", message=message, kind=kind, suggestions=list(suggestions))
        self.done.set()


def _apply_overrides(js: JobSettings, o: dict) -> None:
    """Přepíše jen uvedené hodnoty (matte/export po položkách) – zbytek zůstane z profilu."""
    from dataclasses import fields

    from .postprocess import MatteSettings

    for k in ("long_side", "segment_frames", "overlap", "seed", "quantization", "offload", "vae",
              "auto_despill", "scene_cuts", "engine", "sam_prompt", "sam_edge"):
        if k in o and o[k] is not None:
            setattr(js, k, o[k])
    names = {f.name for f in fields(MatteSettings)}
    for k, v in (o.get("matte") or {}).items():
        if k in names:
            setattr(js.matte, k, v)
    from .export import ExportSettings

    names = {f.name for f in fields(ExportSettings)}
    for k, v in (o.get("export") or {}).items():
        if k in names:
            setattr(js.export, k, v)


def _libs_ok(s: AppSettings, engine: str) -> bool:
    need = {"sam3": "timm", "videomama": "diffusers"}.get(engine)
    return need is None or (s.sam_deps_path() / need).exists()


def cmd_info(s: AppSettings) -> int:
    """JSON pro nadstavby (panel v AE): verze, GPU, RAM, modely, prostředí, profily, formáty."""
    from . import __version__
    from .profiles import PROFILES

    gpus = list_gpus()
    avail, total = ram_info()
    mm = ModelManager(s)
    env = check_environment(s.ltx_python_path())
    out = {
        "version": __version__, "ram_free_gb": round(avail, 1), "ram_total_gb": round(total, 1),
        "gpus": [{"index": g.index, "label": g.label(), "total_gb": round(g.total_gb, 1)} for g in gpus],
        "engines": {e: {"label": n, "ok": mm.all_present(e) and _libs_ok(s, e)}
                    for e, n in ENGINES.items()},
        "models_ok": mm.all_present(), "missing": [m["label"] for m in mm.status() if not m["size_ok"]],
        "env_ok": bool(env.get("ok")), "ffmpeg": bool(s.ffmpeg_path()),
        "profiles": [{"key": p.key, "name": p.name, "description": p.description} for p in PROFILES], "formats": FORMAT_LABELS, "output_dir": s.output_dir,
    }
    print("@@AGE " + json.dumps({"ev": "info", **out}, ensure_ascii=False), flush=True)
    return 0


def cmd_download(s: AppSettings, engine: str) -> int:
    mm = ModelManager(s)
    last = [0.0]

    def show(key, done, total, speed):
        if time.time() - last[0] > 2 or done == total:
            last[0] = time.time()
            print(f"   {key}: {done / 1e6:.0f} / {total / 1e6:.0f} MB, {speed / 1e6:.0f} MB/s", flush=True)

    for f in mm.missing(engine):
        print(f"Downloading {f.label} ({f.size / 1e6:.0f} MB) ...", flush=True)
        mm.download(f, None, show)
    print(f"{ENGINES[engine]}: ready")
    return 0


def cmd_estimate(s: AppSettings, a) -> int:
    """Odhad času (z měření na tomto PC) a stav cache pro panel v AE – bez spuštění modelu."""
    from .engine import MatteCache
    from .profiles import apply_profile

    info = probe(a.input, s.ffprobe_path())
    js = JobSettings(in_frame=a.in_frame, out_frame=a.out, gpu_index=a.gpu, engine=a.engine, sam_prompt=a.prompt)
    g = {x.index: x for x in list_gpus()}.get(a.gpu)
    apply_profile(js, a.profile or "fast", info.width, info.height, g, ram_info()[1])
    if a.settings_json:
        _apply_overrides(js, json.loads(open(a.settings_json, encoding="utf-8").read()))
    eng = Engine(s)
    eng.gpu_total_gb = g.total_gb if g else 0.0
    geo, segs, job_dir, total, _ = eng.plan_job(info, js)
    cache = MatteCache(job_dir, segs, geo, total) if job_dir.exists() else None
    todo = [sg for k, sg in enumerate(segs) if not (cache and cache.segment_ready(k))]
    sec = eng.estimate_seconds(geo, todo, js.vae, a.gpu) if todo else 0.0
    if sec is not None and not todo:
        sec = 0.0
    export = total * geo.src_w * geo.src_h / 1e6 * 0.012  # export ~0,012 s na Mpx snímku (měřeno, 4070 Ti PC)
    print("@@AGE " + json.dumps({"ev": "estimate", "seconds": None if sec is None else round(sec + export, 1),
                                 "cached": not todo, "segments": len(segs), "todo": len(todo), "frames": total,
                                 "work": f"{geo.work_w}x{geo.work_h}"}), flush=True)
    return 0


def cmd_check(s: AppSettings) -> int:
    print("FFmpeg :", s.ffmpeg_path() or "NOT FOUND")
    print("FFprobe:", s.ffprobe_path() or "NOT FOUND")
    gpus = list_gpus()
    avail, total = ram_info()
    print(f"RAM    : {avail:.1f} / {total:.1f} GB free")
    for g in gpus:
        plan = recommend(g, total)
        print("GPU    :", g.label(), f"driver {g.driver}")
        print(f"         recommended: quantization={plan.quantization}, offload={plan.offload}, "
              f"resolution ≤{plan.recommended_long_side}px, segment {plan.recommended_segment}")
        for n in plan.notes:
            print("         -", n)
    if not gpus:
        print("GPU    : no NVIDIA GPU found")
    env = check_environment(s.ltx_python_path())
    print("LTX env:", json.dumps(env, ensure_ascii=False))
    mm = ModelManager(s)
    for st in mm.status("sam3") + mm.status("videomama")[1:] + mm.status():
        flag = "OK " if st["size_ok"] else ("PART" if st["partial"] else "MISSING")
        print(f"Model  : [{flag}] {st['label']}  ({st['expected'] / 1024**3:.2f} GB)  {st['path']}")
    return 0 if env.get("ok") and (mm.all_present() or mm.all_present("sam3")) and gpus else 1


def cmd_plan(s: AppSettings, a) -> int:
    info = probe(a.input, s.ffprobe_path())
    print(info.summary_cs())
    for w in info.warnings:
        print("! ", w)
    geo = compute_geometry(info.width, info.height, a.long_side or None)
    print(geo.describe_cs(), f"| CLI --width {geo.cli_w} --height {geo.cli_h} (--skip-stage-2)")
    total = (a.out or info.nb_frames) - a.in_frame
    for seg in plan_segments(total, a.segment, a.overlap):
        print(f"  segment {seg.index}: frames {seg.start}–{seg.end - 1} ({seg.length}), model {seg.model_frames}, "
              f"blend in {seg.ramp_in} / out {seg.ramp_out}")
    return 0


def parse_pick(text: str) -> dict:
    """„+120:0.42,0.55“ = na snímku 120 přidat věc v bodě (0–1); „-120:…“ = odebrat."""
    frame, _, xy = text.strip().lstrip("+-").partition(":")
    v = [float(n) for n in xy.split(",")]
    if len(v) not in (2, 4):
        raise ValueError(f"Invalid pick “{text}” – use FRAME:X,Y or FRAME:X1,Y1,X2,Y2")
    p = {"f": int(frame), "x": v[0], "y": v[1], "keep": not text.strip().startswith("-")}
    return p if len(v) == 2 else p | {"x": min(v[0], v[2]), "y": min(v[1], v[3]), "x2": max(v[0], v[2]), "y2": max(v[1], v[3])}


def cmd_run(s: AppSettings, a) -> int:
    js = JobSettings(in_frame=a.in_frame, out_frame=a.out, long_side=a.long_side, segment_frames=a.segment,
                     overlap=a.overlap, seed=a.seed, gpu_index=a.gpu, quantization=a.quantization, offload=a.offload,
                     output_dir=a.output or "", vae=a.vae, engine=a.engine, sam_prompt=a.prompt, base_name=a.base_name or "")
    js.picks = [parse_pick(p) for p in a.pick or []]
    js.export.formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    bad = [f for f in js.export.formats if f not in FORMAT_LABELS]
    if bad:
        print("Unknown formats:", bad, "allowed:", list(FORMAT_LABELS))
        return 2
    gpus = {g.index: g for g in list_gpus()}
    g = gpus.get(a.gpu)
    if a.profile:  # stejné nastavení jako režim Automatic v GUI
        from .gpu import ram_info
        from .profiles import apply_profile

        info = probe(a.input, s.ffprobe_path())
        apply_profile(js, a.profile, info.width, info.height, g, ram_info()[1])
        print(f"Profile {a.profile}: long side {js.long_side or 'full'}, segment {js.segment_frames}, "
              f"overlap {js.overlap}, refine edges {js.matte.edge_refine}")
    if a.settings_json:  # panel v AE: úplné nastavení (Simple/Expert) přes profil
        _apply_overrides(js, json.loads(open(a.settings_json, encoding="utf-8").read()))
        print(f"Settings: long side {js.long_side or 'full'}, segment {js.segment_frames}, overlap {js.overlap}, "
              f"formats {js.export.formats}", flush=True)
    eng = Engine(s)
    eng.gpu_total_gb = g.total_gb if g else 0.0
    listener = JsonListener() if a.json_events else PrintListener()
    t0 = time.time()
    eng.start(a.input, js, listener, export_only=a.export_only, gpu_total_gb=g.total_gb if g else 0.0)
    try:
        while not listener.done.wait(0.5):
            pass
    except KeyboardInterrupt:
        print("Cancelling…")
        eng.request_cancel()
        listener.done.wait(60)
    finally:
        eng.shutdown()
    print(f"Total {time.time() - t0:.1f} s")
    return 0 if listener.ok else 1


def cmd_queue(s: AppSettings) -> int:
    """Zpracuje uloženou frontu z GUI (config/queue.json) bez okna – např. z Plánovače úloh."""
    import threading as _th

    from .jobqueue import JobQueue, QueueRunner

    q = JobQueue()
    print(f"Queue: {sum(1 for i in q.items if i.status == 'waiting')} waiting job(s)")
    eng = Engine(s)
    done = _th.Event()
    runner = QueueRunner(eng, q, PrintListener(), on_finished=lambda c: (print("Queue finished:", c), done.set()))
    runner.start()
    try:
        while not done.wait(0.5):
            pass
    except KeyboardInterrupt:
        print("Stopping the queue…")
        runner.stop()
        done.wait(120)
    finally:
        eng.shutdown()
    return 0 if not any(i.status == "failed" for i in q.items) else 1


def main(argv: list[str] | None = None) -> int:
    for st in (sys.stdout, sys.stderr):  # české Windows: cp1250 neumí ≤, →
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    setup_logging()
    s = AppSettings.load()
    s.ensure_dirs()
    p = argparse.ArgumentParser(prog="alphagen", description="TN Keyer – CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="Check FFmpeg, GPU, inference environment and models")
    sub.add_parser("queue", help="Run the saved job queue (from the GUI) without a window")
    sub.add_parser("download-sam", help="Download SAM 3.1 + ViTMatte (2 GB, no account)")
    sub.add_parser("download-videomama", help="Download VideoMaMa (6.3 GB, no account; evaluation only)")
    sub.add_parser("info", help="Machine-readable environment summary (JSON)")
    for name in ("plan", "run", "estimate"):
        sp = sub.add_parser(name)
        sp.add_argument("input")
        sp.add_argument("--in", dest="in_frame", type=int, default=0)
        sp.add_argument("--out", type=int, default=None, help="exclusive end (frame)")
        sp.add_argument("--long-side", type=int, default=0)
        sp.add_argument("--segment", type=int, default=121)
        sp.add_argument("--overlap", type=int, default=16)
        if name in ("run", "estimate"):
            sp.add_argument("--gpu", type=int, default=0)
            sp.add_argument("--engine", choices=list(ENGINES), default="alphagen")
            sp.add_argument("--prompt", default="person", help="what to key (sam3 and videomama engines), comma separated")
            sp.add_argument("--settings-json", default="", help="JSON file with overrides applied after --profile")
            sp.add_argument("--profile", choices=["turbo", "fast", "normal", "high"], default=None,
                            help="speed profile like the GUI Automatic mode (overrides long-side/segment/overlap)")
        if name == "run":
            sp.add_argument("--seed", type=int, default=1234)
            sp.add_argument("--quantization", default="auto")
            sp.add_argument("--offload", default="auto")
            sp.add_argument("--formats", default="prores4444,matte_png,preview")
            sp.add_argument("--output", default="")
            sp.add_argument("--pick", action="append", metavar="±FRAME:X,Y[,X2,Y2]",
                            help="add (+) or remove (-) the thing at this point or in this box, 0-1 from the top left; "
                                 "repeatable, use --pick=-120:0.4,0.5 for removing (sam3 and videomama engines)")
            sp.add_argument("--export-only", action="store_true")
            sp.add_argument("--base-name", default="", help="output file name prefix")
            sp.add_argument("--json-events", action="store_true", help="machine-readable progress (@@AGE lines)")
            sp.add_argument("--vae", choices=["auto", "diffvae", "conv"], default="auto")
    a = p.parse_args(argv)
    if a.cmd == "check":
        return cmd_check(s)
    if a.cmd in ("download-sam", "download-videomama"):
        return cmd_download(s, "sam3" if a.cmd == "download-sam" else "videomama")
    if a.cmd == "info":
        return cmd_info(s)
    if a.cmd == "queue":
        return cmd_queue(s)
    if a.cmd == "estimate":
        return cmd_estimate(s, a)
    if a.cmd == "plan":
        return cmd_plan(s, a)
    return cmd_run(s, a)


if __name__ == "__main__":
    sys.exit(main())
