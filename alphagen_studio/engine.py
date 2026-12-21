"""Orchestrace úlohy: příprava segmentů → AlphaGen inference → prolnutí → postprocess → export.

Fáze inference je cachovaná po segmentech (``work/<job>/seg_XXXX/*.png`` + ``DONE``),
takže úlohu lze přerušit a navázat od posledního dokončeného segmentu, a export
s jinými parametry masky lze spustit znovu bez další inference.
"""

from __future__ import annotations

import hashlib
import os
import json
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import scenecuts
from .backend.client import SAM_WORKER_SCRIPT, BackendError, Cancelled, WorkerClient
from .config import AppSettings
from .export import Exporter, ExportSettings
from .logging_setup import get_logger
from .models import ENGINES, SAM_ENGINES, ModelManager
from .postprocess import MatteSettings, TemporalSmoother, apply_color, process_frame, upscale_matte
from .segmentation import (
    Geometry,
    Segment,
    blend_plan,
    compute_geometry,
    crop_pad,
    pad_frame,
    plan_segments,
    plan_segments_shots,
)
from .video_io import FFmpegWriter, FrameReader, VideoError, VideoInfo, normalize_vfr, probe, read_frame, read_frames

log = get_logger("engine")
ENGINE_VERSION = 1
PICKS_VERSION = 2  # 2: rámeček, ze kterého SAM vzal jen část, se zopakuje s body uprostřed


@dataclass
class JobSettings:
    in_frame: int = 0
    out_frame: int | None = None  # exkluzivní; None = do konce
    long_side: int = 0  # 0 = nativní (max 1920×1088)
    segment_frames: int = 121
    overlap: int = 16
    seed: int = 1234
    gpu_index: int = 0
    quantization: str = "auto"
    offload: str = "auto"
    engine: str = "alphagen"  # alphagen | sam3 (SAM 3.1 + ViTMatte) | videomama (SAM 3.1 + VideoMaMa)
    sam_prompt: str = "person"  # co klíčovat – víc věcí oddělit čárkou („person, guitar“)
    picks: list = field(default_factory=list)  # kliknutí: {"f": snímek zdroje, "x", "y": 0–1, "keep": bool}; rámeček má i "x2", "y2"
    sam_edge: int = 22  # šířka pásma pro vlasy/okraj v px při 1280 px
    pad_mode: str = "edge"
    vae: str = "auto"  # auto | diffvae (dokumentace) | conv (oficiální úsporný konvoluční VAE)
    auto_despill: bool = False  # Automatic: pozná zelenou/modrou stěnu a zapne odstranění lemu
    scene_cuts: bool = True  # úseky se lámou na střizích (segment nikdy nepřekročí střih)
    matte: MatteSettings = field(default_factory=MatteSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    output_dir: str = ""
    base_name: str = ""

    def inference_key(self, info: VideoInfo, geo: Geometry) -> dict:
        """Parametry, které mění výsledek modelu (= klíč cache)."""
        return {
            "engine": ENGINE_VERSION, "input": info.path, "frames": info.nb_frames,
            "in": self.in_frame, "out": self.out_frame, "geo": geo.to_dict(),
            "seg": self.segment_frames, "overlap": self.overlap, "seed": self.seed, "pad": self.pad_mode,
            **({"vae": self.vae} if self.vae != "diffvae" else {}),
            **({"sam": [self.sam_prompt.strip().lower(), self.sam_edge]} if self.engine == "sam3" else {}),
            **({"videomama": self.sam_prompt.strip().lower()} if self.engine == "videomama" else {}),
            **({"picks": self.picks, "picks_v": PICKS_VERSION} if self.picks and self.engine in SAM_ENGINES else {}),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> JobSettings:
        d = dict(d or {})
        m = MatteSettings.from_dict(d.pop("matte", {}))
        e = ExportSettings.from_dict(d.pop("export", {}))
        js = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        js.matte, js.export = m, e
        return js


class JobListener:
    """Rozhraní pro průběh – GUI implementuje přes Qt signály, CLI přes print."""

    def log(self, level: str, msg: str) -> None: ...
    def stage(self, text: str) -> None: ...
    def progress(self, done: int, total: int, eta_s: float | None, detail: str) -> None: ...
    def segment_done(self, index: int, total: int) -> None: ...
    def planned(self, cache: "MatteCache", in_frame: int) -> None: ...
    def finished(self, report: dict) -> None: ...
    def failed(self, message: str, kind: str, suggestions: list[str]) -> None: ...


# ----------------------------------------------------------------------------
class MatteCache:
    """Čte hotové segmenty a skládá surovou (neupravenou) masku libovolného snímku."""

    def __init__(self, job_dir: Path, segs: list[Segment], geo: Geometry, total: int) -> None:
        self.job_dir = Path(job_dir)
        self.segs = segs
        self.geo = geo
        self.total = total
        self.plan = blend_plan(segs, total)
        self._lru: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    def seg_dir(self, k: int) -> Path:
        return self.job_dir / f"seg_{k:04d}"

    def segment_ready(self, k: int) -> bool:
        return (self.seg_dir(k) / "DONE").exists()

    def frame_ready(self, f: int) -> bool:
        return all(self.segment_ready(k) for k, _, _ in self.plan[f])

    def ready_mask(self) -> np.ndarray:
        ready = {k for k in range(len(self.segs)) if self.segment_ready(k)}
        return np.array([all(k in ready for k, _, _ in items) for items in self.plan], dtype=bool)

    def _load(self, k: int, i: int) -> np.ndarray:
        key = (k, i)
        if key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        p = self.seg_dir(k) / f"{i:06d}.png"
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise VideoError(f"Corrupted matte frame {p}")
        if img.ndim == 3:
            img = img[..., 0]
        a = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
        a = crop_pad(a, self.geo)
        self._lru[key] = a
        if len(self._lru) > 24:
            self._lru.popitem(last=False)
        return a

    def raw(self, f: int, full_res: bool = True) -> np.ndarray:
        """Prolnutá maska snímku ``f`` (relativně k IN) v rozlišení zdroje."""
        acc = None
        for k, i, w in self.plan[f]:
            a = self._load(k, i)
            acc = a * w if acc is None else acc + a * w
        if full_res:
            acc = upscale_matte(acc, self.geo.src_w, self.geo.src_h)
        return acc


# ----------------------------------------------------------------------------
def resolve_memory(js: JobSettings, gpu_total_gb: float) -> tuple[str, str]:
    from .gpu import GpuInfo, recommend

    from .gpu import ram_info

    avail_ram, total_ram = ram_info()
    plan = recommend(GpuInfo(js.gpu_index, "", int(gpu_total_gb * 1024), 0, 0, ""), total_ram) if gpu_total_gb else None
    q = js.quantization if js.quantization != "auto" else (plan.quantization or "none") if plan else "fp8-cast"
    o = js.offload if js.offload != "auto" else (plan.offload if plan else "cpu")
    if js.offload == "auto" and o == "cpu":
        # Model po částech z RAM potřebuje volnou RAM (FP8 transformer ~21 GB + rezerva).
        # Při nedostatku raději disk (pomalejší) než pád celého PC na swap.
        from .gpu import ram_info

        avail, _ = ram_info()
        if avail and avail < MIN_FREE_RAM_GB:
            o = "disk"
    if js.quantization == "auto" and q == "none" and o == "cpu" and avail_ram and avail_ram < 64:
        q = "fp8-cast"  # bf16 streamování potřebuje volnou RAM; jinak poloviční FP8
    return q, o


MIN_FREE_RAM_GB = 32


def resolve_vae(vae: str, gpu_total_gb: float, conv_available: bool) -> str:
    """auto → úsporný konvoluční VAE na kartách < 40 GB (je-li stažený), jinak DiffVAE z dokumentace."""
    if vae != "auto":
        return vae
    if gpu_total_gb and gpu_total_gb < 40 and conv_available:
        return "conv"
    return "diffvae"


class Engine:
    """Spouští jednu úlohu v pracovním vlákně. Worker proces se mezi úlohami recykluje."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.models = ModelManager(settings)
        self.client: WorkerClient | None = None
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self._client_key = None
        self.gpu_total_gb = 0.0  # pro volbu "auto" (VAE); nastavuje GUI/CLI
        # Jen pro automatické testy synchronizace: (python, skript) náhradního workeru
        self.worker_override: tuple[str, Path] | None = None

    # ------------------------------------------------------------------
    def _cuts_dir(self) -> Path:
        return Path(self.settings.cache_dir) / "scene_cuts"

    def prepare(self, input_path: str, js: JobSettings, L: JobListener | None = None) -> tuple[VideoInfo, Geometry, list[Segment], Path, int]:
        ffprobe = self.settings.ffprobe_path()
        info = probe(input_path, ffprobe)
        if info.is_vfr:
            cfr = Path(self.settings.cache_dir) / f"cfr_{_short_hash(input_path + str(Path(input_path).stat().st_mtime))}.mkv"
            if not cfr.exists():
                normalize_vfr(info, self.settings.ffmpeg_path(), cfr)
            info = probe(str(cfr), ffprobe)
        if js.scene_cuts and L is not None:
            out = info.nb_frames if js.out_frame is None else min(js.out_frame, info.nb_frames)
            if 0 <= js.in_frame < out and scenecuts.cached(info, js.in_frame, out - js.in_frame, self._cuts_dir()) is None:
                L.stage("Detecting scene cuts")
                n = out - js.in_frame
                try:
                    scenecuts.detect(info, self.settings.ffmpeg_path(), js.in_frame, n, self._cuts_dir(),
                                     progress=lambda i, c: L.progress(i, c, None, f"Scanning for cuts {i}/{c}"),
                                     cancel=self.cancel)
                except InterruptedError:
                    raise Cancelled() from None
        geo, segs, job_dir, total, key = self.plan_job(info, js)
        cuts = key.get("cuts", [])
        if cuts and L is not None:
            at = ", ".join(str(js.in_frame + c) for c in cuts[:12]) + (" …" if len(cuts) > 12 else "")
            L.log("INFO", f"Detected {len(cuts)} scene cut(s) at frame {at} – each shot is processed separately.")
        job_dir.mkdir(parents=True, exist_ok=True)
        meta = {"key": key, "info": info.to_dict(), "geometry": geo.to_dict(),
                "segments": [s.to_dict() for s in segs], "total": total}
        (job_dir / "job.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return info, geo, segs, job_dir, total

    def plan_job(self, info: VideoInfo, js: JobSettings) -> tuple[Geometry, list[Segment], Path, int, dict]:
        """Bez vedlejších efektů: geometrie, segmenty a složka cache pro daný vstup a nastavení."""
        out = info.nb_frames if js.out_frame is None else min(js.out_frame, info.nb_frames)
        if not 0 <= js.in_frame < out:
            raise VideoError(f"Invalid IN/OUT range: {js.in_frame}–{out}")
        total = out - js.in_frame
        geo = compute_geometry(info.width, info.height, js.long_side or None)
        cuts = (scenecuts.cached(info, js.in_frame, total, self._cuts_dir()) or []) if js.scene_cuts else []
        segs = plan_segments_shots(total, js.segment_frames, js.overlap, cuts)
        if js.engine in SAM_ENGINES:
            js.vae = js.engine  # odlišuje cache i měření časů
        else:
            js.vae = resolve_vae("auto" if js.vae in SAM_ENGINES else js.vae, self.gpu_total_gb, self.models.has_conv_vae())
        key = js.inference_key(info, geo)
        if cuts:
            key["cuts"] = cuts
        src = Path(info.seq_pattern).parent if info.is_sequence else Path(info.path)
        st = src.stat()
        key["mtime"], key["size"] = st.st_mtime, st.st_size
        name = (src.name if info.is_sequence else src.stem)[:40]
        job_dir = Path(self.settings.work_dir) / f"{name}_{_short_hash(json.dumps(key, sort_keys=True))}"
        return geo, segs, job_dir, total, key

    def find_cache(self, info: VideoInfo, js: JobSettings) -> MatteCache | None:
        try:
            geo, segs, job_dir, total, _ = self.plan_job(info, js)
        except (VideoError, ValueError, OSError):
            return None
        if not job_dir.exists():
            return None
        return MatteCache(job_dir, segs, geo, total)

    def start(self, input_path: str, js: JobSettings, listener: JobListener, export_only: bool = False,
              gpu_total_gb: float = 0.0) -> None:
        if self.thread and self.thread.is_alive():
            raise RuntimeError("A job is already running.")
        self.cancel.clear()
        self.thread = threading.Thread(target=self._run_safe, args=(input_path, js, listener, export_only,
                                                                    gpu_total_gb), daemon=True)
        self.thread.start()

    def request_cancel(self) -> None:
        self.cancel.set()
        if self.client:  # zrušení uprostřed segmentu = ukončit proces (uvolní VRAM)
            threading.Thread(target=self.client.stop, kwargs={"graceful": False}, daemon=True).start()

    def shutdown(self) -> None:
        self.cancel.set()
        if self.client:
            self.client.stop()
            self.client = None

    # ------------------------------------------------------------------
    def _run_safe(self, input_path, js, listener, export_only, gpu_total_gb) -> None:
        try:
            report = self.run(input_path, js, listener, export_only, gpu_total_gb)
            listener.finished(report)
        except Cancelled:
            listener.failed("Processing cancelled. Finished segments are kept – you can resume.", "cancelled", [])
        except BackendError as exc:
            if exc.kind == "dead" and self.cancel.is_set():
                listener.failed("Processing cancelled. Finished segments are kept – you can resume.", "cancelled", [])
                return
            if exc.details:
                log.error("Backend traceback:\n%s", exc.details)
            listener.failed(str(exc), exc.kind, _suggestions(exc.kind, js))
        except Exception as exc:  # noqa: BLE001
            log.exception("Job failed")
            listener.failed(f"{type(exc).__name__}: {exc}", "other", [])
        finally:
            if self.cancel.is_set() and self.client:
                self.client.stop(graceful=False)
                self.client = None

    def run(self, input_path: str, js: JobSettings, L: JobListener, export_only: bool = False,  # noqa: N803
            gpu_total_gb: float = 0.0) -> dict:
        L.stage("Analyzing input")
        if gpu_total_gb:
            self.gpu_total_gb = gpu_total_gb
        info, geo, segs, job_dir, total = self.prepare(input_path, js, L)
        for w in info.warnings:
            L.log("WARNING", w)
        L.log("INFO", geo.describe_cs())
        L.log("INFO", f"Range: {total} frames ({js.in_frame}–{js.in_frame + total - 1}), "
                      f"{len(segs)} segment(s) of ≤{js.segment_frames} frames, overlap {js.overlap}.")
        if geo.downscaled:
            L.log("WARNING", f"Actual matte working resolution is {geo.work_w}×{geo.work_h}; "
                             f"the matte is upscaled to {geo.src_w}×{geo.src_h}.")
        cache = MatteCache(job_dir, segs, geo, total)
        L.planned(cache, js.in_frame)
        todo = [k for k in range(len(segs)) if not cache.segment_ready(k)]
        if export_only and todo:
            raise VideoError(f"{len(todo)} matte segment(s) missing – run processing first.")
        if todo:
            self._infer(info, geo, segs, job_dir, todo, js, L, gpu_total_gb)
        elif not export_only:
            L.log("INFO", "All segments already computed (cache) – skipping inference.")
        return self._export(info, geo, cache, total, js, L, job_dir)

    # ------------------------------------------------------------------
    def _write_reference(self, info: VideoInfo, geo: Geometry, seg: Segment, js: JobSettings, path: Path) -> None:
        """Referenční klip pro model: zmenšení (je-li třeba), padding na násobek 32,
        doplnění na 8n+1 opakováním posledního snímku. Bezztrátově (libx264rgb crf 0)."""
        ffmpeg = self.settings.ffmpeg_path()
        frames = read_frames(info, ffmpeg, js.in_frame + seg.start, seg.length, high_bit=False)
        wr = FFmpegWriter(ffmpeg, path, geo.pad_w, geo.pad_h, "rgb24", info.fps,
                          ["-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", "-g", "1"])
        try:
            last = None
            for f in frames:
                if geo.downscaled:
                    f = cv2.resize(f, (geo.work_w, geo.work_h), interpolation=cv2.INTER_AREA)
                last = pad_frame(f, geo, js.pad_mode)
                wr.write(last)
            for _ in range(seg.model_frames - seg.length):
                wr.write(last)
            wr.close()
        except BaseException:
            wr.abort()
            raise

    def _ensure_client(self, js: JobSettings, probe_video: Path, L: JobListener, gpu_total_gb: float) -> WorkerClient:
        if js.engine in SAM_ENGINES:
            return self._ensure_sam_client(js, L)
        q, o = resolve_memory(js, gpu_total_gb)
        models = self.models.paths()
        if js.vae == "conv":
            if not self.models.has_conv_vae():
                raise BackendError("The lightweight convolutional VAE is not downloaded (Model Manager).", kind="missing_model")
            models["video_vae"] = self.models.conv_vae_path()
            L.log("INFO", "Decoder: convolutional video VAE (low-memory mode).")
        cfg = {"models": models, "quantization": q, "offload": o,
               "cache_dir": str(Path(self.settings.cache_dir) / "prompt_embeddings"),
               "lora_strength": 1.0, "conditioning_strength": 1.0, "probe_video": str(probe_video)}
        key = (js.gpu_index, q, o, json.dumps(cfg["models"], sort_keys=True))
        if self.client and self.client.alive() and self._client_key == key:
            return self.client
        if self.client:
            self.client.stop()
        L.stage("Starting inference worker")
        python, script = self.worker_override or (self.settings.ltx_python_path(), None)
        self.client = WorkerClient(python, js.gpu_index, on_log=L.log,
                                   hf_home=str(Path(self.settings.cache_dir) / "hf"), script=script)
        self.client.start()
        if o == "disk" and js.offload == "auto":
            L.log("WARNING", f"Less than {MIN_FREE_RAM_GB} GB of free RAM – the model will stream from disk (slower). "
                             "Close heavy applications for faster processing.")
        L.stage(f"Loading AlphaGen model (quantization {q}, offload {o}) – first load takes minutes")
        ev = self.client.load(cfg, cancel=self.cancel)
        L.log("INFO", f"Model loaded in {ev.get('seconds')} s.")
        self._client_key = key
        return self.client

    def _ensure_sam_client(self, js: JobSettings, L: JobListener) -> WorkerClient:  # noqa: N803
        repo, deps = self.settings.sam_repo_path(), self.settings.sam_deps_path()
        if not self.worker_override and not ((repo / "sam3").exists() and deps.exists()):
            raise BackendError("SAM 3.1 is not installed – close the app and run setup.bat again.", kind="missing_env")
        vm = js.engine == "videomama"
        if vm and not self.worker_override and not (deps / "diffusers").exists():
            raise BackendError("VideoMaMa libraries are not installed – close the app and run setup.bat again.",
                               kind="missing_env")
        cfg = {**(self.models.videomama_paths() if vm else self.models.sam_paths()),
               "sam_repo": str(repo), "sam_deps": str(deps)}
        key = (js.engine, js.gpu_index, json.dumps(cfg, sort_keys=True))
        if self.client and self.client.alive() and self._client_key == key:
            return self.client
        if self.client:
            self.client.stop()
        L.stage("Starting inference worker")
        python, script = self.worker_override or (self.settings.ltx_python_path(), SAM_WORKER_SCRIPT)
        self.client = WorkerClient(python, js.gpu_index, on_log=L.log,
                                   hf_home=str(Path(self.settings.cache_dir) / "hf"), script=script)
        self.client.start()
        L.stage(f"Loading {ENGINES[js.engine]}")
        ev = self.client.load(cfg, cancel=self.cancel)
        L.log("INFO", f"Model loaded in {ev.get('seconds')} s.")
        self._client_key = key
        return self.client

    def _auto_despill(self, info, cache: MatteCache, total: int, js: JobSettings, L) -> MatteSettings:  # noqa: N803
        """Zelená/modrá stěna za postavou → zapnout odstranění zeleného/modrého lemu (jen RGB okraje)."""
        from dataclasses import replace as dc_replace

        from .postprocess import detect_chroma_screen

        idx = sorted({0, total // 2, max(0, total - 1)})
        try:
            rgbs = [read_frame(info, self.settings.ffmpeg_path(), js.in_frame + i) for i in idx]
            kind = detect_chroma_screen(rgbs, [cache.raw(i) for i in idx])
        except (VideoError, OSError):
            kind = None
        if kind:
            L.log("INFO", f"Detected a {kind} screen behind the subject – removing {kind} spill from the edges.")
            if not set(js.export.formats) & {"prores4444", "rgba_png", "rgba_exr"}:
                L.log("WARNING", f"Tip: the luma matte keeps the original RGB, so the {kind} fringe stays visible when "
                                 "you composite the source in After Effects – use ProRes 4444 with alpha instead "
                                 "(in the AE panel: “Keyed clip with alpha”) – it contains the cleaned colors.")
            return dc_replace(js.matte, despill=kind, despill_strength=1.0)
        return js.matte

    # ------------------------------------------------------------------
    def _record_perf(self, geo: Geometry, frames: int, seconds: float, js: JobSettings) -> None:
        """Uloží naměřený čas segmentu pro odhady (settings.extra['perf'], posledních 60 měření)."""
        perf = load_perf()
        perf.append({"mpx": round(geo.pad_w * geo.pad_h / 1e6, 3), "frames": frames,
                     "sec": round(seconds, 1), "vae": js.vae, "gpu": js.gpu_index})
        save_perf(perf[-60:])

    def estimate_seconds(self, geo: Geometry, segs: list[Segment], vae: str, gpu_index: int = 0) -> float | None:
        """Odhad času inference z předchozích měření na tomto PC: čas ≈ k · snímky · Mpx + režie segmentu."""
        perf = [p for p in load_perf() if p.get("gpu", 0) == gpu_index]
        same = [p for p in perf if p.get("vae") == vae] or \
            ([] if vae in SAM_ENGINES else [p for p in perf if p.get("vae") not in SAM_ENGINES])
        if not same and vae == "videomama":
            same = [{"frames": 49, "mpx": 0.94, "sec": 60.0}]
        if not same and vae == "sam3":
            same = [{"frames": 49, "mpx": 0.94, "sec": 22.0}]  # RTX 4070 Ti, než se naměří vlastní
        if not same:
            return None
        x = np.array([p["frames"] * p["mpx"] for p in same], dtype=float)
        y = np.array([p["sec"] for p in same], dtype=float)
        if len(same) >= 3 and np.ptp(x) > 1e-6:
            k, c = np.polyfit(x, y, 1)
            k, c = max(k, 1e-3), max(c, 0.0)
        else:
            k, c = float((y / np.maximum(x, 1e-6)).mean()), 0.0
        mpx = geo.pad_w * geo.pad_h / 1e6
        return float(sum(k * s.model_frames * mpx + c for s in segs) + 30)  # +30 s start a načtení

    def _run_retry(self, client, req: dict, js, ref: Path, L, gpu_total_gb, on_ev) -> dict:  # noqa: N803
        """Dlouhé video nemá skončit kvůli jednomu výpadku – nový proces a úsek ještě jednou."""
        try:
            return client.run_segment(req, cancel=self.cancel, on_event=on_ev)
        except BackendError as exc:
            if exc.kind != "dead" or self.cancel.is_set():
                raise
        L.log("WARNING", "The inference process stopped unexpectedly – restarting it and repeating "
                         f"segment {req['id'] + 1}.")
        client = self._ensure_client(js, ref, L, gpu_total_gb)
        if "out_dir" in req:
            shutil.rmtree(req["out_dir"], ignore_errors=True)
        return client.run_segment(req, cancel=self.cancel, on_event=on_ev)

    def _track_picks(self, info, geo, segs, job_dir, js, L, gpu_total_gb) -> dict[int, list[str]]:  # noqa: N803
        """Naklikané věci sleduje napřed: od úseku s kliknutím postupně do sousedních úseků téhož záběru."""
        if js.engine not in SAM_ENGINES:
            L.log("WARNING", "Picks are ignored – AlphaGen chooses the subject itself. Use SAM 3.1 or VideoMaMa.")
            return {}
        passes = plan_picks(js.picks, segs, js.in_frame)
        lost = sum(not segs[0].start <= p["f"] - js.in_frame < segs[-1].end for p in js.picks)
        if lost:
            L.log("WARNING", f"{lost} pick(s) are outside the IN/OUT range and are ignored.")
        out: dict[int, list[str]] = {}
        ref_dir = job_dir / "_ref"
        ref_dir.mkdir(exist_ok=True)
        for n, (name, k, seeds) in enumerate(passes):
            if self.cancel.is_set():
                raise Cancelled()
            path = job_dir / f"picks_{name}_{k:04d}.npz"
            out.setdefault(k, []).append(str(path))
            if path.exists():
                continue
            L.stage(f"Tracking picks – segment {k + 1}/{len(segs)} ({n + 1}/{len(passes)})")
            ref = ref_dir / f"ref_{k:04d}.mkv"
            self._write_reference(info, geo, segs[k], js, ref)
            client = self._ensure_client(js, ref, L, gpu_total_gb)
            full = []
            for s in seeds:
                if "from" in s:
                    full.append({**s, "from": [str(job_dir / f"picks_{s['from'][0]}_{s['from'][1]:04d}.npz"), s["from"][2]]})
                else:
                    full.append(to_canvas(s, geo))
            t = segs[k].model_frames
            ev = self._run_retry(client, {"cmd": "picks", "id": k, "video": str(ref), "seeds": full, "out": str(path)},
                                 js, ref, L, gpu_total_gb, lambda e, t=t: e.get("ev") == "frames" and L.progress(
                                     int(e["written"]), t, None, f"Tracking picks {e['written']}/{t}"))
            ref.unlink(missing_ok=True)
            L.log("INFO", f"Picks tracked in segment {k + 1} ({ev.get('seconds')} s).")
        return out

    def preview_picks(self, info: VideoInfo, js: JobSettings, frame: int, L: JobListener,  # noqa: N803
                      gpu_total_gb: float = 0.0) -> tuple[np.ndarray, dict]:
        """Okamžitý náhled výběru na jednom snímku (0 = pozadí, 1 = odebráno, 2 = zůstane) + podíly plochy."""
        geo = compute_geometry(info.width, info.height, js.long_side or None)
        if self.models.missing(js.engine):
            raise BackendError("Model files are missing – open the Model Manager.", kind="missing_model")
        rgb = read_frame(info, self.settings.ffmpeg_path(), frame)
        if rgb.dtype != np.uint8:
            rgb = (rgb >> 8).astype(np.uint8)
        if geo.downscaled:
            rgb = cv2.resize(rgb, (geo.work_w, geo.work_h), interpolation=cv2.INTER_AREA)
        d = Path(self.settings.cache_dir) / "pick_preview"
        d.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        (d / "in.png").write_bytes(buf.tobytes())
        seeds = [{**s, "frame": 0} for s in pick_seeds(js.picks, {frame})]
        client = self._ensure_client(js, d / "in.png", L, gpu_total_gb)
        ev = client.run_segment({"cmd": "pick_preview", "id": 0, "image": str(d / "in.png"), "out": str(d / "out.png"),
                            "prompt": js.sam_prompt, "seeds": seeds,
                            **({"keep": pick_keep(js.picks)} if js.picks else {})}, cancel=self.cancel)
        return cv2.imdecode(np.fromfile(d / "out.png", np.uint8), cv2.IMREAD_GRAYSCALE), ev

    def _infer(self, info, geo, segs, job_dir, todo, js, L, gpu_total_gb) -> None:  # noqa: N803
        missing = self.models.missing(js.engine)
        if missing:
            raise BackendError("Missing model files: " + ", ".join(f.filename for f in missing) +
                               ". Open the Model Manager.", kind="missing_model")
        picked = self._track_picks(info, geo, segs, job_dir, js, L, gpu_total_gb) if js.picks else {}
        total_model_frames = sum(segs[k].model_frames for k in todo)
        done_frames = 0
        sec_per_frame: list[float] = []
        ref_dir = job_dir / "_ref"
        ref_dir.mkdir(exist_ok=True)
        for n, k in enumerate(todo):
            if self.cancel.is_set():
                raise Cancelled()
            seg = segs[k]
            L.stage(f"Segment {k + 1}/{len(segs)} – preparing input")
            ref = ref_dir / f"ref_{k:04d}.mkv"
            self._write_reference(info, geo, seg, js, ref)
            client = self._ensure_client(js, ref, L, gpu_total_gb)
            seg_dir = job_dir / f"seg_{k:04d}"
            if seg_dir.exists():
                shutil.rmtree(seg_dir)
            L.stage(f"Segment {k + 1}/{len(segs)} – {ENGINES[js.engine] if js.engine in SAM_ENGINES else 'AlphaGen inference'} ({seg.model_frames} frames)")
            t0 = time.time()

            def on_ev(ev, _base=done_frames, _seg=seg, _k=k):
                if ev.get("ev") == "frames":
                    L.progress(_base + int(ev.get("written", 0)), total_model_frames,
                               _eta(sec_per_frame, total_model_frames - _base - int(ev.get("written", 0))),
                               f"Segment {_k + 1}/{len(segs)}: {ev.get('written')}/{_seg.model_frames}")

            req = {"id": k, "video": str(ref), "out_dir": str(seg_dir), "cli_width": geo.cli_w,
                   "cli_height": geo.cli_h, "num_frames": seg.model_frames, "fps": info.fps_float, "seed": js.seed}
            if js.engine in SAM_ENGINES:
                req |= {"prompt": js.sam_prompt, "edge_band": js.sam_edge}
                if js.picks:  # i úsek bez nalezené věci: prázdný text pak neznamená „person“
                    req |= {"picks": picked.get(k, []), "keep": pick_keep(js.picks)}
            ev = self._run_retry(client, req, js, ref, L, gpu_total_gb, on_ev)
            dt = time.time() - t0
            sec_per_frame.append(dt / seg.model_frames)
            if n > 0 or len(todo) == 1:  # první segment obsahuje načtení modelu – do statistiky jen „čisté“
                self._record_perf(geo, seg.model_frames, dt, js)
            done_frames += seg.model_frames
            L.log("INFO", f"Segment {k + 1}/{len(segs)} done in {dt:.1f} s, peak VRAM (torch) "
                          f"{ev.get('peak_vram_gb')} GB.")
            L.progress(done_frames, total_model_frames, _eta(sec_per_frame, total_model_frames - done_frames),
                       f"Segments done {n + 1}/{len(todo)}")
            L.segment_done(k, len(segs))
            ref.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    def _export(self, info, geo, cache: MatteCache, total, js: JobSettings, L, job_dir) -> dict:  # noqa: N803
        L.stage("Export – blending segments, refining matte, writing")
        out_dir = Path(js.output_dir or self.settings.output_dir)
        base = js.base_name or f"{Path(info.path).stem}_alphagen"
        ffmpeg, ffprobe = self.settings.ffmpeg_path(), self.settings.ffprobe_path()
        ms = js.matte
        if js.auto_despill and ms.despill == "off":
            ms = self._auto_despill(info, cache, total, js, L)
        exporter = Exporter(info, js.export, out_dir, base, js.in_frame, total, ffmpeg, ffprobe)
        reader = FrameReader(info, ffmpeg, js.in_frame, total)
        smoother = TemporalSmoother(ms.temporal) if ms.temporal > 0 else None
        # začátky záběrů (střih = segment bez prolnutí na začátku) – anti-flicker nesmí míchat přes střih
        shot_starts = {s.start for s in cache.segs if s.start > 0 and s.ramp_in == 0}
        pending_rgb: list[np.ndarray] = []
        t0 = time.time()
        written = 0

        # Úprava masky (zpřesnění hrany, morfologie, despill) je na snímek nezávislá → paralelně ve vláknech
        # (numpy/OpenCV uvolňují GIL); zápis zůstává v původním pořadí snímků.
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        workers = max(2, min(12, (os.cpu_count() or 4) - 2))
        pool = ThreadPoolExecutor(max_workers=workers)
        inflight: deque = deque()

        def compute(alpha_raw: np.ndarray, rgb: np.ndarray):
            a = process_frame(alpha_raw, rgb, ms)
            color = apply_color(rgb, a, ms) if ms.despill != "off" else None
            return rgb, a, color

        def drain(limit: int) -> None:
            nonlocal written
            while len(inflight) > limit:
                rgb, a, color = inflight.popleft().result()
                exporter.write(rgb, a, color)
                written += 1
                if written % 5 == 0 or written == total:
                    rate = written / max(1e-3, time.time() - t0)
                    L.progress(written, total, (total - written) / rate if written >= 10 else None,
                               f"Exporting frame {written}/{total}")

        def emit(alpha_raw: np.ndarray, rgb: np.ndarray) -> None:
            inflight.append(pool.submit(compute, alpha_raw, rgb))
            drain(workers * 2)

        try:
            for f, rgb in enumerate(reader):
                if self.cancel.is_set():
                    raise Cancelled()
                raw = cache.raw(f)
                if smoother is None:
                    emit(raw, rgb)
                    continue
                if f in shot_starts:
                    for a in smoother.flush():
                        emit(a, pending_rgb.pop(0))
                    smoother = TemporalSmoother(ms.temporal)
                pending_rgb.append(rgb.copy())
                for a in smoother.push(raw):
                    emit(a, pending_rgb.pop(0))
            if reader.read != total:
                raise VideoError(f"Read {reader.read}/{total} frames from source. {reader.stderr_text()}")
            if smoother is not None:
                for a in smoother.flush():
                    emit(a, pending_rgb.pop(0))
            drain(0)
            report = exporter.close()
        except BaseException:
            exporter.abort()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        report.update({"geometry": geo.to_dict(), "segments": len(cache.segs), "job_dir": str(job_dir),
                       "seconds_export": round(time.time() - t0, 1)})
        for key, chk in report.get("checks", {}).items():
            lvl = "INFO" if chk.get("ok") else "ERROR"
            L.log(lvl, f"Check {key}: {'OK' if chk.get('ok') else 'FAILED'} {json.dumps(chk, ensure_ascii=False)}")
        return report


def pick_keep(picks: list[dict]) -> list[str]:
    return [f"p{i}" for i, p in enumerate(picks) if p["keep"]]


def pick_seeds(picks: list[dict], frames: set[int]) -> list[dict]:
    """Kliknutí na daných snímcích → zadání pro tracker. Opačné body na stejném snímku zpřesňují hranici věci."""
    out = []
    for i, p in enumerate(picks):
        if p["f"] in frames:
            other = [q for q in picks if q["f"] == p["f"] and q["keep"] != p["keep"] and "x2" not in q]
            if "x2" in p:  # rámeček: rohy mají v SAM značky 2 a 3
                other = [q for q in other if p["x"] < q["x"] < p["x2"] and p["y"] < q["y"] < p["y2"]]
                pts, labels = [[p["x"], p["y"]], [p["x2"], p["y2"]]], [2, 3]
            else:
                pts, labels = [[p["x"], p["y"]]], [1]
            out.append({"id": f"p{i}", "frame": p["f"], "points": pts + [[q["x"], q["y"]] for q in other],
                        "labels": labels + [0] * len(other)})
    return out


def to_canvas(seed: dict, geo: Geometry) -> dict:
    """Body 0–1 ve zdroji → 0–1 v plátně modelu (s paddingem)."""
    return {**seed, "points": [[(geo.pad_left + x * geo.work_w) / geo.pad_w, (geo.pad_top + y * geo.work_h) / geo.pad_h]
                               for x, y in seed["points"]]}


def plan_picks(picks: list[dict], segs: list[Segment], in_frame: int) -> list[tuple[str, int, list[dict]]]:
    """Pořadí sledování: (průchod, úsek, zadání). „fwd“ jde od kliknutí dopředu, „bwd“ zpět; přes střih se nejde."""
    home = {}
    for s in pick_seeds(picks, {p["f"] for p in picks}):
        rel = s["frame"] - in_frame
        k = next((k for k, g in enumerate(segs) if g.start <= rel < g.end), None)
        if k is not None:
            home.setdefault(k, []).append({**s, "frame": rel - segs[k].start})
    plan = []
    for name, order, step in (("fwd", range(len(segs)), 1), ("bwd", range(len(segs) - 1, -1, -1), -1)):
        alive: dict[str, str] = {}  # věc → průchod, ve kterém je její maska v předchozím úseku
        for k in order:
            j = k - step
            seeds = []
            if alive:
                a, b = max(segs[k].start, segs[j].start), min(segs[k].end, segs[j].end)
                if b > a:  # společné snímky = stejný záběr
                    mid = (a + b) // 2
                    seeds = [{"id": i, "frame": mid - segs[k].start, "from": [src, j, mid - segs[j].start]}
                             for i, src in alive.items()]
                    alive = dict.fromkeys(alive, name)
                else:
                    alive = {}
            own = home.get(k, [])
            alive |= {s["id"]: "fwd" for s in own}  # vlastní kliknutí počítá vždy průchod „fwd“
            if name == "fwd":
                seeds += own
            if seeds:
                plan.append((name, k, seeds))
    return plan


def _perf_file() -> Path:
    from . import config

    return config.CONFIG_DIR / "perf.json"


def load_perf() -> list[dict]:
    """Naměřené časy segmentů na tomto PC (samostatný soubor – GUI nastavení ho nepřepíše)."""
    try:
        return json.loads(_perf_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_perf(perf: list[dict]) -> None:
    try:
        _perf_file().parent.mkdir(parents=True, exist_ok=True)
        _perf_file().write_text(json.dumps(perf, indent=1), encoding="utf-8")
    except OSError:
        pass


def _eta(sec_per_frame: list[float], remaining_frames: int) -> float | None:
    """ETA jen z reálně naměřených segmentů (první segment obsahuje i warm-up – vynecháme ho, je-li víc)."""
    if not sec_per_frame:
        return None
    sample = sec_per_frame[1:] if len(sec_per_frame) > 2 else sec_per_frame
    return float(np.mean(sample[-4:])) * max(0, remaining_frames)


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def _suggestions(kind: str, js: JobSettings) -> list[str]:
    if kind == "oom":
        out = []
        if js.long_side == 0 or js.long_side > 960:
            out.append("Lower the working resolution (e.g. 960 or 768 px).")
        if js.segment_frames > 49:
            out.append(f"Shorten the segment (e.g. {max(17, js.segment_frames - 48)} frames).")
        if js.offload in ("auto", "none"):
            out.append("Enable weight offload to RAM (cpu) or to disk.")
        return out
    if kind == "missing_model":
        return ["Open the Model Manager and download the missing files."]
    if kind == "missing_env":
        return ["Run setup.bat (installs the LTX-2 inference environment)."]
    return []
