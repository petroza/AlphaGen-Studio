"""Inference worker „SAM 3.1 + ViTMatte“ a „SAM 3.1 + VideoMaMa“ – běží v prostředí LTX-2 (torch, transformers) jako samostatný proces.

Stejný protokol jako ``worker_main.py`` (JSON řádky s prefixem ``@@AG``), takže engine, cache, resume
i export zůstávají společné. Postup pro úsek: SAM 3.1 najde a sleduje objekty podle textu („person“),
z tvrdé masky vznikne pásmo okraje (trimapa) a ViTMatte v něm po snímcích dopočítá průhlednost.

SAM 3.1 = oficiální kód facebookresearch/sam3 ve ``vendor/sam3`` (SAM License, klonuje setup.bat),
doplňkové balíčky ve ``vendor/sam3_deps``. Náhrady níže jsou jen kvůli Windows (iopath, triton, flash attention).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

PROTO = "@@AG "


def emit(ev: str, **kw) -> None:
    sys.__stdout__.write(PROTO + json.dumps({"ev": ev, **kw}, ensure_ascii=False) + "\n")
    sys.__stdout__.flush()


def _is_oom(exc: BaseException) -> bool:
    t = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in t or "outofmemory" in t


def _import_sam3(repo: str, deps: str):
    sys.path.insert(0, repo)
    if deps not in sys.path:
        sys.path.append(deps)  # až za prostředí – nesmí přebít torch/transformers
    fio = types.ModuleType("iopath.common.file_io")
    fio.g_pathmgr = types.SimpleNamespace(open=open, exists=os.path.exists, isfile=os.path.isfile)
    edt = types.ModuleType("sam3.model.edt")  # jen pro klikací body (triton na Windows není)
    edt.edt_triton = None
    sys.modules.update({"iopath": types.ModuleType("iopath"), "iopath.common": types.ModuleType("iopath.common"),
                        "iopath.common.file_io": fio, "sam3.model.edt": edt})
    import sam3.model.decoder as dec
    import sam3.model_builder as mb

    # windowsové sestavení PyTorch nemá flash attention – nechat výběr jádra na PyTorch
    dec.sdpa_kernel = lambda *a, **k: contextlib.nullcontext()
    return mb


class Worker:
    def __init__(self) -> None:
        self.sam = self.matte = self.vmm = self.gone = None

    # ------------------------------------------------------------------
    def load(self, cfg: dict) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        t0 = time.time()
        ckpt = Path(cfg["sam_checkpoint"])
        dirs = [Path(cfg[k]) for k in ("vitmatte_dir", "videomama_dir", "svd_vae_dir") if cfg.get(k)]
        for p in (ckpt, *(d / "config.json" for d in dirs), Path(cfg["sam_repo"]) / "sam3"):
            if not p.exists():
                raise FileNotFoundError(f"Missing: {p}")
        mb = _import_sam3(cfg["sam_repo"], cfg["sam_deps"])
        if ckpt.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(ckpt))
        else:
            sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            sd = sd.get("model", sd)
        # stavitel načítá checkpoint přes torch.load → podat už načtené váhy (umí i .safetensors)
        real_load, real_print = torch.load, mb.__dict__.get("print")
        torch.load = lambda *a, **k: dict(sd)
        mb.print = lambda *a, **k: None  # dlouhé výpisy názvů vrstev
        try:
            pred = mb.build_sam3_multiplex_video_predictor(checkpoint_path=str(ckpt), use_fa3=False,
                                                           async_loading_frames=False)
        finally:
            torch.load = real_load
            if real_print is None:
                del mb.print
        pred.bf16_context.__exit__(None, None, None)  # autocast si řídíme sami
        self.sam = pred.model
        wanted = set(self.sam.state_dict())
        lost = [k for k in wanted - set(sd) if "freqs_cis" not in k and not k.startswith("tracker.model.backbone")]
        if len(lost) > 4:
            raise RuntimeError(f"The SAM 3.1 checkpoint does not match the code ({len(lost)} weights missing).")
        # výchozí dávka 16 snímků přeteče VRAM 12GB karty
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        batch = 1 if total < 20 else 4 if total < 40 else 16
        self.sam.batched_grounding_batch_size = batch
        self.sam.use_batched_grounding = batch > 1
        self.sam.postprocess_batch_size = batch

        if cfg.get("videomama_dir"):
            from videomama import VideoMaMa

            self.vmm = VideoMaMa(cfg["videomama_dir"], cfg["svd_vae_dir"], cfg["sam_deps"])
        else:
            from transformers import VitMatteForImageMatting

            self.matte = VitMatteForImageMatting.from_pretrained(str(dirs[0]), local_files_only=True).cuda().eval()
        emit("log", level="INFO", message=f"GPU: {torch.cuda.get_device_name(0)}, {total:.1f} GB; SAM 3.1 + "
                                          f"{'VideoMaMa' if self.vmm else 'ViTMatte'}")
        emit("loaded", seconds=round(time.time() - t0, 1))

    # ------------------------------------------------------------------
    @staticmethod
    def _read(video: str):
        import av
        import numpy as np

        with av.open(video) as c:
            return [np.ascontiguousarray(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)]

    def _track(self, frames, prompt: str, threshold: float, rid, done: int, span: int):
        """Sjednocená maska všech objektů podle ``prompt`` pro každý snímek (bool H×W)."""
        import numpy as np
        import torch
        from PIL import Image

        h, w = frames[0].shape[:2]
        masks = [np.zeros((h, w), bool) for _ in frames]
        self.sam.new_det_thresh, self.sam.score_threshold_detection = max(threshold, 0.5), min(threshold, 0.4)
        with torch.autocast("cuda", torch.bfloat16):
            state = self.sam.init_state([Image.fromarray(f) for f in frames], offload_video_to_cpu=True)
            self.sam.add_prompt(inference_state=state, frame_idx=0, text_str=prompt)
            n = 0
            for idx, out in self.sam.propagate_in_video(inference_state=state, start_frame_idx=0,
                                                        max_frame_num_to_track=None, reverse=False):
                m = np.asarray(out["out_binary_masks"])
                if len(m):
                    masks[idx] = m.any(0)
                n += 1
                if n % 8 == 0:
                    emit("frames", id=rid, written=done + span * n // len(frames), total=len(frames))
        del state
        return masks

    def _refine(self, frame, mask, r_in: int, r_out: int):
        """Trimapa z tvrdé masky + ViTMatte jen ve výřezu kolem postavy (méně VRAM a času)."""
        import numpy as np
        import torch
        from scipy.ndimage import distance_transform_edt

        h, w = mask.shape
        if not mask.any():
            return np.zeros((h, w), np.float32)
        ys, xs = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        m = r_out + 32
        y0, y1 = max(0, ys[0] - m), min(h, ys[-1] + 1 + m)
        x0, x1 = max(0, xs[0] - m), min(w, xs[-1] + 1 + m)
        sub, img = mask[y0:y1, x0:x1], frame[y0:y1, x0:x1]
        sh, sw = sub.shape
        tri = np.full((sh, sw), 0.5, np.float32)
        tri[distance_transform_edt(~sub) > r_out] = 0.0
        if sub.all():
            tri[:] = 1.0
        else:
            tri[distance_transform_edt(sub) > r_in] = 1.0
        x = np.concatenate([(img / 255.0 - 0.5) / 0.5, tri[..., None]], -1).transpose(2, 0, 1).astype(np.float32)
        x = np.pad(x, ((0, 0), (0, -sh % 32), (0, -sw % 32)), mode="edge")
        with torch.autocast("cuda", torch.float16):
            a = self.matte(torch.from_numpy(x)[None].cuda()).alphas
        a = a[0, 0, :sh, :sw].float().clamp(0, 1).cpu().numpy()
        a[tri == 0] = 0.0
        a[tri == 1] = 1.0
        full = np.zeros((h, w), np.float32)
        full[y0:y1, x0:x1] = a
        return full

    def run(self, req: dict) -> None:
        import numpy as np
        import torch

        if self.sam is None:
            raise RuntimeError("Model is not loaded.")
        out_dir = Path(req["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        frames = self._read(req["video"])
        if len(frames) != req["num_frames"]:
            raise RuntimeError(f"Read {len(frames)} frames, expected {req['num_frames']}.")
        h, w = frames[0].shape[:2]
        if (w, h) != (req["cli_width"] // 2, req["cli_height"] // 2):
            raise RuntimeError(f"Unexpected input size {w}×{h}.")
        picked = [p for p in req.get("picks", []) if Path(p).exists()]
        prompts = self._prompts(req)
        # postup: polovina snímků = sledování, polovina = okraje
        n, half = len(frames), len(frames) // 2
        union = [np.zeros((h, w), bool) for _ in frames]
        for k, prompt in enumerate(prompts):
            found = self._track(frames, prompt, float(req.get("threshold", 0.5)), req["id"],
                                half * k // len(prompts), half // len(prompts))
            hits = sum(bool(m.any()) for m in found)
            if not hits:
                emit("log", level="WARNING", message=f"SAM 3.1 found nothing for “{prompt}” in this segment.")
            for a, b in zip(union, found):
                a |= b
        self.gone = None  # odebrané věci: okraj dopočítá model, vnitřek musí být čistá nula
        if picked:
            from picks import combine, load_masks, removed

            masks = {k: v for p in picked for k, v in load_masks(p).items()}
            keep = set(req.get("keep", []))
            union = list(combine(np.stack(union), masks, keep))
            self.gone = removed(masks, keep)
        if self.vmm:
            self._refine_videomama(frames, union, req, out_dir, half)
        else:
            self._refine_vitmatte(frames, union, req, out_dir, half)
        peak = torch.cuda.max_memory_allocated() / 1024**3
        (out_dir / "DONE").write_text(json.dumps({"frames": n, "seconds": time.time() - t0}), "utf-8")
        emit("done", id=req["id"], frames=n, seconds=round(time.time() - t0, 2), peak_vram_gb=round(peak, 2))

    @staticmethod
    def _prompts(req: dict) -> list[str]:
        """Prázdný text = „person“; s klikacím výběrem znamená prázdný text „jen to, na co se kliklo“."""
        found = [p.strip() for p in str(req.get("prompt") or "").split(",") if p.strip()]
        return found or ([] if "keep" in req else ["person"])

    def picks(self, req: dict) -> None:
        """Sleduje naklikané věci v jednom úseku; zadání = body, nebo maska ze sousedního úseku."""
        from picks import load_masks, save_masks, track

        t0 = time.time()
        frames = self._read(req["video"])
        seeds, cache = [], {}
        for s in req["seeds"]:
            if "from" in s:
                path, idx = s["from"]
                if path not in cache:
                    cache[path] = load_masks(path)
                s = {"id": s["id"], "frame": s["frame"], "mask": cache[path][s["id"]][idx]}
            seeds.append(s)
        n = len(frames)
        masks = track(self.sam, frames, seeds,
                      lambda i, c: emit("frames", id=req["id"], written=n * i // c, total=n))
        save_masks(req["out"], masks)
        emit("done", id=req["id"], frames=n, seconds=round(time.time() - t0, 2),
             found={k: int(m.any((1, 2)).sum()) for k, m in masks.items()})

    def pick_preview(self, req: dict) -> None:
        """Jeden snímek: co se vyklíčuje podle textu a bodů. PNG: 0 = pozadí, 1 = odebráno, 2 = zůstane."""
        import numpy as np
        from PIL import Image
        from picks import combine, track

        frame = np.asarray(Image.open(req["image"]).convert("RGB"))
        base = np.zeros(frame.shape[:2], bool)
        for p in self._prompts(req):
            # s jediným snímkem SAM 3.1 podle textu nevrátí nic – proto dvakrát tentýž
            base |= self._track([frame, frame], p, float(req.get("threshold", 0.5)), req["id"], 0, 0)[0]
        masks = track(self.sam, [frame], req["seeds"]) if req["seeds"] else {}
        keep = set(req.get("keep", []))
        res = combine(base[None], masks, keep)[0]
        gone = np.zeros_like(base)
        for k, m in masks.items():
            if k not in keep:
                gone |= m[0]
        Image.fromarray((res * 2 + (gone & ~res)).astype(np.uint8)).save(req["out"])
        emit("done", id=req["id"], frames=1, text_px=int(base.sum()),
             share={k: float(m[0].mean()) for k, m in masks.items()})

    def _save(self, a, out_dir: Path, i: int) -> None:
        import numpy as np
        from PIL import Image

        if self.gone is not None and self.gone[i].any():
            from scipy.ndimage import binary_erosion, gaussian_filter

            core = binary_erosion(self.gone[i], iterations=2).astype(np.float32)
            a = np.minimum(a, 1.0 - np.clip(gaussian_filter(core, 1.0) * 1.5, 0, 1))
        Image.fromarray(np.round(a * 65535.0).astype(np.uint16)).save(out_dir / f"{i:06d}.png", compress_level=1)

    def _refine_videomama(self, frames, union, req: dict, out_dir: Path, half: int) -> None:
        import torch

        n = len(frames)
        total = self.vmm.total_gb
        small = total < 20
        if small:  # SAM uvolní kartu, VideoMaMa si bere ~6 GB
            self.sam.to("cpu")
        torch.cuda.empty_cache()

        def prog(done: int) -> None:
            emit("frames", id=req["id"], written=half + done * (n - half) // n, total=n)

        try:
            # strop paměti: bez něj si konvoluce dekodéru vezmou celou kartu a ve Windows přetečou do RAM (10× pomaleji)
            if small:
                torch.cuda.set_per_process_memory_fraction(min(1.0, 6.5 / total))
            try:
                al = self.vmm.run(frames, union, int(req.get("model_side", 1024)), True, 42, prog)
            except torch.OutOfMemoryError:
                emit("log", level="WARNING", message="VideoMaMa: not enough VRAM within the limit, retrying without it.")
                torch.cuda.set_per_process_memory_fraction(1.0)
                al = self.vmm.run(frames, union, int(req.get("model_side", 1024)), True, 42, prog)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
            if small:
                torch.cuda.empty_cache()
                self.sam.to("cuda")
        for i, a in enumerate(al):
            self._save(a, out_dir, i)

    def _refine_vitmatte(self, frames, union, req: dict, out_dir: Path, half: int) -> None:
        import torch

        n = len(frames)
        h, w = frames[0].shape[:2]
        scale = max(w, h) / 1280.0
        r_out = max(2, round(float(req.get("edge_band", 22)) * scale))
        r_in = max(2, round(min(float(req.get("edge_band", 22)) * 0.55, 20) * scale))
        torch.cuda.empty_cache()
        for i, (f, m) in enumerate(zip(frames, union)):
            a = self._refine(f, m, r_in, r_out)
            self._save(a, out_dir, i)
            if (i + 1) % 8 == 0:
                emit("frames", id=req["id"], written=half + (i + 1) * (n - half) // n, total=n)


def main() -> None:
    import logging

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    sys.stdout = sys.stderr  # výpisy knihoven nesmí rozbít protokol
    worker = Worker()
    emit("ready", pid=os.getpid(), python=sys.version.split()[0])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            emit("error", kind="protocol", message="Invalid JSON command.")
            continue
        cmd = req.get("cmd")
        try:
            if cmd in ("load", "run", "picks", "pick_preview"):
                import torch

                with torch.inference_mode():
                    getattr(worker, cmd)(req)
            elif cmd == "ping":
                emit("pong")
            elif cmd == "quit":
                emit("bye")
                return
            else:
                emit("error", kind="protocol", message=f"Unknown command {cmd}")
        except Exception as exc:  # noqa: BLE001
            kind = "oom" if _is_oom(exc) else ("missing_model" if isinstance(exc, FileNotFoundError) else "other")
            emit("error", kind=kind, id=req.get("id"), message=str(exc)[:2000],
                 traceback=traceback.format_exc()[-6000:])


if __name__ == "__main__":
    main()
