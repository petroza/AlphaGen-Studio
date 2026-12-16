"""Klikací výběr pro SAM 3.1: každý klik = jedna věc, která se přidá (keep) nebo odebere (remove).

Věc se sleduje přímo trackerem SAM 3.1 (bez detekce podle textu) dopředu i dozadu od snímku, kde je zadaná –
bodem, nebo maskou převzatou ze sousedního úseku dlouhého videa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_masks(path: str | Path, masks: dict[str, np.ndarray]) -> None:
    """{id: bool N×H×W} → zabalené bity (stovky snímků = jednotky MB)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **{f"m_{k}": np.packbits(m, axis=-1) for k, m in masks.items()},
                        shape=np.array(next(iter(masks.values())).shape))
    tmp.replace(path)


def load_masks(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        w = int(z["shape"][2])
        return {k[2:]: np.unpackbits(z[k], axis=-1, count=w).astype(bool) for k in z.files if k.startswith("m_")}


def combine(base: np.ndarray, masks: dict[str, np.ndarray], keep: set[str]) -> np.ndarray:
    """(text ∪ přidané) − odebrané."""
    out = base.copy()
    for k, m in masks.items():
        if k in keep:
            out |= m
    for k, m in masks.items():
        if k not in keep:
            out &= ~m
    return out


def _features(sam, state, f: int) -> None:
    """Příznaky snímku pro tracker. Jen obrazová síť – bez detekce podle textu je to ~2× rychlejší."""
    from sam3.model.data_misc import NestedTensor

    cache = state["feature_cache"]
    if f in cache:
        return
    img = state["input_batch"].img_batch.tensors[f]
    raw = sam.detector.backbone.forward_image(NestedTensor(img[None].cuda(), None))

    def pack(src: dict, dec) -> dict:
        x = [getattr(v, "tensors", v) for v in src["backbone_fpn"]]
        x = [dec.conv_s0(x[0]), dec.conv_s1(x[1]), x[2]]
        return {"vision_features": x[-1], "vision_mask": None, "vision_pos_enc": src["vision_pos_enc"],
                "backbone_fpn": [NestedTensor(v, None) for v in x]}

    for k in [k for k in cache if isinstance(k, int)]:
        del cache[k]
    cache[f] = (img, {"interactive": pack(raw["interactive"], sam.tracker.interactive_sam_mask_decoder),
                      "sam2_backbone_out": pack(raw["sam2_backbone_out"], sam.tracker.sam_mask_decoder)})


def removed(masks: dict[str, np.ndarray], keep: set[str]) -> np.ndarray | None:
    gone = [m for k, m in masks.items() if k not in keep]
    return np.logical_or.reduce(gone) if gone else None


def track(sam, frames: list[np.ndarray], seeds: list[dict], progress=None) -> dict[str, np.ndarray]:
    """``seeds``: {"id", "frame", "points": [[x, y]…] 0–1, "labels": [1/0…]} nebo {"id", "frame", "mask": H×W bool}."""
    import torch
    from PIL import Image

    h, w = frames[0].shape[:2]
    n = len(frames)
    out = {s["id"]: np.zeros((n, h, w), bool) for s in seeds}
    trk = sam.tracker
    with torch.autocast("cuda", torch.bfloat16):
        state = sam.init_state([Image.fromarray(f) for f in frames], offload_video_to_cpu=True)
        live = []  # (id, snímek, stav trackeru)
        for s in seeds:
            t = int(s["frame"])
            _features(sam, state, t)
            st = sam._init_new_sam2_state(state)
            if "mask" in s:
                if not s["mask"].any():
                    continue  # věc na hranici úseku není vidět
                trk.add_new_masks(st, t, [1], torch.from_numpy(np.ascontiguousarray(s["mask"]))[None])
            else:
                trk.add_new_points(inference_state=st, frame_idx=t, obj_id=1,
                                   points=torch.tensor(s["points"], dtype=torch.float32),
                                   labels=torch.tensor(s["labels"], dtype=torch.int32),
                                   clear_old_points=True, rel_coordinates=True, use_prev_mem_frame=False)
            trk.propagate_in_video_preflight(st, run_mem_encoder=True)
            live.append((s["id"], t, st))
        if not live:
            return out
        first, last = min(t for _, t, _ in live), max(t for _, t, _ in live)
        steps = [(f, False) for f in range(first, n)] + [(f, True) for f in range(last - 1, -1, -1)]
        for i, (f, rev) in enumerate(steps):
            todo = [(k, st) for k, t, st in live if (f < t if rev else f >= t)]
            if todo:
                _features(sam, state, f)
            for k, st in todo:
                for _, _, _, video_res, score in trk.propagate_in_video(
                        st, start_frame_idx=f, max_frame_num_to_track=0, reverse=rev, tqdm_disable=True):
                    if float(score.float().max()) > 0:
                        out[k][f] = (video_res[0, 0] > 0).cpu().numpy()
            if progress and i % 8 == 0:
                progress(i, len(steps))
        del state, live
    return out
