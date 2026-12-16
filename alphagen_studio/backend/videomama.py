"""Maska → jemná průhlednost modelem VideoMaMa (jednokrokový UNet nad VAE ze Stable Video Diffusion).

Vlastní implementace nad ``diffusers`` (Apache 2.0); kód autorů (CC BY-NC) tu není. Váhy mají Stability AI
Community License – viz THIRD_PARTY_NOTICES.md.

Model umí jen 16 snímků najednou → úsek se počítá po oknech s překryvem a prolnutím. Obrazový enkodér se nenačítá
(model dostává místo jeho výstupu nuly). V kartě je vždy jen ten díl, který právě počítá.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable

WINDOW, STEP = 16, 11  # 5 snímků překryv
DECODE = 4  # dekodér po 4 snímcích (8 chce 11 GB)


def windows(n: int) -> list[tuple[int, int]]:
    """Okna délky WINDOW přes n snímků; poslední je zarovnané na konec (krátký klip = jedno kratší okno)."""
    if n <= WINDOW:
        return [(0, n)]
    out, s = [], 0
    while s + WINDOW < n:
        out.append((s, s + WINDOW))
        s += STEP
    return [*out, (n - WINDOW, n)]


def fit_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    """Rozměr pro model: plocha jako long_side × 9/16, strany násobky 64, poměr stran co nejblíž originálu."""
    s = (long_side * long_side * 9 / 16 / (w * h)) ** 0.5
    return max(64, round(w * s / 64) * 64), max(64, round(h * s / 64) * 64)


def crop_box(masks, w: int, h: int, margin: float = 0.12) -> tuple[int, int, int, int] | None:
    """Společný výřez (x0, y0, x1, y1) kolem masky v celém okně; None = maska je prázdná."""
    import numpy as np

    u = np.any(np.stack(masks), 0)
    if not u.any():
        return None
    ys, xs = np.where(u.any(1))[0], np.where(u.any(0))[0]
    mx, my = max(32, int((xs[-1] - xs[0]) * margin)), max(32, int((ys[-1] - ys[0]) * margin))
    x0, x1, y0, y1 = xs[0] - mx, xs[-1] + 1 + mx, ys[0] - my, ys[-1] + 1 + my
    cw, ch = x1 - x0, y1 - y0  # příliš protáhlý výřez rozšířit na nejvýš 2:1 / 1:2
    if cw < ch / 2:
        x0, x1 = x0 - (ch // 2 - cw) // 2, x1 + (ch // 2 - cw) // 2
    elif ch < cw / 2:
        y0, y1 = y0 - (cw // 2 - ch) // 2, y1 + (cw // 2 - ch) // 2
    return int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))


@contextlib.contextmanager
def low_memory_attention():
    """Pozornost nad velkým obrazem po 2 snímcích – stejný výsledek, menší špička VRAM. Platí jen uvnitř bloku
    (funkci sdílí i SAM 3.1)."""
    import torch
    import torch.nn.functional as F

    base = F.scaled_dot_product_attention

    def chunked(q, k, v, *args, **kw):
        if args or kw.get("attn_mask") is not None or q.shape[0] <= 2 or q.shape[-2] < 2000:
            return base(q, k, v, *args, **kw)
        return torch.cat([base(q[i:i + 2], k[i:i + 2], v[i:i + 2], **kw) for i in range(0, len(q), 2)])

    F.scaled_dot_product_attention = chunked
    try:
        yield
    finally:
        F.scaled_dot_product_attention = base


class VideoMaMa:
    def __init__(self, unet_dir: str, vae_dir: str, deps: str) -> None:
        import torch

        if deps not in sys.path:
            sys.path.append(deps)
        from diffusers import AutoencoderKLTemporalDecoder, UNetSpatioTemporalConditionModel

        self.vae = AutoencoderKLTemporalDecoder.from_pretrained(vae_dir, variant="fp16", torch_dtype=torch.float16,
                                                                local_files_only=True).eval()
        self.unet = UNetSpatioTemporalConditionModel.from_pretrained(unet_dir, torch_dtype=torch.float16,
                                                                     local_files_only=True).eval()
        self.total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

    # ------------------------------------------------------------------
    def _encode(self, x, gen):
        import torch

        return torch.cat([self.vae.encode(x[i:i + 2]).latent_dist.sample(gen) for i in range(0, len(x), 2)])

    def _window(self, img, msk, seed: int):
        """img, msk: T×3×H×W v rozsahu −1…1 (fp16, CUDA) → T×H×W 0…1 (CPU)."""
        import torch

        n = len(img)
        gen = torch.Generator("cuda").manual_seed(seed)
        self.vae.to("cuda")
        cond, mask = self._encode(img, gen), self._encode(msk, gen)
        self.vae.to("cpu")
        noise = torch.randn(cond.shape, generator=gen, device="cuda", dtype=cond.dtype)
        self.unet.to("cuda")
        ids = torch.tensor([[7.0, 127.0, 0.0]], device="cuda", dtype=cond.dtype)  # fps, pohyb, šum – hodnoty z tréninku
        empty = torch.zeros(1, 1, self.unet.config.cross_attention_dim, device="cuda", dtype=cond.dtype)
        lat = self.unet(torch.cat([noise, cond, mask], 1)[None], torch.ones(1, device="cuda", dtype=torch.long), empty,
                        added_time_ids=ids).sample[0]
        self.unet.to("cpu")
        torch.cuda.empty_cache()
        self.vae.to("cuda")
        lat = lat / self.vae.config.scaling_factor
        out = [self.vae.decode(lat[i:i + DECODE], num_frames=len(lat[i:i + DECODE])).sample.float().mean(1).cpu()
               for i in range(0, n, DECODE)]
        self.vae.to("cpu")
        torch.cuda.empty_cache()
        return (torch.cat(out) / 2 + 0.5).clamp(0, 1).numpy()

    def run(self, frames, masks, long_side: int = 1024, crop: bool = True, seed: int = 42,
            progress: Callable[[int], None] | None = None):
        """frames: list RGB uint8 H×W×3, masks: list bool H×W → list float32 H×W."""
        import numpy as np
        import torch
        from PIL import Image

        h, w = frames[0].shape[:2]
        acc = [np.zeros((h, w), np.float32) for _ in frames]
        weight = np.zeros(len(frames), np.float32)
        wins = windows(len(frames))
        for wi, (a, b) in enumerate(wins):
            box = crop_box(masks[a:b], w, h) if crop else (0, 0, w, h)
            if box is None or not any(m.any() for m in masks[a:b]):
                part = None
            else:
                x0, y0, x1, y1 = box
                size = fit_size(x1 - x0, y1 - y0, long_side)
                rs = lambda im: np.asarray(im.resize(size, Image.Resampling.BILINEAR), np.float32)  # noqa: E731,B023
                img = np.stack([rs(Image.fromarray(np.ascontiguousarray(f[y0:y1, x0:x1]))) for f in frames[a:b]])
                msk = np.stack([rs(Image.fromarray(m[y0:y1, x0:x1].astype(np.uint8) * 255)) for m in masks[a:b]])
                to = lambda x: torch.from_numpy(x / 127.5 - 1).cuda().to(torch.float16)  # noqa: E731
                with low_memory_attention():
                    part = self._window(to(img).permute(0, 3, 1, 2), to(msk)[:, None].repeat(1, 3, 1, 1), seed)
            # prolnutí podle skutečného překryvu se sousedními okny (poslední okno se může překrývat víc)
            left = wins[wi - 1][1] - a if wi else 0
            right = b - wins[wi + 1][0] if wi + 1 < len(wins) else 0
            for k in range(b - a):
                g = min(1.0, (k + 1) / (left + 1) if left else 1.0, (b - a - k) / (right + 1) if right else 1.0)
                weight[a + k] += g
                if part is not None:
                    al = Image.fromarray(part[k]).resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
                    acc[a + k][y0:y1, x0:x1] += g * np.asarray(al).clip(0, 1)
            if progress:
                progress(b)
        return [x / g for x, g in zip(acc, weight)]
