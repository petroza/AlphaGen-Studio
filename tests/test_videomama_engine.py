"""Engine „SAM 3.1 + VideoMaMa“ – okna, výřez, napojení (bez GPU)."""

from __future__ import annotations

import numpy as np

from alphagen_studio.backend.videomama import STEP, WINDOW, crop_box, fit_size, windows
from alphagen_studio.config import AppSettings
from alphagen_studio.engine import JobSettings
from alphagen_studio.models import ModelManager
from alphagen_studio.video_io import probe
from tests.conftest import FFPROBE
from tests.test_engine_sync import make_engine, run


def test_windows_cover_every_frame_with_overlap():
    for n in (1, 9, 16, 17, 25, 49, 97, 121):
        w = windows(n)
        assert w[0][0] == 0 and w[-1][1] == n
        assert all(b - a <= WINDOW for a, b in w)
        assert all(w[i + 1][0] <= w[i][1] - (WINDOW - STEP) for i in range(len(w) - 1))


def test_fit_size_and_crop():
    assert fit_size(1920, 1080, 1024) == (1024, 576)
    w, h = fit_size(400, 800, 1024)
    assert w % 64 == h % 64 == 0 and h > w and w * h < 1024 * 576 * 1.15
    m = np.zeros((720, 1280), bool)
    assert crop_box([m], 1280, 720) is None
    m[100:600, 600:660] = True
    x0, y0, x1, y1 = crop_box([m], 1280, 720)
    assert 0 <= x0 < 600 and x1 > 660 and y0 < 100 and y1 > 600
    assert (x1 - x0) * 2.1 >= (y1 - y0)


def test_runs_and_has_own_cache(media, tmp_path):
    eng = make_engine(tmp_path)
    eng.models.missing = lambda engine="alphagen": [] if engine == "videomama" else ["x"]
    js = JobSettings(in_frame=0, out_frame=40, engine="videomama", segment_frames=121, output_dir=str(tmp_path / "o"), base_name="s")
    js.export.formats = ["matte_png"]
    lis = run(eng, media["mp4"], js)
    assert lis.error is None, lis.error
    assert lis.report["frames"] == 40
    info = probe(str(media["mp4"]), FFPROBE)
    dirs = {str(eng.plan_job(info, JobSettings(out_frame=40, engine=e))[2]) for e in ("alphagen", "sam3", "videomama")}
    assert len(dirs) == 3
    eng.shutdown()


def test_model_list(tmp_path):
    mm = ModelManager(AppSettings(models_dir=str(tmp_path)))
    assert len(mm.missing("videomama")) == 5
    assert mm.videomama_paths()["videomama_dir"].endswith("unet") and mm.videomama_paths()["svd_vae_dir"].endswith("vae")
