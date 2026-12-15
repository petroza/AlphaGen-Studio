"""Engine „SAM 3.1 + ViTMatte“ – napojení (bez GPU, s testovacím workerem)."""

from __future__ import annotations

from alphagen_studio.config import AppSettings
from alphagen_studio.engine import JobSettings
from alphagen_studio.gpu import GpuInfo
from alphagen_studio.models import ModelManager
from alphagen_studio.profiles import apply_profile
from alphagen_studio.video_io import probe
from tests.conftest import FFPROBE
from tests.test_engine_sync import make_engine, run


def test_sam_runs_without_alphagen_models(media, tmp_path):
    eng = make_engine(tmp_path)
    eng.models.missing = lambda engine="alphagen": [] if engine == "sam3" else ["x"]
    js = JobSettings(in_frame=0, out_frame=40, engine="sam3", segment_frames=121, output_dir=str(tmp_path / "o"), base_name="s")
    js.export.formats = ["matte_png"]
    lis = run(eng, media["mp4"], js)
    eng.shutdown()
    assert lis.error is None, lis.error
    assert lis.report["frames"] == 40


def test_cache_key_differs_by_engine_and_prompt(media, tmp_path):
    eng = make_engine(tmp_path)
    info = probe(str(media["mp4"]), FFPROBE)
    dirs = {str(eng.plan_job(info, JobSettings(out_frame=40, **k))[2]) for k in (
        {}, {"engine": "sam3"}, {"engine": "sam3", "sam_prompt": "person, guitar"}, {"engine": "sam3", "sam_edge": 40})}
    assert len(dirs) == 4
    js = JobSettings(out_frame=40, engine="sam3")
    eng.plan_job(info, js)
    js.engine = "alphagen"  # přepnutí zpět nesmí nechat dekodér „sam3“
    eng.plan_job(info, js)
    assert js.vae in ("conv", "diffvae")


def test_profile_and_models(tmp_path):
    g = GpuInfo(0, "RTX", 12 * 1024, 0, 0, "")
    js = apply_profile(JobSettings(engine="sam3"), "fast", 1920, 1080, g, 64)
    assert (js.long_side, js.segment_frames) == (1280, 121)
    mm = ModelManager(AppSettings(models_dir=str(tmp_path)))
    assert len(mm.missing("sam3")) == 3 and not mm.all_present("sam3")
    assert mm.sam_paths()["vitmatte_dir"].endswith("vitmatte")
    assert JobSettings.from_dict(js.to_dict()).engine == "sam3"
