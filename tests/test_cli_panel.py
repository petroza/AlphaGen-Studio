"""CLI rozhraní pro panel v After Effects (přepis nastavení, JSON události)."""

from __future__ import annotations

import json

from alphagen_studio.cli import JsonListener, _apply_overrides
from alphagen_studio.engine import JobSettings


def test_overrides_only_given_values():
    js = JobSettings(long_side=1280, segment_frames=97, overlap=8)
    js.matte.temporal = 0.3
    _apply_overrides(js, {"matte": {"erode_dilate": -2.0, "unknown": 1}, "overlap": 16, "scene_cuts": False,
                          "export": {"alpha_mode": "premultiplied"}, "long_side": None})
    assert js.matte.erode_dilate == -2.0 and js.matte.temporal == 0.3  # neuvedené zůstávají z profilu
    assert js.overlap == 16 and js.segment_frames == 97 and js.long_side == 1280
    assert js.scene_cuts is False and js.export.alpha_mode == "premultiplied"


def test_json_events(capsys):
    lis = JsonListener()
    lis.stage("Export")
    lis.progress(5, 10, 3.0, "frame 5/10")
    lis.failed("boom", "oom", ["lower resolution"])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("@@AGE ")]
    evs = [json.loads(ln[6:]) for ln in lines]
    assert [e["ev"] for e in evs] == ["stage", "progress", "failed"]
    assert evs[1]["done"] == 5 and evs[2]["kind"] == "oom"
