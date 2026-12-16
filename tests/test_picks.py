"""Klikací výběr: plán sledování přes úseky, skládání masek, ovládání v náhledu (bez GPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from alphagen_studio.cli import parse_pick
from alphagen_studio.engine import JobSettings, pick_seeds, plan_picks, to_canvas
from alphagen_studio.segmentation import compute_geometry, plan_segments_shots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alphagen_studio" / "backend"))
import picks as P  # noqa: E402, N812


def pick(f, keep=True, x=0.5, y=0.5):
    return {"f": f, "x": x, "y": y, "keep": keep}


def reached(plan, pid):
    return {k for _, k, seeds in plan for s in seeds if s["id"] == pid}


def test_pick_spreads_both_ways_but_not_over_a_cut():
    segs = plan_segments_shots(600, 121, 16, [300])
    shot1 = {k for k, s in enumerate(segs) if s.start < 300}
    plan = plan_picks([pick(1000 + 150), pick(1000 + 400, False)], segs, 1000)
    assert reached(plan, "p0") == shot1 and reached(plan, "p1") == set(range(len(segs))) - shot1
    done = set()
    for name, k, seeds in plan:
        assert len({s["id"] for s in seeds}) == len(seeds)
        for s in seeds:
            assert 0 <= s["frame"] < segs[k].length
            if "from" in s:  # zdroj musí být spočítaný dřív, obsahovat danou věc a ukazovat na stejný snímek
                src, j, idx = s["from"]
                assert (src, j, s["id"]) in done
                assert segs[j].start + idx == segs[k].start + s["frame"]
        done |= {(name, k, s["id"]) for s in seeds}


def test_each_segment_gets_each_pick_once():
    segs = plan_segments_shots(700, 121, 16, [])
    plan = plan_picks([pick(5), pick(350), pick(690)], segs, 0)
    for pid in ("p0", "p1", "p2"):
        ks = [k for _, k, seeds in plan for s in seeds if s["id"] == pid]
        assert sorted(ks) == list(range(len(segs)))


def test_outside_range_is_ignored():
    assert plan_picks([pick(5)], plan_segments_shots(100, 49, 8, []), 50) == []


def test_opposite_clicks_refine_each_other():
    a, b = pick_seeds([pick(3, True, 0.1, 0.2), pick(3, False, 0.3, 0.4), pick(9)], {3})
    assert a["labels"] == [1, 0] and a["points"] == [[0.1, 0.2], [0.3, 0.4]] and b["points"][0] == [0.3, 0.4]


def test_box():
    box = parse_pick("+3:0.5,0.6,0.1,0.2")
    assert box == {"f": 3, "x": 0.1, "y": 0.2, "x2": 0.5, "y2": 0.6, "keep": True}
    a, b, _ = pick_seeds([box, pick(3, False, 0.3, 0.3), pick(3, False, 0.9, 0.9)], {3})
    assert a["points"] == [[0.1, 0.2], [0.5, 0.6], [0.3, 0.3]] and a["labels"] == [2, 3, 0]
    assert b["labels"] == [1]  # rámeček se jako opačný bod nepoužívá
    with pytest.raises(ValueError):
        parse_pick("3:0.5")


def test_canvas_coordinates_with_padding():
    geo = compute_geometry(1920, 1080, None)
    (x, y), = to_canvas({"points": [[1.0, 1.0]]}, geo)["points"]
    assert x * geo.pad_w == pytest.approx(geo.pad_left + geo.work_w) and y * geo.pad_h == pytest.approx(geo.pad_top + geo.work_h)


def test_masks_roundtrip_and_combine(tmp_path):
    rng = np.random.default_rng(1)
    m = {"p0": rng.random((5, 33, 45)) > 0.5, "p1": rng.random((5, 33, 45)) > 0.5}
    P.save_masks(tmp_path / "a.npz", m)
    back = P.load_masks(tmp_path / "a.npz")
    assert all((back[k] == m[k]).all() for k in m)
    base = rng.random((5, 33, 45)) > 0.5
    assert (P.combine(base, m, {"p0"}) == ((base | m["p0"]) & ~m["p1"])).all()


def test_cli_and_cache_key():
    assert parse_pick("+120:0.4,0.5") == {"f": 120, "x": 0.4, "y": 0.5, "keep": True}
    assert parse_pick("-3:0.1,1")["keep"] is False

    class Info:
        path, nb_frames = "a", 10

    geo = compute_geometry(1280, 720, None)
    a, b = JobSettings(engine="sam3"), JobSettings(engine="sam3", picks=[pick(1)])
    assert "picks" not in a.inference_key(Info, geo) and a.inference_key(Info, geo) != b.inference_key(Info, geo)
    assert JobSettings.from_dict(b.to_dict()).picks == b.picks


def test_clicks_in_viewer(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from alphagen_studio.gui.preview import PreviewPanel

    app = QApplication.instance() or QApplication([])
    w = PreviewPanel()
    w.resize(900, 700)
    w.show()
    w.info = object()
    w.refresh = w.stop = lambda: None
    w.view.set_image(QImage(1280, 720, QImage.Format_RGB888))
    app.processEvents()
    w.view.fit_view()
    w.set_pick_available(True)
    w.pick_btn.setChecked(True)
    vp = w.view.viewport()

    def at(x, y):
        return w.view.mapFromScene(QPointF(x * 1280, y * 720))

    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, at(0.25, 0.5))
    QTest.mouseClick(vp, Qt.RightButton, Qt.NoModifier, at(0.75, 0.5))
    assert [p["keep"] for p in w.picks] == [True, False]
    assert w.picks[0]["x"] == pytest.approx(0.25, abs=0.01) and w.picks[1]["x"] == pytest.approx(0.75, abs=0.01)
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, at(0.5, 0.6))  # tažení = rámeček
    QTest.mouseMove(vp, at(0.45, 0.5))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, at(0.4, 0.4))
    box = w.picks.pop()
    assert [box[k] for k in ("x", "y", "x2", "y2")] == pytest.approx([0.4, 0.4, 0.5, 0.6], abs=0.01) and box["keep"]
    w._sync_dots()
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, at(0.25, 0.5))  # klik na tečku ji smaže
    assert [p["keep"] for p in w.picks] == [False]
    w.show_pick_mask(0, np.full((90, 160), 2, np.uint8))
    assert not w.view.overlay.pixmap().isNull()
    w.set_mode_index(1)
    assert not w.pick_btn.isChecked() and w.view.overlay.pixmap().isNull()
    w.shutdown()
