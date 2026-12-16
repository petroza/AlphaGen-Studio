"""Hlavní okno TN Keyer."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from PySide6.QtCore import QByteArray, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, __version__
from ..backend.client import check_environment
from ..config import LOG_DIR, AppSettings
from ..engine import Engine, JobListener, JobSettings
from ..gpu import gpu_memory, list_gpus, ram_info
from ..logging_setup import LOGGER_NAME, CallbackHandler, get_logger
from ..models import SAM_ENGINES, ModelManager
from ..video_io import VideoError, normalize_vfr, probe
from ..jobqueue import JobQueue, QueueItem, QueueRunner
from .bottom_panel import BottomPanel
from .queue_panel import QueuePanel
from .input_panel import InputPanel
from .model_dialog import ModelDialog
from .preview import PreviewPanel
from .settings_panel import SettingsPanel

log = get_logger("gui")


class QtListener(QObject, JobListener):
    sig_log = Signal(str, str)
    sig_stage = Signal(str)
    sig_progress = Signal(int, int, object, str)
    sig_segment = Signal(int, int)
    sig_planned = Signal(object, int)
    sig_finished = Signal(dict)
    sig_failed = Signal(str, str, list)

    def log(self, level, msg):
        self.sig_log.emit(level, msg)
        if level != "PROGRESS":  # do souboru logs/alphagen.log
            log.log({"ERROR": 40, "WARNING": 30}.get(level, 20), msg)

    def stage(self, text):
        self.sig_stage.emit(text)
        log.info(text)

    def progress(self, done, total, eta_s, detail):
        self.sig_progress.emit(done, total, eta_s, detail)

    def segment_done(self, index, total):
        self.sig_segment.emit(index, total)

    def planned(self, cache, in_frame):
        self.sig_planned.emit(cache, in_frame)

    def finished(self, report):
        self.sig_finished.emit(report)

    def failed(self, message, kind, suggestions):
        self.sig_failed.emit(message, kind, suggestions)


class MainWindow(QMainWindow):
    sig_info_loaded = Signal(object, str)
    sig_info_error = Signal(str)
    sig_mem = Signal(object, float, float)
    sig_env = Signal(dict)
    sig_log = Signal(str, str)
    sig_queue_changed = Signal()
    sig_pick = Signal(int, object, str)
    sig_queue_done = Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.settings = AppSettings.load()
        self.settings.ensure_dirs()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1600, 980)
        self.engine = Engine(self.settings)
        self.models = self.engine.models
        self.gpus = list_gpus()
        self.engine.gpu_total_gb = self.gpus[0].total_gb if self.gpus else 0.0
        self.ram_total = ram_info()[1]
        self.input_path: str | None = None
        self.info = None
        self.running = False
        self._picking = self._pick_again = False  # počítá se náhled výběru / mezitím se kliklo znovu
        self._start_after_pick: tuple | None = None

        self.input_panel = InputPanel(self.settings)
        self.preview = PreviewPanel()
        self.settings_panel = SettingsPanel(self.settings, self.gpus, self.ram_total)
        self.settings_panel.estimator = lambda geo, segs, vae: self.engine.estimate_seconds(
            geo, segs, vae, self.settings_panel.gpu_index())
        self.bottom = BottomPanel()
        self.queue = JobQueue()
        self.queue_panel = QueuePanel(self.queue)
        self.bottom.add_queue_tab(self.queue_panel)
        self.queue_runner: QueueRunner | None = None

        def scroll(w: QWidget, min_w: int) -> QScrollArea:
            sa = QScrollArea()
            sa.setObjectName("Panel")
            sa.setWidget(w)
            sa.setWidgetResizable(True)
            sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            sa.setMinimumWidth(min_w)
            return sa

        top = QSplitter(Qt.Horizontal)
        top.addWidget(scroll(self.input_panel, 300))
        top.addWidget(self.preview)
        top.addWidget(scroll(self.settings_panel, 380))
        top.setSizes([320, 900, 400])
        top.setCollapsible(1, False)
        top.setStretchFactor(1, 1)
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(top)
        vsplit.addWidget(self.bottom)
        vsplit.setSizes([760, 220])
        self.splitters = (top, vsplit)
        c = QWidget()
        lay = QVBoxLayout(c)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(vsplit)
        self.setCentralWidget(c)

        self.listener = QtListener()
        self._build_menu()
        self._connect()
        self._shortcuts()
        self._restore_ui()

        # log z celé aplikace do spodního panelu
        self.sig_log.connect(self.bottom.append_log)
        # varování/chyby z modulů (ne z GUI – ty už v panelu jsou) do spodního logu
        handler = CallbackHandler(lambda lvl, msg: self.sig_log.emit(lvl, msg))
        handler.setLevel(logging.WARNING)
        handler.addFilter(lambda rec: not rec.name.startswith("alphagen.gui"))
        logging.getLogger(LOGGER_NAME).addHandler(handler)

        self.mem_timer = QTimer(self)
        self.mem_timer.timeout.connect(self._poll_memory)
        self.mem_timer.start(2000)
        self._poll_memory()
        QTimer.singleShot(300, self._startup_checks)

    # ------------------------------------------------------------------
    def _build_menu(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        a = QAction("Open Video…", self)
        a.setShortcut(QKeySequence.Open)
        a.triggered.connect(self.input_panel._pick_file)
        m.addAction(a)
        a = QAction("Open PNG Sequence…", self)
        a.triggered.connect(self.input_panel._pick_sequence)
        m.addAction(a)
        m.addSeparator()
        a = QAction("Open Output Folder", self)
        a.triggered.connect(lambda: os.startfile(self.settings_panel.output_dir()))  # noqa: S606
        m.addAction(a)
        m.addSeparator()
        a = QAction("Exit", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        m = mb.addMenu("&Models")
        a = QAction("Model Manager…", self)
        a.triggered.connect(self.open_models)
        m.addAction(a)
        a = QAction("Apply GPU Recommendation", self)
        a.triggered.connect(self.settings_panel.apply_recommendation)
        m.addAction(a)
        m = mb.addMenu("&Tools")
        a = QAction("Environment Diagnostics", self)
        a.triggered.connect(self._startup_checks)
        m.addAction(a)
        a = QAction("Open Log Folder", self)
        a.triggered.connect(lambda: os.startfile(str(LOG_DIR)))  # noqa: S606
        m.addAction(a)
        a = QAction("Open Work Folder (Segment Cache)", self)
        a.triggered.connect(lambda: os.startfile(self.settings.work_dir))  # noqa: S606
        m.addAction(a)
        a = QAction("Stop Inference Worker (Free VRAM)", self)
        a.triggered.connect(self._stop_worker)
        m.addAction(a)
        m = mb.addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self._about)
        m.addAction(a)

    def _connect(self) -> None:
        self.input_panel.fileChosen.connect(self.open_input)
        self.input_panel.rangeChanged.connect(self._range_changed)
        self.input_panel.setInRequested.connect(lambda: self._set_in_out(True))
        self.input_panel.setOutRequested.connect(lambda: self._set_in_out(False))
        self.settings_panel.matteChanged.connect(self.preview.set_matte_settings)
        self.settings_panel.planChanged.connect(self._update_cache_link)
        self.settings_panel.engineChanged.connect(self._engine_changed)
        self.settings_panel.prompt.editingFinished.connect(self._request_pick_preview)
        self.preview.picksChanged.connect(self._picks_changed)
        self.sig_pick.connect(self._on_pick_mask)
        self._engine_changed()
        self.bottom.start_btn.clicked.connect(lambda: self.start(False))
        self.bottom.quick_btn.clicked.connect(self.quick_test)
        self.bottom.export_btn.clicked.connect(lambda: self.start(True))
        self.bottom.cancel_btn.clicked.connect(self.cancel)
        L = self.listener  # noqa: N806
        L.sig_log.connect(self.bottom.append_log)
        L.sig_stage.connect(self._on_stage)
        L.sig_progress.connect(self.bottom.set_progress)
        L.sig_planned.connect(lambda c, a: self.preview.set_cache(c, a))
        L.sig_segment.connect(lambda i, n: self.preview.refresh_ready() or self.preview.refresh())
        L.sig_finished.connect(self._on_finished)
        L.sig_failed.connect(self._on_failed)
        self.sig_info_loaded.connect(self._on_info)
        self.sig_info_error.connect(lambda m: QMessageBox.warning(self, "Invalid video", m))
        self.sig_mem.connect(self._on_mem)
        self.sig_env.connect(self._on_env)
        qp = self.queue_panel
        qp.addCurrentRequested.connect(self._queue_add_current)
        qp.addFilesRequested.connect(self._queue_add_files)
        qp.startRequested.connect(self._queue_start)
        qp.stopRequested.connect(self._queue_stop)
        self.sig_queue_changed.connect(self._queue_changed)
        self.sig_queue_done.connect(self._queue_done)
        self._queue_changed()

    def _shortcuts(self) -> None:
        def sc(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.ApplicationShortcut)
            s.activated.connect(fn)

        sc(Qt.Key_Space, self.preview.toggle_play)
        sc(Qt.Key_Left, lambda: self.preview.step(-1))
        sc(Qt.Key_Right, lambda: self.preview.step(1))
        sc(Qt.SHIFT | Qt.Key_Left, lambda: self.preview.step(-10))
        sc(Qt.SHIFT | Qt.Key_Right, lambda: self.preview.step(10))
        sc(Qt.Key_I, lambda: self._set_in_out(True))
        sc(Qt.Key_O, lambda: self._set_in_out(False))
        for i in range(5):
            sc(Qt.Key_1 + i, lambda i=i: self.preview.set_mode_index(i))

    # ------------------------------------------------------------------
    def _startup_checks(self) -> None:
        ff = self.settings.ffmpeg_path()
        self.bottom.append_log("INFO" if ff else "ERROR", f"FFmpeg: {ff or 'NOT FOUND – run setup.bat'}")
        if not self.gpus:
            self.bottom.append_log("ERROR", "No NVIDIA GPU with CUDA found – AlphaGen inference will not run.")
        for g in self.gpus:
            self.bottom.append_log("INFO", f"GPU {g.label()}, driver {g.driver}")
        avail, total = ram_info()
        self.bottom.append_log("INFO", f"RAM: {total:.0f} GB ({avail:.0f} GB free)")
        threading.Thread(target=lambda: self.sig_env.emit(check_environment(self.settings.ltx_python_path())),
                         daemon=True).start()
        sam_ok = self.models.all_present("sam3")
        self.bottom.append_log("INFO", f"SAM 3.1 + ViTMatte models: {'OK' if sam_ok else 'not downloaded'}")
        missing = self.models.missing()
        if missing and not sam_ok:
            self.bottom.append_log("WARNING", f"{len(missing)} model file(s) missing "
                                              f"({self.models.total_missing_bytes() / 1024**3:.1f} GB).")

    def _on_env(self, env: dict) -> None:
        if env.get("ok"):
            self.bottom.append_log("INFO", f"Inference environment OK: Python {env.get('python')}, torch {env.get('torch')}, "
                                           f"CUDA {env.get('cuda')}, ltx_pipelines ✔, GPU {env.get('gpus')}")
        else:
            self.bottom.append_log("ERROR", f"Inference environment not ready: {env}")
        if self.models.missing() and self.models.missing("sam3") and not getattr(self, "_asked_models", False):
            self._asked_models = True
            r = QMessageBox.question(
                self, "AlphaGen Models",
                "No models are downloaded yet. SAM 3.1 + ViTMatte needs 2 GB and no account,\n"
                "AlphaGen needs ~67.5 GB and a Hugging Face token.\n\nOpen the Model Manager?")
            if r == QMessageBox.Yes:
                self.open_models()

    def open_models(self) -> None:
        dlg = ModelDialog(self.models, self)
        dlg.exec()
        self.engine.models = ModelManager(self.settings)
        self.models = self.engine.models
        self._prefer_ready_engine()

    def _prefer_ready_engine(self) -> None:
        """Stažený jen jeden engine → rovnou ho vybrat (grafik nic nenastavuje)."""
        sp = self.settings_panel
        if self.models.missing(sp.engine):
            ready = next((e for e in ("sam3", "alphagen", "videomama") if self.models.all_present(e)), None)
            if ready:
                sp.set_engine(ready)

    def _poll_memory(self) -> None:
        idx = self.settings_panel.gpu_index()

        def work():
            mem = gpu_memory(idx)
            avail, total = ram_info()
            self.sig_mem.emit(mem, avail, total)

        threading.Thread(target=work, daemon=True).start()

    def _on_mem(self, mem, avail: float, total: float) -> None:
        if mem:
            self.bottom.set_vram(*mem)
        self.bottom.set_ram(avail, total)

    # ------------------------------------------------------------------
    def open_input(self, path: str) -> None:
        if self.running:
            QMessageBox.information(self, APP_NAME, "The input can't be changed while processing.")
            return
        self.bottom.stage.setText(f"Loading {Path(path).name} …")
        self.settings.last_input_dir = str(Path(path).parent)
        self.settings.save()

        def work():
            try:
                info = probe(path, self.settings.ffprobe_path())
                src = path
                if info.is_vfr:
                    self.listener.stage("Variable frame rate video – converting to constant FPS (lossless)…")
                    cfr = Path(self.settings.cache_dir) / f"cfr_{abs(hash((path, os.path.getmtime(path))))}.mkv"
                    if not cfr.exists():
                        normalize_vfr(info, self.settings.ffmpeg_path(), cfr)
                    src = str(cfr)
                    info = probe(src, self.settings.ffprobe_path())
                self.sig_info_loaded.emit(info, src)
            except (VideoError, OSError) as exc:
                self.sig_info_error.emit(str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_info(self, info, src: str) -> None:
        self.info = info
        self.input_path = src
        self.input_panel.set_info(info)
        self.preview.set_source(info, self.settings.ffmpeg_path())
        self.settings_panel.set_source(info)
        self.settings_panel.set_range(0, info.nb_frames - 1)
        self.preview.set_range(0, info.nb_frames - 1)
        self.bottom.stage.setText(f"Loaded: {Path(info.seq_pattern or info.path).name}")
        for w in info.warnings:
            self.bottom.append_log("WARNING", w)
        self._update_cache_link()

    def _range_changed(self, a: int, b: int) -> None:
        self.preview.set_range(a, b)
        self.settings_panel.set_range(a, b)

    def _set_in_out(self, is_in: bool) -> None:
        if not self.info:
            return
        a, b = self.input_panel.range()
        f = self.preview.frame
        self.input_panel.set_range(f, max(f, b)) if is_in else self.input_panel.set_range(min(a, f), f)

    def job_settings(self) -> JobSettings:
        sp = self.settings_panel
        a, b = self.input_panel.range()
        return JobSettings(
            in_frame=a, out_frame=b + 1, long_side=sp.resolution.currentData() or 0,
            segment_frames=sp.seg_len.value(), overlap=sp.overlap.value(), seed=sp.seed.value(),
            gpu_index=sp.gpu_index(), quantization=sp.quant.currentData(), offload=sp.offload.currentData(),
            engine=sp.engine, sam_prompt=self._prompt(), sam_edge=sp.sam_edge.value(),
            picks=[dict(p) for p in self.preview.picks] if sp.engine in SAM_ENGINES else [],
            vae=sp.vae.currentData(), auto_despill=sp.mode == "auto",
            scene_cuts=sp.mode != "expert" or sp.scene_cuts.isChecked(),
            matte=sp.matte_settings(), export=sp.export_settings(), output_dir=sp.output_dir(),
            base_name=sp.base_name.text().strip(),
        )

    def _update_cache_link(self) -> None:
        if not self.info or self.running:
            return
        js = self.job_settings()
        cache = self.engine.find_cache(self.info, js)
        self.preview.set_cache(cache, js.in_frame)
        if cache is not None:
            n = int(cache.ready_mask().sum())
            if n:
                self.bottom.append_log("INFO", f"Found a cached matte for these settings: {n}/{cache.total} "
                                               "frames done (processing will resume).")

    # ------------------------------------------------------------------ klikací výběr
    def _engine_changed(self) -> None:
        self.preview.set_pick_available(self.settings_panel.engine in SAM_ENGINES)

    def _prompt(self) -> str:
        """Prázdné pole = „person“; s kliknutími znamená „jen to, na co se kliklo“."""
        if self.preview.picks and self.preview.pick_only.isChecked():
            return ""
        return self.settings_panel.prompt.text().strip() or ("" if self.preview.picks else "person")

    def _picks_changed(self) -> None:
        self._update_cache_link()
        self._request_pick_preview()

    def _request_pick_preview(self) -> None:
        if not self.info or not self.preview.pick_btn.isChecked() or self.running or self._queue_running():
            return
        if self._picking:
            self._pick_again = True
            return
        js = self.job_settings()
        if self.models.missing(js.engine):
            self.bottom.stage.setText("Download the models first (menu Models) to see the selection.")
            return
        self._picking, self._pick_again = True, False
        loaded = self.engine.client is not None and self.engine.client.alive()
        self.bottom.stage.setText("Selecting…" if loaded else "Loading SAM 3.1 – the first pick takes about 20 s…")
        info, frame, L = self.info, self.preview.frame, self.listener  # noqa: N806
        g = next((x for x in self.gpus if x.index == js.gpu_index), None)
        self.engine.cancel.clear()

        def work():
            try:
                self.sig_pick.emit(frame, self.engine.preview_picks(info, js, frame, L, g.total_gb if g else 0.0), "")
            except Exception as exc:  # noqa: BLE001
                self.sig_pick.emit(frame, None, str(exc) or type(exc).__name__)

        threading.Thread(target=work, daemon=True).start()

    def _on_pick_mask(self, frame: int, result, error: str) -> None:
        self._picking = False
        if self._start_after_pick is not None:  # Start zmáčknutý během náhledu
            args, self._start_after_pick = self._start_after_pick, None
            self.start(*args)
            return
        if self._pick_again:
            self._request_pick_preview()
            return
        if error:
            self.bottom.stage.setText("Selection preview failed – see the log")
            self.bottom.append_log("ERROR", f"Selection preview: {error}")
            return
        mask, ev = result
        self.preview.show_pick_mask(frame, mask)
        picks = self.preview.picks
        if picks and "x2" not in picks[-1] and 0 < ev.get("share", {}).get(f"p{len(picks) - 1}", 0) < 0.0005:
            text = "Only a small detail was selected – drag a box around the whole thing instead."
        elif not picks and not ev.get("text_px"):
            text = f"Nothing found for “{self._prompt()}” on this frame – click the subject or drag a box around it."
        else:
            text = "Click or drag a box to add, right button to remove. Then press Start processing."
        self.bottom.stage.setText(text)

    # ------------------------------------------------------------------
    def quick_test(self) -> None:
        """Turbo na ~2 s kolem aktuálního snímku – výsledek rovnou v náhledu (Před/Po), bez dialogu."""
        if not self.info or not self.input_path:
            QMessageBox.information(self, APP_NAME, "Load an input clip first.")
            return
        from ..profiles import apply_profile

        n = min(49, self.info.nb_frames)
        f = self.preview.frame
        a = max(0, min(self.info.nb_frames - n, f - n // 2))
        sp = self.settings_panel
        js = JobSettings(in_frame=a, out_frame=a + n, gpu_index=sp.gpu_index(), engine=sp.engine,
                         sam_prompt=self._prompt(), sam_edge=sp.sam_edge.value(),
                         picks=[dict(p) for p in self.preview.picks if a <= p["f"] < a + n]
                         if sp.engine in SAM_ENGINES else [],
                         output_dir=str(Path(self.settings.cache_dir) / "quick_test"), base_name="quick_test")
        g = next((x for x in self.gpus if x.index == js.gpu_index), None)
        apply_profile(js, "turbo", self.info.width, self.info.height, g, self.ram_total)
        js.export.formats = ["matte_png"]
        self._quick = f
        self.start(False, js)

    def start(self, export_only: bool, js_override: JobSettings | None = None) -> None:
        if self._queue_running():
            QMessageBox.information(self, APP_NAME, "The queue is running – stop it first.")
            return
        if not self.info or not self.input_path:
            QMessageBox.information(self, APP_NAME, "Load an input clip first.")
            return
        js = js_override or self.job_settings()
        if not js_override:
            self._quick = None
        if not js.export.formats:
            QMessageBox.warning(self, APP_NAME, "Select at least one export format.")
            return
        if not export_only and self.models.missing(js.engine):
            r = QMessageBox.question(self, APP_NAME, "Model files are missing. Open the Model Manager?")
            if r == QMessageBox.Yes:
                self.open_models()
            return
        if self._picking:
            self._start_after_pick = (export_only, js_override)
            self.bottom.stage.setText("Finishing the selection preview, then starting…")
            return
        self.preview.stop()
        self.preview.pick_btn.setChecked(False)
        self.running = True
        self.bottom.set_running(True)
        self.bottom.set_progress(0, 1, None, "")
        try:
            geo, segs, job_dir, total, _ = self.engine.plan_job(self.info, js)
            job_dir.mkdir(parents=True, exist_ok=True)
            from ..engine import MatteCache

            self.preview.set_cache(MatteCache(job_dir, segs, geo, total), js.in_frame)
        except (VideoError, ValueError) as exc:
            self._on_failed(str(exc), "other", [])
            return
        self._save_ui()
        g = next((x for x in self.gpus if x.index == js.gpu_index), None)
        self.engine.start(self.input_path, js, self.listener, export_only=export_only,
                          gpu_total_gb=g.total_gb if g else 0.0)

    def cancel(self) -> None:
        if self.running:
            self.bottom.stage.setText("Cancelling…")
            self.engine.request_cancel()

    def _on_stage(self, text: str) -> None:
        self.bottom.stage.setText(text)
        self.bottom.append_log("INFO", f"▸ {text}")

    def _on_finished(self, report: dict) -> None:
        self.running = False
        self.bottom.set_running(False)
        if getattr(self, "_quick", None) is not None:  # Quick test: výsledek jen v náhledu
            f, self._quick = self._quick, None
            self.bottom.stage.setText("Quick test done ✔ – check the matte in the viewer")
            self.bottom.append_log("OK", "Quick test (Turbo, ~2 s around the current frame) finished – showing "
                                         "Before / After. Press Start processing for the real job.")
            self.preview.refresh_ready()
            self.preview.set_mode_index(4)
            self.preview.seek(f, force=True)
            return
        self.bottom.stage.setText("Done ✔")
        checks = report.get("checks", {})
        bad = [k for k, v in checks.items() if not v.get("ok")]
        lines = [f"{k}: {v}" for k, v in report.get("outputs", {}).items()]
        self.bottom.append_log("OK" if not bad else "ERROR", "Outputs:\n  " + "\n  ".join(lines))
        self.preview.refresh_ready()
        self.preview.refresh()
        msg = "Export complete.\n\n" + "\n".join(lines)
        if "prores4444" in checks:
            c = checks["prores4444"]
            msg += (f"\n\nProRes 4444: {c.get('pix_fmt')}, {c.get('frames')} frames, alpha verified by decoding "
                    f"(max. error {c.get('max_alpha_error')}) – {'OK' if c.get('ok') else 'ERROR'}")
        if bad:
            msg += "\n\n⚠ Some checks failed: " + ", ".join(bad)
        QMessageBox.information(self, APP_NAME, msg)

    def _on_failed(self, message: str, kind: str, suggestions: list) -> None:
        self._quick = None
        self.running = False
        self.bottom.set_running(False)
        self.bottom.stage.setText("Cancelled" if kind == "cancelled" else "Error")
        self.bottom.append_log("WARNING" if kind == "cancelled" else "ERROR", message)
        self.preview.refresh_ready()
        if kind == "cancelled":
            return
        if kind == "oom":
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Out of VRAM")
            box.setText("The GPU ran out of memory (CUDA out of memory).\n\n" + "\n".join("• " + s for s in suggestions))
            b_res = box.addButton("Lower resolution", QMessageBox.AcceptRole)
            b_seg = box.addButton("Shorten segment", QMessageBox.AcceptRole)
            box.addButton("Close", QMessageBox.RejectRole)
            box.exec()
            sp = self.settings_panel
            if sp.mode == "auto":
                sp.set_mode("expert")  # ruční úprava = režim Expert (s vysvětlivkami)
            if box.clickedButton() is b_res and sp.resolution.currentIndex() < sp.resolution.count() - 1:
                sp.resolution.setCurrentIndex(sp.resolution.currentIndex() + 1)
            elif box.clickedButton() is b_seg:
                sp.seg_len.setValue(max(17, sp.seg_len.value() - 16))
            return
        QMessageBox.warning(self, "Processing error", message + ("\n\n" + "\n".join("• " + s for s in suggestions)
                                                                 if suggestions else ""))
        if kind == "missing_model":
            self.open_models()

    # ------------------------------------------------------------------ dávková fronta
    def _queue_running(self) -> bool:
        return bool(self.queue_runner and self.queue_runner.running())

    def _queue_item_settings(self, full_clip: bool) -> tuple[dict, str | None]:
        js = self.job_settings()
        if full_clip:
            js.in_frame, js.out_frame = 0, None
            js.picks = []  # kliknutí platí jen pro právě otevřený klip
            js.sam_prompt = js.sam_prompt or "person"
        sp = self.settings_panel
        profile = sp.profile if sp.mode == "auto" else None
        return js.to_dict(), profile

    def _queue_add_current(self) -> None:
        if not self.info or not self.input_path:
            QMessageBox.information(self, APP_NAME, "Load a clip first, or use “+ Files…”.")
            return
        settings, profile = self._queue_item_settings(full_clip=False)
        self.queue.add(QueueItem(self.input_path, settings, profile))
        self._queue_changed()
        self.bottom.tabs.setCurrentIndex(self.bottom.queue_tab)

    def _queue_add_files(self) -> None:
        exts = "*.mp4 *.mov *.m4v *.mkv *.mxf *.avi *.webm *.mts *.m2ts"
        paths, _ = QFileDialog.getOpenFileNames(self, "Add videos to the queue", self.settings.last_input_dir or "",
                                                f"Video ({exts});;All files (*.*)")
        if not paths:
            return
        settings, profile = self._queue_item_settings(full_clip=True)
        for p in paths:
            self.queue.add(QueueItem(p, dict(settings), profile))
        self.settings.last_input_dir = str(Path(paths[0]).parent)
        self._queue_changed()
        self.bottom.tabs.setCurrentIndex(self.bottom.queue_tab)

    def _queue_start(self) -> None:
        if self.running:
            QMessageBox.information(self, APP_NAME, "A single job is running – wait for it or cancel it first.")
            return
        if not self.queue.next_waiting():
            QMessageBox.information(self, APP_NAME, "No waiting jobs in the queue.")
            return
        if any(self.models.missing((i.settings or {}).get("engine", "alphagen"))
               for i in self.queue.items if i.status == "waiting"):
            QMessageBox.warning(self, APP_NAME, "Model files are missing – open the Model Manager first.")
            return
        self.preview.stop()
        self._save_ui()
        self.queue_runner = QueueRunner(self.engine, self.queue, self.listener,
                                        on_change=self.sig_queue_changed.emit, on_finished=self.sig_queue_done.emit)
        self.bottom.set_running(True)
        self.bottom.start_btn.setEnabled(False)
        self.bottom.export_btn.setEnabled(False)
        self.bottom.cancel_btn.setEnabled(False)  # frontu zastavuje „Stop queue“
        self.queue_panel.set_running(True)
        self.queue_runner.start()

    def _queue_stop(self) -> None:
        if self._queue_running():
            self.bottom.stage.setText("Stopping the queue…")
            self.queue_runner.stop()

    def _queue_changed(self) -> None:
        self.queue_panel.refresh()
        n = self.queue.counts()
        pending = n["waiting"] + n["running"]
        self.bottom.set_queue_title(f"Queue ({pending})" if pending else "Queue")

    def _queue_done(self, counts: dict) -> None:
        self.queue_panel.set_running(False)
        self.bottom.set_running(False)
        self._queue_changed()
        stopped = self.queue_runner.stop_requested.is_set() if self.queue_runner else False
        self.bottom.stage.setText("Queue stopped" if stopped else "Queue finished ✔")
        self.bottom.append_log("OK", f"Queue: {counts.get('done', 0)} done, {counts.get('failed', 0)} failed, "
                                     f"{counts.get('waiting', 0)} waiting.")
        if not stopped and self.queue_panel.shutdown.isChecked():
            self.bottom.append_log("WARNING", "Shutting down the PC in 2 minutes (cancel: shutdown /a).")
            QueuePanel.schedule_shutdown()

    def _stop_worker(self) -> None:
        if self.running:
            return
        if self.engine.client:
            self.engine.client.stop()
            self.engine.client = None
            self.bottom.append_log("INFO", "Inference worker stopped, VRAM freed.")

    def _about(self) -> None:
        QMessageBox.about(self, APP_NAME, f"<b>{APP_NAME} {__version__}</b><br>"
                          "AI video keying with the official Lightricks LTX-2.5 AlphaGen model (IC-LoRA).<br>"
                          "Inference: ltx_pipelines.ic_lora, distilled, stage 1 (--skip-stage-2).<br>"
                          "AlphaGen picks the main subject itself; with SAM 3.1 and VideoMaMa you name it or click it.<br><br>"
                          "© 2026 Petr Závorka – application code under the MIT License.<br>"
                          "Models © Lightricks – <b>LTX-2.x Community License</b> (not covered by MIT). "
                          "Organizations with annual revenues of USD 10M+ need a paid commercial license from "
                          "Lightricks (licensing@ltx.io) for production use.<br>"
                          "Third-party components: see THIRD_PARTY_NOTICES.md. "
                          "Not affiliated with or endorsed by Lightricks.")

    # ------------------------------------------------------------------
    def _restore_ui(self) -> None:
        ui = self.settings.extra.get("ui", {})
        self.settings_panel.restore(ui.get("settings", {}))
        self._prefer_ready_engine()
        geo = ui.get("geometry")
        if geo:
            self.restoreGeometry(QByteArray.fromHex(geo.encode()))

    def _save_ui(self) -> None:
        self.settings.extra["ui"] = {"settings": self.settings_panel.state(),
                                     "geometry": bytes(self.saveGeometry().toHex()).decode()}
        self.settings.save()

    def closeEvent(self, e) -> None:  # noqa: N802
        if self._queue_running():
            r = QMessageBox.question(self, APP_NAME, "The queue is running. Quit anyway? The current job will resume "
                                                     "from finished segments next time.")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.queue_runner.stop()
        if self.running:
            r = QMessageBox.question(self, APP_NAME, "Processing is running. Quit anyway? Finished segments are kept "
                                                     "and processing can resume.")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.engine.request_cancel()
        self._save_ui()
        self.preview.shutdown()
        self.engine.shutdown()
        super().closeEvent(e)
