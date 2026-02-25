from __future__ import annotations

import sys
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from dbscanner.splash import SpectraSplashScreen
from dbscanner.ui import MainWindow


def _load_exo2_font(app: QApplication) -> str | None:
    font_dir = Path(__file__).resolve().parent / "assets" / "fonts"
    if not font_dir.exists():
        return None

    loaded_families: list[str] = []
    for pattern in ("Exo2_wght.ttf", "Exo2-Italic_wght.ttf"):
        font_path = font_dir / pattern
        if not font_path.exists():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id < 0:
            continue
        loaded_families.extend(QFontDatabase.applicationFontFamilies(font_id))

    family = next((f for f in loaded_families if "Exo 2" in f), None)
    if family:
        app.setFont(QFont(family, 10))
    return family


def main() -> int:
    pg.setConfigOptions(antialias=True)
    app = QApplication(sys.argv)
    app.setApplicationName("Spectra")
    _load_exo2_font(app)

    splash = SpectraSplashScreen()
    splash.set_status("Starting core modules...")
    splash.set_progress(0.14)
    splash.show()
    app.processEvents()

    splash.set_status("Preparing interface...")
    splash.set_progress(0.42)
    window = MainWindow()
    splash.set_progress(0.72)
    splash.set_status("Building workspace...")
    window.show()
    app.processEvents()

    splash.set_progress(0.9)
    if len(sys.argv) > 1:
        splash.set_status("Opening selected kit...")
        window.load_kit_folder(sys.argv[1])
    else:
        sample_kit = Path(__file__).resolve().parent / "Kit 2 - Rear of Building B"
        if sample_kit.exists():
            splash.set_status("Opening sample kit...")
            window.load_kit_folder(sample_kit)
        else:
            splash.set_status("Ready")
    splash.set_progress(1.0)
    QTimer.singleShot(520, splash.finish)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
