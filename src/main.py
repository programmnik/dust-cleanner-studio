import os
import sys
from pathlib import Path
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from ui.qml_bridge import AppBridge

os.environ["QT_QUICK_CONTROLS_STYLE"] = "Material"

def main():
    app = QGuiApplication(sys.argv)
    engine = QQmlApplicationEngine()
    bridge = AppBridge()
    engine.rootContext().setContextProperty("backend", bridge)

    qml_main = Path(__file__).resolve().parent / "qml" / "Main.qml"
    engine.load(qml_main.as_uri())
    if not engine.rootObjects():
        sys.exit(1)
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
