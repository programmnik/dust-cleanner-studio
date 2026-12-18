import sys
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow
from ui.theme import DARK_MODERN_QSS

def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_MODERN_QSS)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
