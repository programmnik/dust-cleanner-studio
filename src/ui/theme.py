DARK_MODERN_QSS = """
QMainWindow, QWidget {
    background-color: #14171c;
    color: #e4e8f0;
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #262b35;
    border-radius: 8px;
    background-color: #181c23;
    top: -1px;
}
QTabBar::tab {
    background-color: #1c2129;
    color: #8f9bb3;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #2563eb;
    color: #ffffff;
}
QTabBar::tab:hover:!selected {
    background-color: #252b36;
    color: #e4e8f0;
}
QGroupBox {
    border: 1px solid #282e3a;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    background-color: #1b2028;
    font-weight: 600;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #252b36;
    border: 1px solid #333b4a;
    border-radius: 6px;
    padding: 7px 14px;
    color: #e4e8f0;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2f3746;
    border-color: #3b82f6;
}
QPushButton:disabled {
    background-color: #191d24;
    color: #555e70;
    border-color: #222731;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QListWidget, QTreeWidget {
    background-color: #12151a;
    border: 1px solid #2b3240;
    border-radius: 6px;
    padding: 5px 8px;
    color: #f1f5f9;
    selection-background-color: #2563eb;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QTreeWidget:focus {
    border-color: #3b82f6;
}
QTreeWidget::item {
    padding: 6px 4px;
    border-radius: 4px;
}
QTreeWidget::item:selected {
    background-color: #1e3a8a;
    color: #ffffff;
}
QProgressBar {
    border: 1px solid #2b3240;
    border-radius: 6px;
    background-color: #12151a;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 5px;
}
"""
