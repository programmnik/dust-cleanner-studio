from PySide6.QtWidgets import (
    QWidget, QFormLayout, QCheckBox, QSpinBox,
    QDoubleSpinBox, QPushButton, QMessageBox
)
from PySide6.QtCore import QSettings


class SettingsTab(QWidget):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._init_ui()
        self.load_settings()

    def _init_ui(self):
        layout = QFormLayout(self)

        self.chk_adaptive = QCheckBox(
            "Адаптивно (использовать максимум доступных ресурсов, оставляя резерв ОЗУ/CPU)"
        )
        self.chk_adaptive.setChecked(True)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 8)
        self.spin_workers.setValue(4)
        self.spin_workers.setEnabled(False)
        self.chk_adaptive.toggled.connect(lambda c: self.spin_workers.setEnabled(not c))

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.05, 3.0)
        self.spin_gamma.setSingleStep(0.05)
        self.spin_gamma.setValue(0.40)

        self.spin_padding = QSpinBox()
        self.spin_padding.setRange(10, 150)
        self.spin_padding.setValue(12)
        self.spin_padding.setSuffix(" px")

        btn_save = QPushButton("Сохранить настройки")
        btn_save.clicked.connect(self.save_settings)

        layout.addRow("Режим потоков:", self.chk_adaptive)
        layout.addRow("Ручной лимит процессов (1–8):", self.spin_workers)
        layout.addRow("Гамма поиска соринок:", self.spin_gamma)
        layout.addRow("Защитный отступ вокруг мыши:", self.spin_padding)
        layout.addRow("", btn_save)

    def load_settings(self):
        adaptive = self.settings.value("adaptive_workers", "true") == "true"
        self.chk_adaptive.setChecked(adaptive)
        self.spin_workers.setEnabled(not adaptive)
        self.spin_workers.setValue(int(self.settings.value("workers", 4)))
        self.spin_gamma.setValue(float(self.settings.value("gamma", 0.40)))
        self.spin_padding.setValue(int(self.settings.value("padding", 12)))

    def save_settings(self):
        self.settings.setValue("adaptive_workers", "true" if self.chk_adaptive.isChecked() else "false")
        self.settings.setValue("workers", self.spin_workers.value())
        self.settings.setValue("gamma", self.spin_gamma.value())
        self.settings.setValue("padding", self.spin_padding.value())
        QMessageBox.information(self, "Настройки", "Параметры успешно сохранены.")

    def get_config(self) -> dict:
        return {
            "adaptive": self.chk_adaptive.isChecked(),
            "workers": self.spin_workers.value(),
            "gamma": self.spin_gamma.value(),
            "padding": self.spin_padding.value(),
        }
