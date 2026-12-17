import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel, QGroupBox, QLineEdit, QComboBox
)
from PySide6.QtCore import QSettings

class SettingsTab(QWidget):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._init_ui()
        self.load_settings()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Блок 1: Нейросетевая сегментация (Облако API / Локально)
        ai_group = QGroupBox("Нейросеть для маски устройства (мышь / провод)")
        ai_form = QFormLayout(ai_group)

        self.combo_seg_mode = QComboBox()
        self.combo_seg_mode.addItems([
            "Авто (Облако HuggingFace RMBG-2.0 -> если нет сети, локально)",
            "Только облако API (HuggingFace RMBG-2.0 / BiRefNet)",
            "Только локально (isnet-general-use, экономия ОЗУ)"
        ])
        ai_form.addRow("Режим сегментации:", self.combo_seg_mode)

        self.hf_token_edit = QLineEdit()
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token_edit.setPlaceholderText("Вставьте бесплатный токен hf_... (huggingface.co/settings/tokens)")
        ai_form.addRow("HuggingFace API Token:", self.hf_token_edit)

        self.hf_model_edit = QLineEdit()
        self.hf_model_edit.setPlaceholderText("briaai/RMBG-2.0")
        ai_form.addRow("Модель в облаке:", self.hf_model_edit)

        layout.addWidget(ai_group)

        # Блок 2: Производительность и ОЗУ
        perf_group = QGroupBox("Производительность и память (ОЗУ)")
        perf_form = QFormLayout(perf_group)

        self.chk_adaptive = QCheckBox("Адаптивный контроль (авто-подбор от половины свободной ОЗУ)")
        self.chk_adaptive.toggled.connect(self._on_adaptive_toggled)
        perf_form.addRow(self.chk_adaptive)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, (os.cpu_count() or 4) - 1))
        perf_form.addRow("Максимум параллельных процессов:", self.spin_workers)

        self.lbl_cpu_info = QLabel(f"Доступно логических ядер: {os.cpu_count()}")
        self.lbl_cpu_info.setStyleSheet("color: gray; font-size: 11px;")
        perf_form.addRow("", self.lbl_cpu_info)
        layout.addWidget(perf_group)

        # Блок 3: Параметры ретуши и детекции
        algo_group = QGroupBox("Параметры поиска и ретуши")
        algo_form = QFormLayout(algo_group)

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.15, 0.95)
        self.spin_gamma.setSingleStep(0.05)
        algo_form.addRow("Гамма проявки (0.40 = стандарт):", self.spin_gamma)

        self.spin_padding = QSpinBox()
        self.spin_padding.setRange(1, 50)
        self.spin_padding.setSuffix(" px")
        algo_form.addRow("Защитный отступ от контура мыши:", self.spin_padding)

        layout.addWidget(algo_group)
        layout.addStretch()

        self.combo_seg_mode.currentIndexChanged.connect(self.save_settings)
        self.hf_token_edit.textChanged.connect(self.save_settings)
        self.hf_model_edit.textChanged.connect(self.save_settings)
        self.chk_adaptive.toggled.connect(self.save_settings)
        self.spin_workers.valueChanged.connect(self.save_settings)
        self.spin_gamma.valueChanged.connect(self.save_settings)
        self.spin_padding.valueChanged.connect(self.save_settings)

    def _on_adaptive_toggled(self, checked: bool):
        self.spin_workers.setEnabled(not checked)

    def load_settings(self):
        self.combo_seg_mode.setCurrentIndex(int(self.settings.value("seg_mode", 0)))
        self.hf_token_edit.setText(str(self.settings.value("hf_token", "")))
        self.hf_model_edit.setText(str(self.settings.value("hf_model", "briaai/RMBG-2.0")))

        adaptive = self.settings.value("adaptive", True, type=bool)
        self.chk_adaptive.setChecked(adaptive)
        self.spin_workers.setValue(int(self.settings.value("workers", 2)))
        self.spin_workers.setEnabled(not adaptive)
        self.spin_gamma.setValue(float(self.settings.value("gamma", 0.40)))
        self.spin_padding.setValue(int(self.settings.value("padding", 3)))

    def save_settings(self):
        self.settings.setValue("seg_mode", self.combo_seg_mode.currentIndex())
        self.settings.setValue("hf_token", self.hf_token_edit.text().strip())
        self.settings.setValue("hf_model", self.hf_model_edit.text().strip() or "briaai/RMBG-2.0")
        self.settings.setValue("adaptive", self.chk_adaptive.isChecked())
        self.settings.setValue("workers", self.spin_workers.value())
        self.settings.setValue("gamma", self.spin_gamma.value())
        self.settings.setValue("padding", self.spin_padding.value())

    def get_config(self) -> dict:
        return {
            "seg_mode": self.combo_seg_mode.currentIndex(),
            "hf_token": self.hf_token_edit.text().strip(),
            "hf_model": self.hf_model_edit.text().strip() or "briaai/RMBG-2.0",
            "adaptive": self.chk_adaptive.isChecked(),
            "workers": self.spin_workers.value(),
            "gamma": self.spin_gamma.value(),
            "padding": self.spin_padding.value(),
        }
