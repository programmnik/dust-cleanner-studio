import os
import urllib.request
import urllib.error
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel, QGroupBox, QLineEdit, QComboBox, QPushButton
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

        ai_group = QGroupBox("Нейросеть для маски устройства (мышь / провод)")
        ai_form = QFormLayout(ai_group)

        self.combo_seg_mode = QComboBox()
        self.combo_seg_mode.addItems([
            "Авто (Облако HuggingFace BiRefNet -> если нет сети, локально)",
            "Только облако API (HuggingFace BiRefNet / RMBG-2.0)",
            "Только локально (isnet-general-use, экономия ОЗУ)"
        ])
        ai_form.addRow("Режим сегментации:", self.combo_seg_mode)

        token_row = QHBoxLayout()
        self.hf_token_edit = QLineEdit()
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token_edit.setPlaceholderText("Вставьте бесплатный токен hf_... (huggingface.co/settings/tokens)")
        btn_test_api = QPushButton("Проверить API")
        btn_test_api.clicked.connect(self._test_hf_api)
        token_row.addWidget(self.hf_token_edit)
        token_row.addWidget(btn_test_api)
        ai_form.addRow("HuggingFace API Token:", token_row)

        self.hf_model_edit = QLineEdit()
        self.hf_model_edit.setPlaceholderText("ZhengPeng7/BiRefNet")
        ai_form.addRow("Модель в облаке:", self.hf_model_edit)

        self.lbl_api_status = QLabel("Статус API: не проверено")
        self.lbl_api_status.setStyleSheet("color: gray; font-size: 11px;")
        ai_form.addRow("", self.lbl_api_status)

        layout.addWidget(ai_group)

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

    def _test_hf_api(self):
        self.save_settings()
        token = self.hf_token_edit.text().strip()
        if not token:
            self.lbl_api_status.setText("✖ Введите токен hf_... перед проверкой")
            self.lbl_api_status.setStyleSheet("color: #c62828; font-size: 11px;")
            return
        try:
            req = urllib.request.Request(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {token}"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    self.lbl_api_status.setText("✔ Токен действителен! Облачный API готов к работе.")
                    self.lbl_api_status.setStyleSheet("color: #2e7d32; font-weight: bold; font-size: 11px;")
        except Exception as e:
            self.lbl_api_status.setText(f"✖ Ошибка проверки токена: {e}")
            self.lbl_api_status.setStyleSheet("color: #c62828; font-size: 11px;")

    def _on_adaptive_toggled(self, checked: bool):
        self.spin_workers.setEnabled(not checked)

    def load_settings(self):
        self.combo_seg_mode.setCurrentIndex(int(self.settings.value("seg_mode", 0)))
        self.hf_token_edit.setText(str(self.settings.value("hf_token", "")))
        self.hf_model_edit.setText(str(self.settings.value("hf_model", "ZhengPeng7/BiRefNet")))

        adaptive = self.settings.value("adaptive", True, type=bool)
        self.chk_adaptive.setChecked(adaptive)
        self.spin_workers.setValue(int(self.settings.value("workers", 1)))
        self.spin_workers.setEnabled(not adaptive)
        self.spin_gamma.setValue(float(self.settings.value("gamma", 0.40)))
        self.spin_padding.setValue(int(self.settings.value("padding", 3)))

    def save_settings(self):
        self.settings.setValue("seg_mode", self.combo_seg_mode.currentIndex())
        self.settings.setValue("hf_token", self.hf_token_edit.text().strip())
        self.settings.setValue("hf_model", self.hf_model_edit.text().strip() or "ZhengPeng7/BiRefNet")
        self.settings.setValue("adaptive", self.chk_adaptive.isChecked())
        self.settings.setValue("workers", self.spin_workers.value())
        self.settings.setValue("gamma", self.spin_gamma.value())
        self.settings.setValue("padding", self.spin_padding.value())

    def get_config(self) -> dict:
        return {
            "seg_mode": self.combo_seg_mode.currentIndex(),
            "hf_token": self.hf_token_edit.text().strip(),
            "hf_model": self.hf_model_edit.text().strip() or "ZhengPeng7/BiRefNet",
            "adaptive": self.chk_adaptive.isChecked(),
            "workers": self.spin_workers.value(),
            "gamma": self.spin_gamma.value(),
            "padding": self.spin_padding.value(),
        }
