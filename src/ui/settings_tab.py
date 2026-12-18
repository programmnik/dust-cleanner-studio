import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel, QGroupBox, QLineEdit, QComboBox, QPushButton, QMessageBox
)
from PySide6.QtCore import QSettings
from .lan_client import read_lan_url, write_lan_url, normalize_url, ping_server, shutdown_server

class SettingsTab(QWidget):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._init_ui()
        self.load_settings()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        ai_group = QGroupBox("Подключение к AI-серверу на ПК (LAN)")
        ai_form = QFormLayout(ai_group)

        self.combo_seg_mode = QComboBox()
        self.combo_seg_mode.addItems(["Только LAN AI-сервер на ПК", "Авто (LAN -> Локально)", "Локально (u2netp)"])
        ai_form.addRow("Режим маски:", self.combo_seg_mode)

        lan_row = QHBoxLayout()
        self.lan_url_edit = QLineEdit()
        btn_ping = QPushButton("Проверить")
        btn_ping.clicked.connect(self._on_ping)
        btn_off = QPushButton("🔌 Выключить ПК-сервер")
        btn_off.setStyleSheet("color: #c62828; font-weight: bold;")
        btn_off.clicked.connect(self.remote_shutdown)
        for w in (self.lan_url_edit, btn_ping, btn_off):
            lan_row.addWidget(w)
        ai_form.addRow("Адрес сервера (env/.env):", lan_row)

        self.lbl_status = QLabel("Статус: не проверено")
        self.lbl_status.setStyleSheet("color: gray; font-size: 11px;")
        ai_form.addRow("", self.lbl_status)
        layout.addWidget(ai_group)

        det_group = QGroupBox("Настройки чувствительности детектора")
        det_form = QFormLayout(det_group)
        self.spin_dust_sens = QSpinBox()
        self.spin_dust_sens.setRange(10, 100)
        self.spin_dust_sens.setSuffix(" %")
        det_form.addRow("Чувствительность к пыли и точкам:", self.spin_dust_sens)

        self.spin_color_sens = QSpinBox()
        self.spin_color_sens.setRange(10, 100)
        self.spin_color_sens.setSuffix(" %")
        det_form.addRow("Чувствительность к жёлтым/цветным пятнам:", self.spin_color_sens)

        self.spin_shadow_max = QSpinBox()
        self.spin_shadow_max.setRange(200, 15000)
        self.spin_shadow_max.setSingleStep(250)
        self.spin_shadow_max.setSuffix(" px")
        det_form.addRow("Макс. площадь серого пятна в тени:", self.spin_shadow_max)
        layout.addWidget(det_group)

        algo_group = QGroupBox("Маска устройства и ретушь")
        algo_form = QFormLayout(algo_group)
        self.chk_adaptive = QCheckBox("Адаптивный контроль ОЗУ (50% свободной памяти)")
        self.chk_adaptive.toggled.connect(lambda c: self.spin_workers.setEnabled(not c))
        algo_form.addRow(self.chk_adaptive)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, (os.cpu_count() or 4) - 1))
        algo_form.addRow("Потоков на клиенте:", self.spin_workers)

        self.spin_confidence = QSpinBox()
        self.spin_confidence.setRange(50, 99)
        self.spin_confidence.setSuffix(" %")
        algo_form.addRow("Уверенность защиты мыши:", self.spin_confidence)

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.15, 0.95)
        self.spin_gamma.setSingleStep(0.05)
        algo_form.addRow("Гамма проявки:", self.spin_gamma)

        self.spin_padding = QSpinBox()
        self.spin_padding.setRange(1, 50)
        self.spin_padding.setSuffix(" px")
        algo_form.addRow("Отступ от контура мыши:", self.spin_padding)
        layout.addWidget(algo_group)
        layout.addStretch()

        for w in (self.combo_seg_mode, self.spin_dust_sens, self.spin_color_sens, self.spin_shadow_max, self.spin_workers, self.spin_confidence, self.spin_gamma, self.spin_padding):
            (w.currentIndexChanged if hasattr(w, "currentIndexChanged") else w.valueChanged).connect(self.save_settings)
        self.lan_url_edit.textChanged.connect(self.save_settings)
        self.chk_adaptive.toggled.connect(self.save_settings)

    def _on_ping(self):
        self.save_settings()
        ok, msg = ping_server(self.lan_url_edit.text())
        self.lbl_status.setText(msg)
        self.lbl_status.setStyleSheet(f"color: {'#2e7d32' if ok else '#c62828'}; font-size: 11px; font-weight: bold;")

    def remote_shutdown(self):
        url = normalize_url(self.lan_url_edit.text())
        if url and QMessageBox.question(self, "Выключение сервера ПК", f"Остановить сервер {url}?") == QMessageBox.StandardButton.Yes:
            _, msg = shutdown_server(url)
            self.lbl_status.setText(msg)

    def load_settings(self):
        saved_u = str(self.settings.value("lan_server_url", "")).strip()
        self.lan_url_edit.setText(read_lan_url() or saved_u or "http://192.168.100.58:8199")
        self.combo_seg_mode.setCurrentIndex(min(2, int(self.settings.value("seg_mode", 0))))
        self.spin_dust_sens.setValue(int(self.settings.value("dust_sens", 65) or 65))
        self.spin_color_sens.setValue(int(self.settings.value("color_sens", 75) or 75))
        self.spin_shadow_max.setValue(int(self.settings.value("max_shadow_spot", 2500) or 2500))
        adaptive = self.settings.value("adaptive", True, type=bool)
        self.chk_adaptive.setChecked(adaptive)
        self.spin_workers.setValue(int(self.settings.value("workers", 2)))
        self.spin_workers.setEnabled(not adaptive)
        conf = int(self.settings.value("bg_confidence", 96) or 96)
        self.spin_confidence.setValue(96 if conf <= 55 else conf)
        self.spin_gamma.setValue(float(self.settings.value("gamma", 0.40)))
        pad = int(self.settings.value("padding", 6) or 6)
        self.spin_padding.setValue(6 if pad <= 2 else pad)

    def save_settings(self):
        url = normalize_url(self.lan_url_edit.text())
        for k, v in [("seg_mode", self.combo_seg_mode.currentIndex()), ("lan_server_url", url), ("dust_sens", self.spin_dust_sens.value()), ("color_sens", self.spin_color_sens.value()), ("max_shadow_spot", self.spin_shadow_max.value()), ("adaptive", self.chk_adaptive.isChecked()), ("workers", self.spin_workers.value()), ("bg_confidence", self.spin_confidence.value()), ("gamma", self.spin_gamma.value()), ("padding", self.spin_padding.value())]:
            self.settings.setValue(k, v)
        if url:
            write_lan_url(url)

    def get_config(self) -> dict:
        return {"seg_mode": self.combo_seg_mode.currentIndex(), "lan_server_url": normalize_url(self.lan_url_edit.text()) or read_lan_url(), "dust_sens": self.spin_dust_sens.value(), "color_sens": self.spin_color_sens.value(), "max_shadow_spot": self.spin_shadow_max.value(), "adaptive": self.chk_adaptive.isChecked(), "workers": self.spin_workers.value(), "bg_confidence": self.spin_confidence.value(), "gamma": self.spin_gamma.value(), "padding": self.spin_padding.value()}
