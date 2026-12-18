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
        self.combo_seg_mode.addItems([
            "Только LAN AI-сервер на ПК (для ноутбука)",
            "Авто (LAN AI-сервер -> если недоступен, локально)",
            "Локально на этом устройстве (u2netp)"
        ])
        ai_form.addRow("Режим работы:", self.combo_seg_mode)

        lan_row = QHBoxLayout()
        self.lan_url_edit = QLineEdit()
        self.lan_url_edit.setPlaceholderText("http://192.168.1.100:8199")
        btn_ping = QPushButton("Проверить")
        btn_ping.clicked.connect(self._on_ping)
        btn_off = QPushButton("🔌 Выключить сервер ПК")
        btn_off.setStyleSheet("color: #c62828; font-weight: bold;")
        btn_off.clicked.connect(self.remote_shutdown)
        lan_row.addWidget(self.lan_url_edit)
        lan_row.addWidget(btn_ping)
        lan_row.addWidget(btn_off)
        ai_form.addRow("Адрес сервера (env/.env):", lan_row)

        self.lbl_status = QLabel("Статус: не проверено")
        self.lbl_status.setStyleSheet("color: gray; font-size: 11px;")
        ai_form.addRow("", self.lbl_status)
        layout.addWidget(ai_group)

        algo_group = QGroupBox("Параметры защиты устройства и ретуши")
        algo_form = QFormLayout(algo_group)

        self.chk_adaptive = QCheckBox("Адаптивный контроль ОЗУ (половина свободной памяти)")
        self.chk_adaptive.toggled.connect(lambda c: self.spin_workers.setEnabled(not c))
        algo_form.addRow(self.chk_adaptive)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, max(1, (os.cpu_count() or 4) - 1))
        algo_form.addRow("Потоков обработки на клиенте:", self.spin_workers)

        self.spin_confidence = QSpinBox()
        self.spin_confidence.setRange(50, 99)
        self.spin_confidence.setSuffix(" %")
        algo_form.addRow("Уверенность, что это НЕ мышь:", self.spin_confidence)

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.15, 0.95)
        self.spin_gamma.setSingleStep(0.05)
        algo_form.addRow("Гамма проявки (0.40 = стандарт):", self.spin_gamma)

        self.spin_padding = QSpinBox()
        self.spin_padding.setRange(1, 50)
        self.spin_padding.setSuffix(" px")
        algo_form.addRow("Защитный отступ от мыши:", self.spin_padding)

        layout.addWidget(algo_group)
        layout.addStretch()

        for w in (self.combo_seg_mode, self.spin_workers, self.spin_confidence, self.spin_gamma, self.spin_padding):
            if hasattr(w, "currentIndexChanged"):
                w.currentIndexChanged.connect(self.save_settings)
            else:
                w.valueChanged.connect(self.save_settings)
        self.lan_url_edit.textChanged.connect(self.save_settings)
        self.chk_adaptive.toggled.connect(self.save_settings)

    def _on_ping(self):
        self.save_settings()
        ok, msg = ping_server(self.lan_url_edit.text())
        self.lbl_status.setText(msg)
        self.lbl_status.setStyleSheet(f"color: {'#2e7d32' if ok else '#c62828'}; font-size: 11px; font-weight: bold;")

    def remote_shutdown(self):
        url = normalize_url(self.lan_url_edit.text())
        if not url:
            return
        ans = QMessageBox.question(self, "Выключение сервера ПК", f"Остановить AI-сервер {url} и освободить память ПК?")
        if ans == QMessageBox.StandardButton.Yes:
            ok, msg = shutdown_server(url)
            self.lbl_status.setText(msg)
            self.lbl_status.setStyleSheet("color: #ef6c00; font-size: 11px; font-weight: bold;")

    def load_settings(self):
        saved_u = str(self.settings.value("lan_server_url", "")).strip()
        url = read_lan_url() or (saved_u if saved_u and "127.0.0.1" not in saved_u else "http://192.168.100.58:8199")
        self.combo_seg_mode.setCurrentIndex(min(2, int(self.settings.value("seg_mode", 0))))
        self.lan_url_edit.setText(url)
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
        self.settings.setValue("seg_mode", self.combo_seg_mode.currentIndex())
        self.settings.setValue("lan_server_url", url)
        self.settings.setValue("adaptive", self.chk_adaptive.isChecked())
        self.settings.setValue("workers", self.spin_workers.value())
        self.settings.setValue("bg_confidence", self.spin_confidence.value())
        self.settings.setValue("gamma", self.spin_gamma.value())
        self.settings.setValue("padding", self.spin_padding.value())
        if url:
            write_lan_url(url)

    def get_config(self) -> dict:
        url = normalize_url(self.lan_url_edit.text()) or read_lan_url()
        return {
            "seg_mode": self.combo_seg_mode.currentIndex(),
            "lan_server_url": url,
            "adaptive": self.chk_adaptive.isChecked(),
            "workers": self.spin_workers.value(),
            "bg_confidence": self.spin_confidence.value(),
            "gamma": self.spin_gamma.value(),
            "padding": self.spin_padding.value(),
        }
