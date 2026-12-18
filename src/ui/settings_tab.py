from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QLabel, QGroupBox, QLineEdit, QComboBox, QPushButton, QMessageBox, QScrollArea
)
from config_store import load_app_config, save_app_config
from .lan_client import normalize_url, ping_server, shutdown_server

class SettingsTab(QWidget):
    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self._init_ui()
        self.load_settings()

    def _init_ui(self):
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        box = QWidget()
        layout = QVBoxLayout(box)

        g_srv = QGroupBox("1. Сервер сегментации (ПК)")
        f_srv = QFormLayout(g_srv)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Только LAN AI-сервер на ПК", "Авто (LAN -> Локально)", "Локально (u2netp)"])
        f_srv.addRow("Режим:", self.combo_mode)
        r_lan = QHBoxLayout()
        self.ed_url = QLineEdit()
        b_ping = QPushButton("Проверить")
        b_ping.clicked.connect(self._on_ping)
        b_off = QPushButton("🔌 Выключить ПК-сервер")
        b_off.setStyleSheet("color: #c62828; font-weight: bold;")
        b_off.clicked.connect(self.remote_shutdown)
        for w in (self.ed_url, b_ping, b_off):
            r_lan.addWidget(w)
        f_srv.addRow("Адрес сервера:", r_lan)
        self.lbl_st = QLabel("Статус: не проверено")
        f_srv.addRow("", self.lbl_st)
        layout.addWidget(g_srv)

        g_det = QGroupBox("2. Детектор и модель тени возле мыши")
        f_det = QFormLayout(g_det)
        self.sp_dust, self.sp_color = self._spin(10, 100, " %"), self._spin(10, 100, " %")
        self.sp_sh_w, self.sp_sh_max = self._spin(40, 400, " px", 10), self._spin(200, 15000, " px", 250)
        self.sp_conf, self.sp_pad = self._spin(50, 99, " %"), self._spin(1, 50, " px")
        for lbl, w in [("Чувствительность к пыли:", self.sp_dust), ("Чувствительность к цвету (жёлтые пятна):", self.sp_color), ("Ширина зоны тени от мыши:", self.sp_sh_w), ("Макс. серое пятно в тени:", self.sp_sh_max), ("Уверенность защиты мыши:", self.sp_conf), ("Отступ от контура мыши:", self.sp_pad)]:
            f_det.addRow(lbl, w)
        layout.addWidget(g_det)

        g_w = QGroupBox("3. Инструменты воркера (раздельно для тени и фона)")
        f_w = QFormLayout(g_w)
        self.cb_near = QComboBox()
        self.cb_near.addItems(["Navier-Stokes (плавный градиент тени)", "Telea (быстрая заплатка)", "Плоскость фона"])
        self.sp_n_don, self.sp_n_hal = self._spin(3, 30, " px"), self._spin(0, 15, " px")
        self.sp_n_fea, self.sp_n_bld = self._spin(3, 25, " px", 2), self._spin(20, 100, " %")

        self.cb_far = QComboBox()
        self.cb_far.addItems(["Navier-Stokes", "Telea", "Плоскость фона (идеально для разводов)"])
        self.sp_f_don, self.sp_f_hal = self._spin(5, 60, " px"), self._spin(0, 25, " px")
        self.sp_f_fea, self.sp_f_bld = self._spin(3, 45, " px", 2), self._spin(20, 100, " %")

        for lbl, w in [("Возле мыши (инструмент):", self.cb_near), ("Возле мыши (радиус доноров):", self.sp_n_don), ("Возле мыши (отступ от края):", self.sp_n_hal), ("Возле мыши (размытие пера):", self.sp_n_fea), ("Возле мыши (сила смешивания):", self.sp_n_bld), ("Вдалеке от мыши (инструмент):", self.cb_far), ("Вдалеке от мыши (радиус доноров):", self.sp_f_don), ("Вдалеке от мыши (отступ от края):", self.sp_f_hal), ("Вдалеке от мыши (размытие пера):", self.sp_f_fea), ("Вдалеке от мыши (сила смешивания):", self.sp_f_bld)]:
            f_w.addRow(lbl, w)
        layout.addWidget(g_w)

        scroll.setWidget(box)
        outer.addWidget(scroll)
        btn_save = QPushButton("💾 Сохранить настройки в файл (env/config.json)")
        btn_save.setStyleSheet("background: #2e7d32; color: white; font-weight: bold; padding: 8px;")
        btn_save.clicked.connect(self._on_save_clicked)
        outer.addWidget(btn_save)

    def _spin(self, lo, hi, suf="", step=1):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        if suf:
            s.setSuffix(suf)
        return s

    def _on_ping(self):
        ok, msg = ping_server(self.ed_url.text())
        self.lbl_st.setText(msg)
        self.lbl_st.setStyleSheet(f"color: {'#2e7d32' if ok else '#c62828'}; font-weight: bold;")

    def remote_shutdown(self):
        url = normalize_url(self.ed_url.text())
        if url and QMessageBox.question(self, "Выключение", f"Остановить сервер {url}?") == QMessageBox.StandardButton.Yes:
            _, msg = shutdown_server(url)
            self.lbl_st.setText(msg)

    def load_settings(self):
        c = load_app_config()
        self.combo_mode.setCurrentIndex(c["seg_mode"])
        self.ed_url.setText(c["lan_server_url"])
        for w, k in [(self.sp_dust, "dust_sens"), (self.sp_color, "color_sens"), (self.sp_sh_w, "shadow_width_px"), (self.sp_sh_max, "max_shadow_spot"), (self.sp_conf, "bg_confidence"), (self.sp_pad, "padding"), (self.cb_near, "near_method"), (self.sp_n_don, "near_donor_r"), (self.sp_n_hal, "near_halo_px"), (self.sp_n_fea, "near_feather"), (self.sp_n_bld, "near_blend"), (self.cb_far, "far_method"), (self.sp_f_don, "far_donor_r"), (self.sp_f_hal, "far_halo_px"), (self.sp_f_fea, "far_feather"), (self.sp_f_bld, "far_blend")]:
            (w.setCurrentIndex if hasattr(w, "setCurrentIndex") else w.setValue)(c[k])

    def get_config(self) -> dict:
        c = load_app_config()
        c.update({"seg_mode": self.combo_mode.currentIndex(), "lan_server_url": normalize_url(self.ed_url.text()), "dust_sens": self.sp_dust.value(), "color_sens": self.sp_color.value(), "shadow_width_px": self.sp_sh_w.value(), "max_shadow_spot": self.sp_sh_max.value(), "bg_confidence": self.sp_conf.value(), "padding": self.sp_pad.value(), "near_method": self.cb_near.currentIndex(), "near_donor_r": self.sp_n_don.value(), "near_halo_px": self.sp_n_hal.value(), "near_feather": self.sp_n_fea.value(), "near_blend": self.sp_n_bld.value(), "far_method": self.cb_far.currentIndex(), "far_donor_r": self.sp_f_don.value(), "far_halo_px": self.sp_f_hal.value(), "far_feather": self.sp_f_fea.value(), "far_blend": self.sp_f_bld.value()})
        return c

    def _on_save_clicked(self):
        save_app_config(self.get_config())
        QMessageBox.information(self, "Сохранено", "Настройки записаны в env/config.json")
