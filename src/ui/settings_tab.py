from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QTreeWidget, QTreeWidgetItem,
    QStackedWidget, QPushButton, QMessageBox, QScrollArea
)
from PySide6.QtCore import Qt
from config_store import load_app_config, save_app_config, reset_app_config
from .lan_client import normalize_url, ping_server, shutdown_server
from .settings_pages import build_settings_pages

class SettingsTab(QWidget):
    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self._init_ui()
        self.load_settings()

    def _init_ui(self):
        outer = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Разделы настроек")
        self.tree.setMinimumWidth(200)
        self.tree.setMaximumWidth(280)

        self.stack = QStackedWidget()
        pages = build_settings_pages(self)
        groups = {}
        for idx, (grp_name, item_name, widget) in enumerate(pages):
            if grp_name not in groups:
                g_item = QTreeWidgetItem(self.tree, [grp_name])
                g_item.setFlags(g_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                groups[grp_name] = g_item
            child = QTreeWidgetItem(groups[grp_name], [item_name])
            child.setData(0, Qt.ItemDataRole.UserRole, idx)
            sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(widget)
            self.stack.addWidget(sc)

        self.tree.expandAll()
        self.tree.currentItemChanged.connect(self._on_tree_select)
        split.addWidget(self.tree)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        outer.addWidget(split)

        btn_row = QHBoxLayout()
        btn_save = QPushButton("💾 Сохранить настройки (env/config.json)")
        btn_save.setStyleSheet("background-color: #16a34a; color: white; font-weight: bold; padding: 9px;")
        btn_save.clicked.connect(self._on_save_clicked)

        btn_reset = QPushButton("🔄 Сбросить по умолчанию")
        btn_reset.setStyleSheet("background-color: #334155; color: #f8fafc; font-weight: bold; padding: 9px;")
        btn_reset.clicked.connect(self._on_reset_clicked)

        btn_row.addWidget(btn_save, 2)
        btn_row.addWidget(btn_reset, 1)
        outer.addLayout(btn_row)

    def _on_tree_select(self, cur, _prev):
        if cur is not None:
            idx = cur.data(0, Qt.ItemDataRole.UserRole)
            if idx is not None:
                self.stack.setCurrentIndex(int(idx))

    def _on_ping(self):
        ok, msg = ping_server(self.ed_url.text())
        self.lbl_st.setText(msg)
        self.lbl_st.setStyleSheet(f"color: {'#4ade80' if ok else '#f87171'}; font-weight: bold;")

    def remote_shutdown(self):
        url = normalize_url(self.ed_url.text())
        if url and QMessageBox.question(self, "Выключение", f"Остановить сервер {url}?") == QMessageBox.StandardButton.Yes:
            _, msg = shutdown_server(url)
            self.lbl_st.setText(msg)

    def _field_map(self):
        return [
            (self.combo_mode, "seg_mode"), (self.ed_url, "lan_server_url"), (self.sp_conf, "bg_confidence"),
            (self.sp_pad, "padding"), (self.sp_gamma, "gamma"), (self.chk_adapt, "adaptive"), (self.sp_workers, "workers"),
            (self.sp_dust, "dust_sens"), (self.sp_d_area, "dust_min_area"), (self.sp_pz, "plane_z_min"),
            (self.sp_sh_w, "shadow_width_px"), (self.sp_sh_sens, "shadow_sens"), (self.sp_sh_max, "max_shadow_spot"),
            (self.sp_color, "color_sens"), (self.sp_b_sc, "broad_scale_px"), (self.sp_b_max, "broad_max_area"),
            (self.cb_near, "near_method"), (self.sp_n_don, "near_donor_r"), (self.sp_n_hal, "near_halo_px"),
            (self.sp_n_fea, "near_feather"), (self.sp_n_bld, "near_blend"), (self.cb_far, "far_method"),
            (self.sp_f_don, "far_donor_r"), (self.sp_f_hal, "far_halo_px"), (self.sp_f_fea, "far_feather"), (self.sp_f_bld, "far_blend")
        ]

    def load_settings(self):
        c = load_app_config()
        for w, k in self._field_map():
            if hasattr(w, "setCurrentIndex"): w.setCurrentIndex(int(c[k]))
            elif w is self.ed_url: w.setText(str(c[k]))
            elif hasattr(w, "setChecked"): w.setChecked(bool(c[k]))
            else: w.setValue(c[k])

    def get_config(self) -> dict:
        c = load_app_config()
        for w, k in self._field_map():
            if hasattr(w, "currentIndex"): c[k] = w.currentIndex()
            elif w is self.ed_url: c[k] = normalize_url(w.text())
            elif hasattr(w, "isChecked"): c[k] = w.isChecked()
            else: c[k] = w.value()
        return c

    def _on_save_clicked(self):
        save_app_config(self.get_config())
        QMessageBox.information(self, "Сохранено", "Все настройки записаны в env/config.json")

    def _on_reset_clicked(self):
        if QMessageBox.question(self, "Сброс настроек", "Удалить env/config.json и вернуть настройки по умолчанию?") == QMessageBox.StandardButton.Yes:
            reset_app_config()
            self.load_settings()
            QMessageBox.information(self, "Сброшено", "Настройки возвращены к значениям по умолчанию.")
