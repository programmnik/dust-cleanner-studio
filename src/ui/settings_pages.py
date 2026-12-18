import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel, QGroupBox, QLineEdit, QComboBox, QPushButton
)

def make_spin(lo, hi, suf="", step=1):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    if suf:
        s.setSuffix(suf)
    return s

def build_settings_pages(tab) -> list[tuple[str, str, QWidget]]:
    # 1. Сеть и AI-сервер
    p1 = QWidget(); f1 = QFormLayout(p1)
    tab.combo_mode = QComboBox()
    tab.combo_mode.addItems(["Только LAN AI-сервер на ПК", "Авто (LAN -> Локально)", "Локально (u2netp)"])
    tab.ed_url = QLineEdit()
    r_lan = QHBoxLayout()
    b_ping = QPushButton("Проверить"); b_ping.clicked.connect(tab._on_ping)
    b_off = QPushButton("🔌 Выключить ПК-сервер"); b_off.setStyleSheet("background:#7f1d1d; color:#fecaca;"); b_off.clicked.connect(tab.remote_shutdown)
    for w in (tab.ed_url, b_ping, b_off): r_lan.addWidget(w)
    tab.lbl_st = QLabel("Статус: не проверено")
    f1.addRow("Режим сегментации:", tab.combo_mode); f1.addRow("Адрес сервера (LAN):", r_lan); f1.addRow("", tab.lbl_st)

    # 2. Маска устройства и система
    p2 = QWidget(); f2 = QFormLayout(p2)
    tab.sp_conf, tab.sp_pad = make_spin(50, 99, " %"), make_spin(1, 50, " px")
    tab.sp_gamma = QDoubleSpinBox(); tab.sp_gamma.setRange(0.15, 0.95); tab.sp_gamma.setSingleStep(0.05)
    tab.chk_adapt = QCheckBox("Адаптивный контроль ОЗУ (50% свободной памяти)")
    tab.sp_workers = make_spin(1, max(1, (os.cpu_count() or 4) - 1))
    tab.chk_adapt.toggled.connect(lambda c: tab.sp_workers.setEnabled(not c))
    for lbl, w in [("Уверенность защиты мыши:", tab.sp_conf), ("Отступ от контура мыши:", tab.sp_pad), ("Гамма проявки (видео/проверка):", tab.sp_gamma), ("Контроль памяти:", tab.chk_adapt), ("Потоков на клиенте:", tab.sp_workers)]: f2.addRow(lbl, w)

    # 3. Детектор: Пыль и фильтр плоскости
    p3 = QWidget(); f3 = QFormLayout(p3)
    tab.sp_dust, tab.sp_d_area, tab.sp_pz = make_spin(10, 100, " %"), make_spin(1, 50, " px"), make_spin(105, 300, " %", 5)
    for lbl, w in [("Чувствительность к соринкам:", tab.sp_dust), ("Мин. площадь пылинки:", tab.sp_d_area), ("Порог контраста над плоскостью:", tab.sp_pz)]: f3.addRow(lbl, w)

    # 4. Детектор: Тень возле мыши
    p4 = QWidget(); f4 = QFormLayout(p4)
    tab.sp_sh_w, tab.sp_sh_sens, tab.sp_sh_max = make_spin(40, 400, " px", 10), make_spin(10, 100, " %"), make_spin(200, 15000, " px", 250)
    for lbl, w in [("Ширина зоны тени от мыши:", tab.sp_sh_w), ("Чувствительность переходов в тени:", tab.sp_sh_sens), ("Макс. площадь серого пятна в тени:", tab.sp_sh_max)]: f4.addRow(lbl, w)

    # 5. Детектор: Широкие и жёлтые пятна
    p5 = QWidget(); f5 = QFormLayout(p5)
    tab.sp_color, tab.sp_b_sc, tab.sp_b_max = make_spin(10, 100, " %"), make_spin(41, 201, " px", 10), make_spin(5000, 300000, " px", 5000)
    for lbl, w in [("Чувствительность к цветным пятнам:", tab.sp_color), ("Масштаб эталона фона (1/4x):", tab.sp_b_sc), ("Макс. площадь широкого пятна:", tab.sp_b_max)]: f5.addRow(lbl, w)

    # 6. Воркер: Инструменты (тень / фон)
    p6 = QWidget(); l6 = QVBoxLayout(p6)
    g_n, g_f = QGroupBox("Возле мыши (в тени)"), QGroupBox("Вдалеке от мыши (открытый фон)")
    fn, ff = QFormLayout(g_n), QFormLayout(g_f)
    tab.cb_near = QComboBox(); tab.cb_near.addItems(["Navier-Stokes (градиент тени)", "Telea", "Плоскость фона"])
    tab.sp_n_don, tab.sp_n_hal, tab.sp_n_fea, tab.sp_n_bld = make_spin(3, 30, " px"), make_spin(0, 15, " px"), make_spin(3, 25, " px", 2), make_spin(20, 100, " %")
    for lbl, w in [("Инструмент:", tab.cb_near), ("Радиус доноров:", tab.sp_n_don), ("Отступ от края пятна:", tab.sp_n_hal), ("Размытие пера:", tab.sp_n_fea), ("Сила смешивания:", tab.sp_n_bld)]: fn.addRow(lbl, w)

    tab.cb_far = QComboBox(); tab.cb_far.addItems(["Navier-Stokes", "Telea", "Плоскость фона (разводы)"])
    tab.sp_f_don, tab.sp_f_hal, tab.sp_f_fea, tab.sp_f_bld = make_spin(5, 60, " px"), make_spin(0, 25, " px"), make_spin(3, 45, " px", 2), make_spin(20, 100, " %")
    for lbl, w in [("Инструмент:", tab.cb_far), ("Радиус доноров:", tab.sp_f_don), ("Отступ от края пятна:", tab.sp_f_hal), ("Размытие пера:", tab.sp_f_fea), ("Сила смешивания:", tab.sp_f_bld)]: ff.addRow(lbl, w)
    l6.addWidget(g_n); l6.addWidget(g_f)

    return [
        ("Сеть и AI", "LAN GPU-сервер", p1),
        ("Маска и система", "Защита мыши и ОЗУ", p2),
        ("Детектор", "1. Пыль и соринки", p3),
        ("Детектор", "2. Тень возле мыши", p4),
        ("Детектор", "3. Широкие и цветные пятна", p5),
        ("Воркер", "Инструменты ретуши", p6),
    ]
