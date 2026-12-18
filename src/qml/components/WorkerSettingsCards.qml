import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    property int sectionIdx: 0
    Layout.fillWidth: true
    spacing: TwTokens.p3

    TwCard {
        visible: sectionIdx === 2; title: backend.tr("sec_mask")
        TwSettingRow { label: "Уверенность защиты мыши (%):"; SpinBox { from: 50; to: 99; value: backend.cfg("bg_confidence"); onValueModified: backend.setCfg("bg_confidence", value) } }
        TwSettingRow { label: "Отступ от контура мыши (px):"; SpinBox { from: 1; to: 50; value: backend.cfg("padding"); onValueModified: backend.setCfg("padding", value) } }
        TwSettingRow { label: "Адаптивный контроль ОЗУ (50%):"; Switch { checked: backend.cfg("adaptive"); onToggled: backend.setCfg("adaptive", checked) } }
        TwSettingRow { label: "Макс. потоков на клиенте:"; SpinBox { from: 1; to: 16; value: backend.cfg("workers"); onValueModified: backend.setCfg("workers", value) } }
    }

    TwCard {
        visible: sectionIdx === 6; title: backend.tr("sec_worker")
        TwSettingRow { label: "Тень: инструмент:"; ComboBox { model: ["Navier-Stokes", "Telea"]; currentIndex: backend.cfg("near_method"); onActivated: backend.setCfg("near_method", currentIndex) } }
        TwSettingRow { label: "Тень: радиус доноров (px):"; SpinBox { from: 3; to: 20; value: backend.cfg("near_donor_r"); onValueModified: backend.setCfg("near_donor_r", value) } }
        TwSettingRow { label: "Тень: сохранять яркость L при удалении цвета:"; Switch { checked: backend.cfg("near_keep_luma_color"); onToggled: backend.setCfg("near_keep_luma_color", checked) } }
        TwSettingRow { label: "Тень: авто-откат при заломе шва:"; Switch { checked: backend.cfg("near_seam_rollback"); onToggled: backend.setCfg("near_seam_rollback", checked) } }
        TwSettingRow { label: "Тень: число микрошагов кисти:"; SpinBox { from: 4; to: 16; value: backend.cfg("near_sub_steps"); onValueModified: backend.setCfg("near_sub_steps", value) } }
        TwSettingRow { label: "Фон: инструмент:"; ComboBox { model: ["Navier-Stokes", "Telea", "Квадратичная плоскость"]; currentIndex: backend.cfg("far_method"); onActivated: backend.setCfg("far_method", currentIndex) } }
        TwSettingRow { label: "Фон: радиус доноров (px):"; SpinBox { from: 5; to: 60; value: backend.cfg("far_donor_r"); onValueModified: backend.setCfg("far_donor_r", value) } }
        TwSettingRow { label: "Фон: отступ от ореола грязи (px):"; SpinBox { from: 0; to: 25; value: backend.cfg("far_halo_px"); onValueModified: backend.setCfg("far_halo_px", value) } }
    }
}
