import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    property int sectionIdx: 0
    Layout.fillWidth: true
    spacing: TwTokens.p3

    TwCard {
        visible: sectionIdx === 1; title: backend.tr("sec_ai_det")
        TwSettingRow { label: "Режим поиска дефектов:"; ComboBox { model: ["Только классический детектор", "Комбинированный (Классика + AI)", "Только AI-детектор сервера"]; currentIndex: backend.cfg("ai_detect_mode"); onActivated: backend.setCfg("ai_detect_mode", currentIndex) } }
        TwSettingRow { label: "Чувствительность AI-детектора (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("ai_detect_sens"); onValueModified: backend.setCfg("ai_detect_sens", value) } }
        TwSettingRow { label: "Мин. площадь цели AI (px):"; SpinBox { from: 2; to: 100; value: backend.cfg("ai_detect_min_area"); onValueModified: backend.setCfg("ai_detect_min_area", value) } }
        TwSettingRow { label: "Включить AI-критика (JSON наставник):"; Switch { checked: backend.cfg("ai_critic_enabled"); onToggled: backend.setCfg("ai_critic_enabled", checked) } }
        TwSettingRow { label: "Область проверки AI-критика:"; ComboBox { model: ["Только в тени возле мыши", "Тень + крупные/цветные пятна", "Все объекты на кадре"]; currentIndex: backend.cfg("ai_critic_scope"); onActivated: backend.setCfg("ai_critic_scope", currentIndex) } }
        TwSettingRow { label: "Порог залома шва AI (x0.1):"; SpinBox { from: 10; to: 100; value: backend.cfg("ai_critic_seam_limit"); onValueModified: backend.setCfg("ai_critic_seam_limit", value) } }
        TwSettingRow { label: "Порог остатка пятна AI (x0.1):"; SpinBox { from: 15; to: 120; value: backend.cfg("ai_critic_residue_limit"); onValueModified: backend.setCfg("ai_critic_residue_limit", value) } }
    }

    TwCard {
        visible: sectionIdx === 3; title: backend.tr("sec_det_dust")
        TwSettingRow { label: "Чувствительность к соринкам (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("dust_sens"); onValueModified: backend.setCfg("dust_sens", value) } }
        TwSettingRow { label: "Мин. площадь пылинки (px):"; SpinBox { from: 1; to: 50; value: backend.cfg("dust_min_area"); onValueModified: backend.setCfg("dust_min_area", value) } }
        TwSettingRow { label: "Порог плоскости кольца (%):"; SpinBox { from: 105; to: 300; stepSize: 5; value: backend.cfg("plane_z_min"); onValueModified: backend.setCfg("plane_z_min", value) } }
    }

    TwCard {
        visible: sectionIdx === 4; title: backend.tr("sec_det_shadow")
        TwSettingRow { label: "Ширина зоны тени (px):"; SpinBox { from: 40; to: 400; stepSize: 10; value: backend.cfg("shadow_width_px"); onValueModified: backend.setCfg("shadow_width_px", value) } }
        TwSettingRow { label: "Чувствительность переходов в тени (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("shadow_sens"); onValueModified: backend.setCfg("shadow_sens", value) } }
        TwSettingRow { label: "Чувствительность к цвету (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("color_sens"); onValueModified: backend.setCfg("color_sens", value) } }
    }

    TwCard {
        visible: sectionIdx === 5; title: backend.tr("sec_det_broad")
        TwSettingRow { label: "Масштаб эталона фона (px):"; SpinBox { from: 41; to: 201; stepSize: 10; value: backend.cfg("broad_scale_px"); onValueModified: backend.setCfg("broad_scale_px", value) } }
        TwSettingRow { label: "Макс. площадь пятна (px):"; SpinBox { from: 5000; to: 300000; stepSize: 5000; value: backend.cfg("broad_max_area"); onValueModified: backend.setCfg("broad_max_area", value) } }
    }
}
