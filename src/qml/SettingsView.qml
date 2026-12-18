import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ColumnLayout {
    id: root
    property int sectionIdx: 0
    spacing: TwTokens.p3

    SplitView {
        Layout.fillWidth: true; Layout.fillHeight: true; orientation: Qt.Horizontal

        Rectangle {
            SplitView.preferredWidth: 230; SplitView.minimumWidth: 160
            color: TwTokens.bgSurface; radius: TwTokens.roundedLg; border.color: TwTokens.borderSubtle
            ListView {
                anchors.fill: parent; anchors.margins: 6; clip: true
                model: [backend.tr("sec_net"), backend.tr("sec_mask"), backend.tr("sec_det_dust"), backend.tr("sec_det_shadow"), backend.tr("sec_det_broad"), backend.tr("sec_worker")]
                delegate: ItemDelegate { width: ListView.view.width; text: modelData; highlighted: root.sectionIdx === index; onClicked: root.sectionIdx = index }
            }
        }

        ScrollView {
            SplitView.fillWidth: true; clip: true; contentWidth: availableWidth
            ColumnLayout {
                width: parent.width; spacing: TwTokens.p3

                TwCard {
                    visible: root.sectionIdx === 0; title: backend.tr("sec_net")
                    TwSettingRow { label: backend.tr("lbl_theme"); ComboBox { model: ["Dark", "Light"]; currentIndex: backend.cfg("ui_theme") === "Light" ? 1 : 0; onActivated: backend.setCfg("ui_theme", currentText) } }
                    TwSettingRow { label: backend.tr("lbl_lang"); ComboBox { model: ["ru", "en"]; currentIndex: backend.cfg("ui_lang") === "en" ? 1 : 0; onActivated: backend.setCfg("ui_lang", currentText) } }
                    TwSettingRow { label: "Режим маски:"; ComboBox { model: ["LAN GPU-сервер", "Авто (LAN -> Локально)", "Локально (u2netp)"]; currentIndex: backend.cfg("seg_mode"); onActivated: backend.setCfg("seg_mode", currentIndex) } }
                    TwSettingRow { label: "URL сервера:"; TextField { Layout.preferredWidth: 220; text: backend.cfg("lan_server_url"); onEditingFinished: backend.setCfg("lan_server_url", text) } Button { text: backend.tr("btn_ping"); onClicked: backend.pingLanServer() } }
                    Label { text: backend.serverStatus; color: TwTokens.textMuted }
                }

                TwCard {
                    visible: root.sectionIdx === 1; title: backend.tr("sec_mask")
                    TwSettingRow { label: "Уверенность защиты мыши (%):"; SpinBox { from: 50; to: 99; value: backend.cfg("bg_confidence"); onValueModified: backend.setCfg("bg_confidence", value) } }
                    TwSettingRow { label: "Отступ от контура мыши (px):"; SpinBox { from: 1; to: 50; value: backend.cfg("padding"); onValueModified: backend.setCfg("padding", value) } }
                    TwSettingRow { label: "Адаптивный контроль ОЗУ (50%):"; Switch { checked: backend.cfg("adaptive"); onToggled: backend.setCfg("adaptive", checked) } }
                    TwSettingRow { label: "Макс. потоков на клиенте:"; SpinBox { from: 1; to: 16; value: backend.cfg("workers"); onValueModified: backend.setCfg("workers", value) } }
                }

                TwCard {
                    visible: root.sectionIdx === 2; title: backend.tr("sec_det_dust")
                    TwSettingRow { label: "Режим AI-детектора:"; ComboBox { model: ["Только классика", "Комбинированный (Классика + AI)", "Только AI-детектор"]; currentIndex: backend.cfg("ai_detect_mode"); onActivated: backend.setCfg("ai_detect_mode", currentIndex) } }
                    TwSettingRow { label: "AI-критик воркера (откат/доуборка JSON):"; Switch { checked: backend.cfg("ai_critic_enabled"); onToggled: backend.setCfg("ai_critic_enabled", checked) } }
                    TwSettingRow { label: "Чувствительность к соринкам (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("dust_sens"); onValueModified: backend.setCfg("dust_sens", value) } }
                    TwSettingRow { label: "Мин. площадь пылинки (px):"; SpinBox { from: 1; to: 50; value: backend.cfg("dust_min_area"); onValueModified: backend.setCfg("dust_min_area", value) } }
                    TwSettingRow { label: "Порог плоскости кольца (%):"; SpinBox { from: 105; to: 300; stepSize: 5; value: backend.cfg("plane_z_min"); onValueModified: backend.setCfg("plane_z_min", value) } }
                }

                TwCard {
                    visible: root.sectionIdx === 3; title: backend.tr("sec_det_shadow")
                    TwSettingRow { label: "Ширина зоны тени (px):"; SpinBox { from: 40; to: 400; stepSize: 10; value: backend.cfg("shadow_width_px"); onValueModified: backend.setCfg("shadow_width_px", value) } }
                    TwSettingRow { label: "Чувствительность переходов в тени (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("shadow_sens"); onValueModified: backend.setCfg("shadow_sens", value) } }
                    TwSettingRow { label: "Чувствительность к цвету (%):"; SpinBox { from: 10; to: 100; value: backend.cfg("color_sens"); onValueModified: backend.setCfg("color_sens", value) } }
                }

                TwCard {
                    visible: root.sectionIdx === 4; title: backend.tr("sec_det_broad")
                    TwSettingRow { label: "Масштаб эталона фона (px):"; SpinBox { from: 41; to: 201; stepSize: 10; value: backend.cfg("broad_scale_px"); onValueModified: backend.setCfg("broad_scale_px", value) } }
                    TwSettingRow { label: "Макс. площадь пятна (px):"; SpinBox { from: 5000; to: 300000; stepSize: 5000; value: backend.cfg("broad_max_area"); onValueModified: backend.setCfg("broad_max_area", value) } }
                }

                TwCard {
                    visible: root.sectionIdx === 5; title: backend.tr("sec_worker")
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
        }
    }

    RowLayout {
        Layout.fillWidth: true; spacing: TwTokens.p2
        Button { text: backend.tr("btn_save_cfg"); icon.source: "icons/save.svg"; icon.color: "white"; Material.background: TwTokens.accentSuccess; Material.foreground: "white"; onClicked: backend.saveConfig() }
        Button { text: backend.tr("btn_reset_cfg"); icon.source: "icons/reset.svg"; onClicked: backend.resetConfig() }
    }
}
