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
            SplitView.preferredWidth: 235; SplitView.minimumWidth: 165
            color: TwTokens.bgSurface; radius: TwTokens.roundedLg; border.color: TwTokens.borderSubtle
            ListView {
                anchors.fill: parent; anchors.margins: 6; clip: true
                model: [backend.tr("sec_net"), backend.tr("sec_ai_det"), backend.tr("sec_mask"), backend.tr("sec_det_dust"), backend.tr("sec_det_shadow"), backend.tr("sec_det_broad"), backend.tr("sec_worker")]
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
                    TwSettingRow { label: "Режим маски объекта:"; ComboBox { model: ["LAN GPU-сервер", "Авто (LAN -> Локально)", "Локально (u2netp)"]; currentIndex: backend.cfg("seg_mode"); onActivated: backend.setCfg("seg_mode", currentIndex) } }
                    TwSettingRow { label: "URL сервера:"; TextField { Layout.preferredWidth: 220; text: backend.cfg("lan_server_url"); onEditingFinished: backend.setCfg("lan_server_url", text) } Button { text: backend.tr("btn_ping"); onClicked: backend.pingLanServer() } }
                    Label { text: backend.serverStatus; color: TwTokens.textMuted }
                }
                AiSettingsCards { sectionIdx: root.sectionIdx }
                WorkerSettingsCards { sectionIdx: root.sectionIdx }
            }
        }
    }

    RowLayout {
        Layout.fillWidth: true; spacing: TwTokens.p2
        Button { text: backend.tr("btn_save_cfg"); icon.source: "icons/save.svg"; icon.color: "white"; Material.background: TwTokens.accentSuccess; Material.foreground: "white"; onClicked: backend.saveConfig() }
        Button { text: backend.tr("btn_reset_cfg"); icon.source: "icons/reset.svg"; onClicked: backend.resetConfig() }
    }
}
