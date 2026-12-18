import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import "components"

ApplicationWindow {
    id: win
    width: 940; height: 740; minimumWidth: 680; minimumHeight: 520
    visible: true
    title: backend.tr("app_title")

    Material.theme: backend.isDarkTheme ? Material.Dark : Material.Light
    Material.accent: Material.Blue
    color: TwTokens.bgCanvas

    Binding { target: TwTokens; property: "isDark"; value: backend.isDarkTheme }
    onClosing: backend.onWindowClosing()

    ColumnLayout {
        anchors.fill: parent; anchors.margins: TwTokens.p3; spacing: TwTokens.p3

        TabBar {
            id: navBar; Layout.fillWidth: true
            TabButton { text: backend.tr("tab_work") }
            TabButton { text: backend.tr("tab_editor") }
            TabButton { text: backend.tr("tab_settings") }
        }

        StackLayout {
            Layout.fillWidth: true; Layout.fillHeight: true
            currentIndex: navBar.currentIndex
            WorkView { Layout.fillWidth: true; Layout.fillHeight: true }
            EditorView { Layout.fillWidth: true; Layout.fillHeight: true }
            SettingsView { Layout.fillWidth: true; Layout.fillHeight: true }
        }
    }
}
