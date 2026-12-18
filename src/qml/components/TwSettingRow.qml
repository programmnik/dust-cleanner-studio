import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

RowLayout {
    id: root
    property string label: ""
    default property alias control: slotBox.data
    Layout.fillWidth: true
    spacing: TwTokens.p3

    Label {
        text: root.label
        color: TwTokens.textPrimary
        font.pixelSize: 13
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
    }
    RowLayout {
        id: slotBox
        Layout.alignment: Qt.AlignRight
    }
}
