import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root
    default property alias content: innerCol.data
    property string title: ""

    Layout.fillWidth: true
    color: TwTokens.bgSurface
    border.color: TwTokens.borderSubtle
    border.width: 1
    radius: TwTokens.roundedLg
    implicitHeight: innerCol.implicitHeight + TwTokens.p4 * 2

    ColumnLayout {
        id: innerCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: TwTokens.p4
        spacing: TwTokens.p2

        Text {
            visible: root.title !== ""
            text: root.title
            color: TwTokens.accentPrimary
            font.pixelSize: 14
            font.bold: true
            Layout.fillWidth: true
        }
    }
}
