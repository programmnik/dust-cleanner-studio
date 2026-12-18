import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import "components"

ColumnLayout {
    id: root
    spacing: TwTokens.p3

    TwCard {
        Layout.fillWidth: true
        RowLayout {
            spacing: TwTokens.p2
            Button { text: backend.tr("ed_open"); onClicked: edFileDlg.open() }
            ComboBox {
                id: toolBox; Layout.preferredWidth: 230
                model: ["Ластик: удалить пятно", "Кисть: добавить пятно", "Кисть: расширить маску мыши", "Ластик: сузить маску мыши"]
                onCurrentIndexChanged: backend.editorTool = currentIndex
            }
            SpinBox { id: brushSpin; from: 3; to: 120; value: 22; onValueChanged: backend.editorBrush = value }
            Item { Layout.fillWidth: true }
            Button {
                text: backend.tr("ed_apply")
                Material.background: TwTokens.accentSuccess; Material.foreground: "white"
                onClicked: backend.applyEditorHeal()
            }
        }
    }

    Rectangle {
        Layout.fillWidth: true; Layout.fillHeight: true
        color: TwTokens.bgMuted; radius: TwTokens.roundedLg; border.color: TwTokens.borderSubtle; clip: true

        Image {
            id: previewImg
            anchors.fill: parent; anchors.margins: TwTokens.p2
            fillMode: Image.PreserveAspectFit; cache: false
            source: backend.editorPreviewUrl

            MouseArea {
                anchors.fill: parent
                onPressed: (m) => backend.editorPaintAt(m.x, m.y, previewImg.width, previewImg.height)
                onPositionChanged: (m) => { if (pressed) backend.editorPaintAt(m.x, m.y, previewImg.width, previewImg.height) }
            }
        }
    }

    Label { text: backend.editorStatus || backend.tr("ed_hint"); color: TwTokens.textMuted }
    FileDialog { id: edFileDlg; nameFilters: ["Images (*.png *.jpg *.jpeg *.webp)"]; onAccepted: backend.openEditorUrl(selectedFile) }
}
