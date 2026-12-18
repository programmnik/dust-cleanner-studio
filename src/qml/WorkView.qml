import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import "components"

ColumnLayout {
    id: root
    spacing: TwTokens.p3

    TwCard {
        RowLayout {
            Layout.fillWidth: true; spacing: TwTokens.p2
            Button { text: backend.tr("btn_files"); icon.source: "icons/folder.svg"; onClicked: fileDlg.open() }
            Button { text: backend.tr("btn_folder"); icon.source: "icons/folder.svg"; onClicked: folderDlg.open() }
            Button { text: backend.tr("btn_clear"); onClicked: backend.clearFiles() }
            Item { Layout.fillWidth: true }
            Label { text: backend.filesCount + " файлов"; color: TwTokens.textMuted }
        }
        Rectangle {
            Layout.fillWidth: true; Layout.preferredHeight: 110
            color: TwTokens.bgMuted; radius: TwTokens.roundedMd; border.color: TwTokens.borderSubtle
            ListView {
                anchors.fill: parent; anchors.margins: 6; clip: true
                model: backend.fileListModel
                delegate: Label { text: modelData; color: TwTokens.textPrimary; font.pixelSize: 12; padding: 3 }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            TextField { id: outEdit; Layout.fillWidth: true; placeholderText: backend.tr("lbl_out_dir"); onTextChanged: backend.outDir = text }
            Button { text: backend.tr("btn_browse"); icon.source: "icons/folder.svg"; onClicked: outDlg.open() }
        }
    }

    TwCard {
        CheckBox { id: chkDiag; text: backend.tr("chk_diag"); onCheckedChanged: backend.maskPreviewOnly = checked }
        CheckBox { id: chkVid; text: backend.tr("chk_vid_all"); onCheckedChanged: backend.videoAll = checked }
        CheckBox { id: chkLogs; text: backend.tr("chk_logs"); onCheckedChanged: backend.saveLogs = checked }
        TextField { Layout.fillWidth: true; enabled: !chkVid.checked; placeholderText: backend.tr("lbl_vid_names"); onTextChanged: backend.videoNames = text }
    }

    ProgressBar { Layout.fillWidth: true; from: 0; to: Math.max(1, backend.progressMax); value: backend.progressVal }

    Rectangle {
        Layout.fillWidth: true; Layout.fillHeight: true
        color: TwTokens.bgMuted; radius: TwTokens.roundedMd; border.color: TwTokens.borderSubtle
        ScrollView {
            anchors.fill: parent; anchors.margins: TwTokens.p2
            TextArea { text: backend.logText; readOnly: true; color: TwTokens.textPrimary; background: null; wrapMode: TextEdit.Wrap }
        }
    }

    RowLayout {
        Layout.fillWidth: true; spacing: TwTokens.p2
        Button { text: backend.tr("btn_start"); enabled: !backend.isRunning; icon.source: "icons/play.svg"; icon.color: "white"; Material.background: TwTokens.accentPrimary; Material.foreground: "white"; onClicked: backend.startBatch() }
        Button { text: backend.tr("btn_stop"); enabled: backend.isRunning; icon.source: "icons/stop.svg"; onClicked: backend.stopBatch() }
        Item { Layout.fillWidth: true }
        Button { text: backend.tr("btn_kill_srv"); icon.source: "icons/power.svg"; icon.color: "white"; Material.background: TwTokens.accentDanger; Material.foreground: "white"; onClicked: backend.shutdownServer() }
    }

    FileDialog { id: fileDlg; fileMode: FileDialog.OpenFiles; nameFilters: ["Images (*.png *.jpg *.jpeg *.webp)"]; onAccepted: backend.addFileUrls(selectedFiles) }
    FolderDialog { id: folderDlg; onAccepted: backend.addFolderUrl(selectedFolder) }
    FolderDialog { id: outDlg; onAccepted: { outEdit.text = backend.urlToPath(selectedFolder) } }
}
