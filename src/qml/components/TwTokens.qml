pragma Singleton
import QtQuick

QtObject {
    property bool isDark: true

    // Tailwind-палитра (Slate + Blue/Emerald/Rose)
    readonly property color bgCanvas: isDark ? "#0f172a" : "#f1f5f9"
    readonly property color bgSurface: isDark ? "#1e293b" : "#ffffff"
    readonly property color bgMuted: isDark ? "#0b1120" : "#e2e8f0"
    readonly property color borderSubtle: isDark ? "#334155" : "#cbd5e1"
    readonly property color textPrimary: isDark ? "#f8fafc" : "#0f172a"
    readonly property color textMuted: isDark ? "#94a3b8" : "#475569"
    readonly property color accentPrimary: "#2563eb"
    readonly property color accentSuccess: "#16a34a"
    readonly property color accentDanger: "#dc2626"

    // Отступы и скругления (Tailwind scale)
    readonly property int p2: 8
    readonly property int p3: 12
    readonly property int p4: 16
    readonly property int roundedLg: 12
    readonly property int roundedMd: 8
}
