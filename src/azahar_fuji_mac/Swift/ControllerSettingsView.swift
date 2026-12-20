// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import Combine
import SwiftUI

@MainActor
private final class ControlCaptureCoordinator: ObservableObject {
    @Published var capturingControlID: String?
    @Published var pulseOn: Bool = false

    private var keyMonitor: Any?
    private var gamepadPollTimer: Timer?
    private var pulseTimer: Timer?
    private weak var settingsStore: SettingsStore?

    func startCapture(for controlID: String, settingsStore: SettingsStore) {
        stopCapture()

        self.settingsStore = settingsStore
        self.capturingControlID = controlID
        self.pulseOn = true

        settingsStore.beginGamepadCapture()

        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { [weak self] event in
            let eventType = event.type
            let keyCode = event.keyCode
            let modifierFlags = event.modifierFlags
            let consumed = MainActor.assumeIsolated {
                guard let self else { return false }
                return self.handleKeyEvent(type: eventType, keyCode: keyCode, modifierFlags: modifierFlags)
            }
            return consumed ? nil : event
        }

        gamepadPollTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self,
                      let activeID = self.capturingControlID,
                      let store = self.settingsStore else {
                    return
                }
                if store.pollGamepadCapture(forControlID: activeID) {
                    self.stopCapture()
                }
            }
        }

        pulseTimer = Timer.scheduledTimer(withTimeInterval: 0.55, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.capturingControlID != nil else { return }
                withAnimation(.easeInOut(duration: 0.45)) {
                    self.pulseOn.toggle()
                }
            }
        }
    }

    func stopCapture() {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        gamepadPollTimer?.invalidate()
        gamepadPollTimer = nil
        pulseTimer?.invalidate()
        pulseTimer = nil
        settingsStore?.cancelGamepadCapture()
        capturingControlID = nil
        pulseOn = false
    }

    private func handleKeyEvent(
        type: NSEvent.EventType,
        keyCode: UInt16,
        modifierFlags: NSEvent.ModifierFlags
    ) -> Bool {
        guard let activeID = capturingControlID else {
            return false
        }

        if type == .keyDown {
            if modifierFlags.contains(.command) {
                stopCapture()
                return false
            }
            if keyCode == 0x35 { // Escape cancels
                stopCapture()
                return true
            }
            settingsStore?.setKeyboardKeyCode(keyCode, forControlID: activeID)
            stopCapture()
            return true
        }

        if type == .flagsChanged {
            let isPressedModifier =
                ((keyCode == 0x38 || keyCode == 0x3C) && modifierFlags.contains(.shift)) ||
                ((keyCode == 0x3A || keyCode == 0x3D) && modifierFlags.contains(.option)) ||
                ((keyCode == 0x3B || keyCode == 0x3E) && modifierFlags.contains(.control))

            if isPressedModifier {
                settingsStore?.setKeyboardKeyCode(keyCode, forControlID: activeID)
                stopCapture()
                return true
            }
        }

        return false
    }
}

private enum ControlGroupKind: CaseIterable, Identifiable, Hashable {
    case face
    case shoulder
    case circlePad
    case dpad
    case system

    var id: Self { self }

    @MainActor
    func title(using l10n: LocalizationStore) -> String {
        switch self {
        case .face: return l10n.strings.controllerGroupFace
        case .shoulder: return l10n.strings.controllerGroupShoulder
        case .circlePad: return l10n.strings.controllerGroupCirclePad
        case .dpad: return l10n.strings.controllerGroupDPad
        case .system: return l10n.strings.controllerGroupSystem
        }
    }

    var controlIDs: [String] {
        switch self {
        case .face:
            return ["button_a", "button_b", "button_x", "button_y"]
        case .shoulder:
            return ["button_l", "button_r", "button_zl", "button_zr"]
        case .circlePad:
            return ["circle_up", "circle_down", "circle_left", "circle_right"]
        case .dpad:
            return ["button_up", "button_down", "button_left", "button_right"]
        case .system:
            return ["button_start", "button_select", "button_home"]
        }
    }
}

private enum ControlVisualMeta {
    static func accentColor(for controlID: String) -> Color {
        switch controlID {
        case "button_a": return Color(red: 0.92, green: 0.28, blue: 0.28)
        case "button_b": return Color(red: 0.95, green: 0.72, blue: 0.16)
        case "button_x": return Color(red: 0.24, green: 0.56, blue: 0.96)
        case "button_y": return Color(red: 0.18, green: 0.76, blue: 0.45)
        default: return .accentColor
        }
    }

    static func shortLabel(for controlID: String) -> String {
        switch controlID {
        case "button_a": return "A"
        case "button_b": return "B"
        case "button_x": return "X"
        case "button_y": return "Y"
        case "button_l": return "L"
        case "button_r": return "R"
        case "button_zl": return "ZL"
        case "button_zr": return "ZR"
        case "button_start": return "START"
        case "button_select": return "SEL"
        case "button_home": return "HOME"
        default: return ""
        }
    }

    static func symbolName(for controlID: String) -> String? {
        switch controlID {
        case "circle_up", "button_up": return "arrow.up"
        case "circle_down", "button_down": return "arrow.down"
        case "circle_left", "button_left": return "arrow.left"
        case "circle_right", "button_right": return "arrow.right"
        case "button_home": return "house.fill"
        default: return nil
        }
    }
}

private struct ThreeDSDiagramView: View {
    let bindingsByID: [String: FujiControlBinding]
    let highlightedControlID: String?
    let capturingControlID: String?
    let preferGamepad: Bool
    let hasConnectedGamepad: Bool
    let onSelectControl: (String) -> Void
    @ObservedObject private var l10n = LocalizationStore.shared

    private var activeBinding: FujiControlBinding? {
        guard let highlightedControlID else { return nil }
        return bindingsByID[highlightedControlID]
    }

    private func isActive(_ id: String) -> Bool {
        highlightedControlID == id
    }

    var body: some View {
        VStack(spacing: 0) {
            // Shoulder triggers + Top Screen Shell
            VStack(spacing: -2) {
                // Shoulder buttons sitting clearly above Top Shell with 2 pt bottom overlap
                HStack(spacing: 0) {
                    HStack(spacing: 6) {
                        shoulderButton(id: "button_zl", label: "ZL", width: 30)
                        shoulderButton(id: "button_l", label: "L", width: 38)
                    }
                    Spacer()
                    HStack(spacing: 6) {
                        shoulderButton(id: "button_r", label: "R", width: 38)
                        shoulderButton(id: "button_zr", label: "ZR", width: 30)
                    }
                }
                .frame(width: 256)
                .zIndex(0)

                // Top Shell
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(white: 0.20), Color(white: 0.14)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .frame(width: 248, height: 74)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .strokeBorder(.white.opacity(0.12), lineWidth: 0.8)
                    )
                    .overlay {
                        // Top LCD
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(
                                LinearGradient(
                                    colors: [Color(red: 0.05, green: 0.07, blue: 0.12), Color(red: 0.08, green: 0.11, blue: 0.18)],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                            .frame(width: 154, height: 58)
                            .overlay(
                                RoundedRectangle(cornerRadius: 5, style: .continuous)
                                    .strokeBorder(.white.opacity(0.12), lineWidth: 0.6)
                            )
                            .overlay {
                                topScreenStatusOverlay
                            }
                    }
                    .zIndex(1)
            }
            .padding(.top, 2)

            // Hinge
            RoundedRectangle(cornerRadius: 3, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [Color(white: 0.25), Color(white: 0.13)],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .frame(width: 258, height: 7)
                .overlay(
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .strokeBorder(.white.opacity(0.10), lineWidth: 0.5)
                )

            // Bottom Shell
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [Color(white: 0.18), Color(white: 0.12)],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .frame(width: 256, height: 92)
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(.white.opacity(0.12), lineWidth: 0.8)
                )
                .overlay {
                    HStack(spacing: 6) {
                        // Left Controls: Circle Pad + D-Pad
                        VStack(spacing: 7) {
                            circlePadView
                            dPadView
                        }
                        .frame(width: 48)

                        // Center: Touch Screen + Select / Home / Start
                        VStack(spacing: 6) {
                            RoundedRectangle(cornerRadius: 4, style: .continuous)
                                .fill(Color(red: 0.06, green: 0.08, blue: 0.12))
                                .frame(width: 106, height: 58)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                                        .strokeBorder(.white.opacity(0.10), lineWidth: 0.6)
                                )
                                .overlay {
                                    Text("TOUCH")
                                        .font(.system(size: 8, weight: .semibold, design: .rounded))
                                        .foregroundStyle(.white.opacity(0.18))
                                }

                            HStack(spacing: 4) {
                                systemPill(id: "button_select", label: "SELECT")
                                systemPill(id: "button_home", label: "HOME")
                                systemPill(id: "button_start", label: "START")
                            }
                        }
                        .frame(maxWidth: .infinity)

                        // Right Controls: A / B / X / Y diamond
                        faceButtonsView
                            .frame(width: 48)
                    }
                    .padding(.horizontal, 8)
                }
        }
        .shadow(color: .black.opacity(0.22), radius: 8, y: 3)
    }

    @ViewBuilder
    private var topScreenStatusOverlay: some View {
        if let active = activeBinding {
            let isCapturing = capturingControlID == active.controlID
            let accent = ControlVisualMeta.accentColor(for: active.controlID)
            VStack(spacing: 4) {
                Text(l10n.controlDisplayName(for: active.controlID))
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.white)
                    .lineLimit(1)

                if isCapturing {
                    Text(l10n.strings.controllerPressKeyPrompt)
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(accent)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(accent.opacity(0.20)))
                } else {
                    HStack(spacing: 5) {
                        Text(active.keyDisplayName)
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(RoundedRectangle(cornerRadius: 4).fill(.white.opacity(0.16)))

                        if hasConnectedGamepad && preferGamepad {
                            Text(active.gamepadDisplayName)
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(.white.opacity(0.85))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Capsule().fill(accent.opacity(0.35)))
                        }
                    }
                }
            }
            .padding(.horizontal, 6)
        } else {
            VStack(spacing: 2) {
                Text("NINTENDO 3DS")
                    .font(.system(size: 9.5, weight: .bold, design: .rounded))
                    .tracking(1.2)
                    .foregroundStyle(.white.opacity(0.34))
                Text(l10n.strings.controllerClickToBindHint)
                    .font(.system(size: 8.5))
                    .foregroundStyle(.white.opacity(0.24))
            }
        }
    }

    private func shoulderButton(id: String, label: String, width: CGFloat) -> some View {
        let active = isActive(id)
        return Button {
            onSelectControl(id)
        } label: {
            Text(label)
                .font(.system(size: 8.5, weight: .bold, design: .rounded))
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .foregroundStyle(active ? .white : .white.opacity(0.75))
                .padding(.bottom, 2)
                .frame(width: width, height: 18)
                .background(
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .fill(active ? Color.accentColor : Color(white: 0.24))
                )
                .shadow(color: active ? Color.accentColor.opacity(0.75) : .clear, radius: 5)
        }
        .buttonStyle(.plain)
    }

    private var circlePadView: some View {
        let up = isActive("circle_up")
        let down = isActive("circle_down")
        let left = isActive("circle_left")
        let right = isActive("circle_right")
        let any = up || down || left || right

        return ZStack {
            Circle()
                .fill(Color(white: 0.27))
                .frame(width: 34, height: 34)
                .overlay(
                    Circle()
                        .strokeBorder(any ? Color.accentColor : .white.opacity(0.18), lineWidth: any ? 1.5 : 0.75)
                )
                .shadow(color: any ? Color.accentColor.opacity(0.6) : .clear, radius: 5)

            Circle()
                .fill(Color(white: 0.21))
                .frame(width: 22, height: 22)

            VStack {
                directionDot(id: "circle_up", active: up)
                Spacer()
                directionDot(id: "circle_down", active: down)
            }
            .frame(height: 29)

            HStack {
                directionDot(id: "circle_left", active: left)
                Spacer()
                directionDot(id: "circle_right", active: right)
            }
            .frame(width: 29)
        }
    }

    private func directionDot(id: String, active: Bool) -> some View {
        Button {
            onSelectControl(id)
        } label: {
            Circle()
                .fill(active ? Color.accentColor : Color.white.opacity(0.22))
                .frame(width: active ? 7 : 4, height: active ? 7 : 4)
                .shadow(color: active ? Color.accentColor : .clear, radius: 3)
        }
        .buttonStyle(.plain)
    }

    private var dPadView: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 2, style: .continuous)
                .fill(Color(white: 0.24))
                .frame(width: 10, height: 30)
            RoundedRectangle(cornerRadius: 2, style: .continuous)
                .fill(Color(white: 0.24))
                .frame(width: 30, height: 10)

            VStack(spacing: 10) {
                dPadArm(id: "button_up")
                dPadArm(id: "button_down")
            }
            HStack(spacing: 10) {
                dPadArm(id: "button_left")
                dPadArm(id: "button_right")
            }
        }
        .frame(width: 30, height: 30)
    }

    private func dPadArm(id: String) -> some View {
        let active = isActive(id)
        return Button {
            onSelectControl(id)
        } label: {
            RoundedRectangle(cornerRadius: 2, style: .continuous)
                .fill(active ? Color.accentColor : Color.white.opacity(0.14))
                .frame(width: 9, height: 9)
                .shadow(color: active ? Color.accentColor.opacity(0.8) : .clear, radius: 4)
        }
        .buttonStyle(.plain)
    }

    private var faceButtonsView: some View {
        ZStack {
            VStack(spacing: 16) {
                faceButton(id: "button_x", label: "X")
                faceButton(id: "button_b", label: "B")
            }
            HStack(spacing: 16) {
                faceButton(id: "button_y", label: "Y")
                faceButton(id: "button_a", label: "A")
            }
        }
        .frame(width: 46, height: 46)
    }

    private func faceButton(id: String, label: String) -> some View {
        let active = isActive(id)
        let color = ControlVisualMeta.accentColor(for: id)
        return Button {
            onSelectControl(id)
        } label: {
            Text(label)
                .font(.system(size: 8.5, weight: .bold, design: .rounded))
                .foregroundStyle(.white)
                .frame(width: 15, height: 15)
                .background(
                    Circle().fill(active ? color : color.opacity(0.45))
                )
                .overlay(
                    Circle().strokeBorder(.white.opacity(active ? 0.9 : 0.2), lineWidth: active ? 1.2 : 0.5)
                )
                .shadow(color: active ? color.opacity(0.9) : .clear, radius: 6)
                .scaleEffect(active ? 1.15 : 1.0)
        }
        .buttonStyle(.plain)
    }

    private func systemPill(id: String, label: String) -> some View {
        let active = isActive(id)
        return Button {
            onSelectControl(id)
        } label: {
            Text(label)
                .font(.system(size: 6.5, weight: .bold, design: .rounded))
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(active ? .white : .white.opacity(0.65))
                .padding(.horizontal, 5.5)
                .padding(.vertical, 3)
                .frame(minWidth: 34)
                .background(
                    Capsule().fill(active ? Color.accentColor : Color(white: 0.25))
                )
                .shadow(color: active ? Color.accentColor.opacity(0.8) : .clear, radius: 4)
        }
        .buttonStyle(.plain)
    }
}

private struct ControlBindingRow: View {
    let binding: FujiControlBinding
    let showGamepadBadge: Bool
    let isCapturing: Bool
    let pulseOn: Bool
    let onHoverChanged: (Bool) -> Void
    let onTriggerCapture: () -> Void

    @ViewState private var isHovered = false
    @ObservedObject private var l10n = LocalizationStore.shared

    var body: some View {
        HStack(spacing: 10) {
            controlBadge

            Text(l10n.controlDisplayName(for: binding.controlID))
                .font(.body)
                .foregroundStyle(.primary)

            Spacer(minLength: 8)

            if isCapturing {
                Button(action: onTriggerCapture) {
                    Text(l10n.strings.controllerPressKeyEscPrompt)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(Color.accentColor)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .fill(Color.accentColor.opacity(0.14))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(
                                    Color.accentColor.opacity(pulseOn ? 0.95 : 0.35),
                                    lineWidth: 1.5
                                )
                        )
                }
                .buttonStyle(.plain)
            } else {
                HStack(spacing: 6) {
                    if showGamepadBadge && binding.gamepadDisplayName != "—" {
                        Button(action: onTriggerCapture) {
                            HStack(spacing: 4) {
                                Image(systemName: "gamecontroller.fill")
                                    .font(.system(size: 10))
                                Text(binding.gamepadDisplayName)
                                    .font(.system(size: 11, weight: .medium))
                            }
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(
                                Capsule().fill(Color.secondary.opacity(0.12))
                            )
                        }
                        .buttonStyle(.plain)
                        .help(l10n.strings.controllerRebindGamepadOrKeyHelp)
                    }

                    Button(action: onTriggerCapture) {
                        Text(binding.keyDisplayName)
                            .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.primary)
                            .frame(minWidth: 34)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .fill(Color(nsColor: .controlColor))
                                    .shadow(color: .black.opacity(0.12), radius: 1, y: 1)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(
                                        isHovered ? Color.accentColor.opacity(0.7) : Color.primary.opacity(0.18),
                                        lineWidth: 0.85
                                    )
                            )
                    }
                    .buttonStyle(.plain)
                    .help(l10n.strings.controllerClickToRebindHelp)
                }
            }
        }
        .contentShape(Rectangle())
        .onHover { hovering in
            isHovered = hovering
            onHoverChanged(hovering)
        }
    }

    @ViewBuilder
    private var controlBadge: some View {
        let color = ControlVisualMeta.accentColor(for: binding.controlID)
        if let symbol = ControlVisualMeta.symbolName(for: binding.controlID) {
            Image(systemName: symbol)
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(.secondary)
                .frame(width: 24, height: 22)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(Color.secondary.opacity(0.14))
                )
        } else {
            let short = ControlVisualMeta.shortLabel(for: binding.controlID)
            let isFace = ["A", "B", "X", "Y"].contains(short)
            Text(short)
                .font(.system(size: short.count > 2 ? 8.5 : 11, weight: .bold, design: .rounded))
                .foregroundStyle(isFace ? .white : .primary)
                .frame(minWidth: 24, minHeight: 22)
                .padding(.horizontal, short.count > 2 ? 5 : 0)
                .background(
                    RoundedRectangle(cornerRadius: isFace ? 11 : 6, style: .continuous)
                        .fill(isFace ? color : Color.secondary.opacity(0.16))
                )
        }
    }
}

struct ControllerSettingsView: View {
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject private var l10n = LocalizationStore.shared

    @StateObject private var capture = ControlCaptureCoordinator()
    @ViewState private var hoveredControlID: String?

    private var bindingsByID: [String: FujiControlBinding] {
        Dictionary(uniqueKeysWithValues: settingsStore.controlBindings.map { ($0.controlID, $0) })
    }

    private var highlightedControlID: String? {
        capture.capturingControlID ?? hoveredControlID
    }

    var body: some View {
        VStack(spacing: 0) {
            // Interactive 3DS Schematic + Controller Status Bar
            VStack(spacing: 10) {
                ThreeDSDiagramView(
                    bindingsByID: bindingsByID,
                    highlightedControlID: highlightedControlID,
                    capturingControlID: capture.capturingControlID,
                    preferGamepad: settingsStore.preferGamepadInput,
                    hasConnectedGamepad: settingsStore.hasConnectedGamepad
                ) { controlID in
                    toggleCapture(for: controlID)
                }

                statusStrip
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)
            .padding(.bottom, 10)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.32))

            Divider()

            // Scrollable Grouped Control Sections
            Form {
                Section(l10n.strings.controllerFeaturesSection) {
                    Toggle(l10n.strings.controllerMotionTitle, isOn: $settingsStore.enableControllerMotion)
                    Toggle(l10n.strings.controllerTouchpadTitle, isOn: $settingsStore.enableDualSenseTouchpad)
                    HStack {
                        Toggle(l10n.strings.controllerHapticsTitle, isOn: $settingsStore.enableControllerHaptics)
                        Spacer()
                        Button(l10n.strings.controllerTestHaptics) {
                            settingsStore.testGamepadHaptics()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(
                            !settingsStore.enableControllerHaptics ||
                            !settingsStore.connectedGamepadSupportsHaptics
                        )
                    }
                }

                ForEach(ControlGroupKind.allCases) { group in
                    Section(group.title(using: l10n)) {
                        ForEach(group.controlIDs, id: \.self) { cid in
                            if let binding = bindingsByID[cid] {
                                ControlBindingRow(
                                    binding: binding,
                                    showGamepadBadge: settingsStore.hasConnectedGamepad && settingsStore.preferGamepadInput,
                                    isCapturing: capture.capturingControlID == cid,
                                    pulseOn: capture.pulseOn,
                                    onHoverChanged: { hovering in
                                        if hovering {
                                            hoveredControlID = cid
                                        } else if hoveredControlID == cid {
                                            hoveredControlID = nil
                                        }
                                    },
                                    onTriggerCapture: {
                                        toggleCapture(for: cid)
                                    }
                                )
                            }
                        }
                    }
                }
            }
            .formStyle(.grouped)
        }
        .onAppear {
            settingsStore.refreshGamepadStatus()
        }
        .onDisappear {
            capture.stopCapture()
        }
    }

    private var statusStrip: some View {
        VStack(spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(settingsStore.hasConnectedGamepad ? Color.green : Color.secondary.opacity(0.45))
                    .frame(width: 8, height: 8)

                Text(
                    settingsStore.hasConnectedGamepad
                        ? (settingsStore.connectedGamepadName ?? l10n.strings.controllerGamepadDetectedFallback)
                        : l10n.strings.controllerNoGamepad
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(settingsStore.hasConnectedGamepad ? .primary : .secondary)
                .lineLimit(1)

                if settingsStore.hasConnectedGamepad {
                    Text(
                        settingsStore.connectedGamepadIsNative
                            ? l10n.strings.controllerBackendNativeBadge
                            : l10n.strings.controllerBackendSDLBadge
                    )
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(settingsStore.connectedGamepadIsNative ? Color.accentColor : .secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(
                            (settingsStore.connectedGamepadIsNative ? Color.accentColor : Color.secondary)
                                .opacity(0.14)
                        )
                    )

                    batteryBadge
                }

                Button {
                    settingsStore.refreshGamepadStatus()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.caption)
                }
                .buttonStyle(.borderless)
                .help(l10n.strings.controllerRefreshStatusHelp)

                Spacer(minLength: 8)

                Button(l10n.strings.reset) {
                    capture.stopCapture()
                    settingsStore.resetControlBindings()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            HStack {
                Toggle(l10n.strings.controllerAutoUseGamepad, isOn: $settingsStore.preferGamepadInput)
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .font(.caption)

                if settingsStore.hasConnectedGamepad && settingsStore.connectedGamepadIsNative {
                    Spacer(minLength: 8)
                    HStack(spacing: 4) {
                        if settingsStore.connectedGamepadSupportsMotion {
                            capabilityPill("Gyro")
                        }
                        if settingsStore.connectedGamepadSupportsTouchpad {
                            capabilityPill("Touchpad")
                        }
                        if settingsStore.connectedGamepadSupportsHaptics {
                            capabilityPill("Haptics")
                        }
                    }
                } else {
                    Spacer()
                }
            }
        }
    }

    private func capabilityPill(_ label: String) -> some View {
        Text(label)
            .font(.system(size: 9.5, weight: .medium))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 6)
            .padding(.vertical, 1.5)
            .background(Capsule().fill(Color.secondary.opacity(0.12)))
    }

    private var batteryBadge: some View {
        let level = settingsStore.connectedGamepadBatteryLevel
        let state = settingsStore.connectedGamepadBatteryState
        guard level >= 0 else { return AnyView(EmptyView()) }
        let percent = Int((level * 100.0).rounded())
        let symbol: String
        let color: Color
        if state == 1 {
            symbol = "battery.100.bolt"
            color = .green
        } else if state == 2 {
            symbol = "battery.100"
            color = .green
        } else if percent >= 75 {
            symbol = "battery.100"
            color = .secondary
        } else if percent >= 50 {
            symbol = "battery.75"
            color = .secondary
        } else if percent >= 25 {
            symbol = "battery.50"
            color = .orange
        } else {
            symbol = "battery.25"
            color = .red
        }
        let helpText: String
        if state == 1 {
            helpText = "\(percent)% · \(l10n.strings.controllerBatteryCharging)"
        } else if state == 2 {
            helpText = "\(percent)% · \(l10n.strings.controllerBatteryFull)"
        } else {
            helpText = "\(percent)%"
        }
        return AnyView(
            HStack(spacing: 3) {
                Image(systemName: symbol)
                    .font(.system(size: 10))
                    .foregroundStyle(color)
                Text("\(percent)%")
                    .font(.system(size: 10, weight: .medium).monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .help(helpText)
        )
    }

    private func toggleCapture(for controlID: String) {
        if capture.capturingControlID == controlID {
            capture.stopCapture()
        } else {
            capture.startCapture(for: controlID, settingsStore: settingsStore)
        }
    }
}
