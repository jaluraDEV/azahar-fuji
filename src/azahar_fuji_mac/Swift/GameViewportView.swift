// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private struct ScreenLayoutQuickMenu: View {
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject private var l10n = LocalizationStore.shared

    var body: some View {
        Menu {
            ForEach(SettingsStore.layoutChoices) { choice in
                Button {
                    settingsStore.layoutOption = choice.id
                } label: {
                    if settingsStore.layoutOption == choice.id {
                        Label(choice.title(using: l10n), systemImage: "checkmark")
                    } else {
                        Text(choice.title(using: l10n))
                    }
                }
            }

            Divider()

            Toggle(l10n.strings.settingsSwapScreens, isOn: $settingsStore.swapScreen)
        } label: {
            Label(l10n.strings.settingsScreenLayout, systemImage: "rectangle.split.1x2")
        }
    }
}

struct GameViewportView: View {
    let game: FujiGameMetadata
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject private var l10n = LocalizationStore.shared

    @Environment(\.openSettings) private var openSettings

    private var shouldShowHud: Bool {
        gameSession.hudVisible || gameSession.isPaused
    }

    var body: some View {
        ZStack {
            Color.black
                .ignoresSafeArea()

            MetalGameRepresentable(game: game, gameSession: gameSession)
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let toastState = gameSession.screenshotToast {
                VStack {
                    screenshotToast(message: toastState.message(using: l10n))
                        .padding(.top, 16)
                    Spacer()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
            }

            VStack {
                Spacer()
                floatingLiquidGlassHUD
                    .padding(.bottom, 18)
            }
            .opacity(shouldShowHud ? 1.0 : 0.0)
            .offset(y: shouldShowHud ? 0 : 8)
            .allowsHitTesting(shouldShowHud)
            .animation(.easeInOut(duration: 0.22), value: shouldShowHud)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .navigationTitle(game.title)
        .navigationSubtitle(
            gameSession.windowSubtitle(
                apiLabel: settingsStore.graphicsAPILabel,
                pausedLabel: l10n.strings.viewportPausedStatus
            )
        )
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button {
                    gameSession.stopGame()
                } label: {
                    Label(l10n.strings.viewportStop, systemImage: "stop.fill")
                }
                .help(l10n.strings.viewportStopReturnHelp)

                Button {
                    gameSession.togglePause()
                } label: {
                    Label(
                        gameSession.isPaused ? l10n.strings.menuResume : l10n.strings.menuPause,
                        systemImage: gameSession.isPaused ? "play.fill" : "pause.fill"
                    )
                }
                .help(gameSession.isPaused ? l10n.strings.viewportResumeHotkeyHelp : l10n.strings.viewportPauseHotkeyHelp)
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Section(l10n.strings.menuSaveState) {
                        ForEach(1...5, id: \.self) { slot in
                            Button(gameSession.saveStateLabel(slot: slot, l10n: l10n)) {
                                gameSession.saveState(slot: slot)
                            }
                        }
                    }
                    Divider()
                    Section(l10n.strings.menuLoadState) {
                        ForEach(1...5, id: \.self) { slot in
                            Button(gameSession.saveStateLabel(slot: slot, l10n: l10n)) {
                                gameSession.loadState(slot: slot)
                            }
                            .disabled(!gameSession.hasSaveState(slot: slot))
                        }
                    }
                } label: {
                    Label(l10n.strings.toolbarSaveStates, systemImage: "bookmark")
                }
                .help("\(l10n.strings.menuSaveState) (⌘S) / \(l10n.strings.menuLoadState) (⌘L)")

                ScreenLayoutQuickMenu(settingsStore: settingsStore)
                    .help(l10n.strings.viewportSwitchLayoutHelp)

                Button {
                    gameSession.captureScreenshot()
                } label: {
                    Label(l10n.strings.viewportScreenshot, systemImage: "camera")
                }
                .disabled(gameSession.isCapturingScreenshot || gameSession.isPaused)
                .help(l10n.strings.viewportSaveScreenshotHelp)

                Button {
                    openSettings()
                } label: {
                    Label(l10n.strings.settings, systemImage: "gearshape")
                }
                .help(l10n.strings.toolbarSettingsHelp)
            }
        }
        .sheet(
            item: $gameSession.activeAppletSheet,
            onDismiss: {
                gameSession.restoreViewportFocus()
            }
        ) { sheet in
            switch sheet {
            case .keyboard(let request):
                SoftwareKeyboardSheet(
                    request: request,
                    validateInputCode: { text in
                        gameSession.validateKeyboardInputCode(text, requestId: request.requestId)
                    },
                    onSubmit: { text, button in
                        gameSession.submitKeyboard(
                            requestId: request.requestId,
                            text: text,
                            button: button
                        )
                    }
                )
            case .keyboardError(let request):
                SoftwareKeyboardErrorSheet(request: request) {
                    gameSession.dismissKeyboardError(requestId: request.requestId)
                }
            case .miiSelector(let request):
                MiiSelectorSheet(request: request) { cancelled, selectedIndex in
                    gameSession.submitMiiSelector(
                        requestId: request.requestId,
                        cancelled: cancelled,
                        selectedIndex: selectedIndex
                    )
                }
            }
        }
    }

    private func screenshotToast(message: String) -> some View {
        Button {
            if let url = gameSession.lastScreenshotURL {
                NSWorkspace.shared.activateFileViewerSelecting([url])
            }
        } label: {
            HStack(spacing: 8) {
                let isSuccessState: Bool = {
                    if let t = gameSession.screenshotToast {
                        switch t {
                        case .saveStateSaved, .saveStateLoaded: return true
                        default: return false
                        }
                    }
                    return false
                }()
                Image(
                    systemName: gameSession.lastScreenshotURL != nil
                        ? "camera.fill"
                        : (isSuccessState ? "bookmark.fill" : "exclamationmark.triangle.fill")
                )
                .foregroundStyle(
                    (gameSession.lastScreenshotURL != nil || isSuccessState)
                        ? Color.accentColor
                        : Color.orange
                )
                Text(message)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                if gameSession.lastScreenshotURL != nil {
                    Text(l10n.strings.revealInFinder)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.accentColor)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .modifier(LiquidGlassCapsuleModifier())
            .shadow(color: .black.opacity(0.28), radius: 10, y: 4)
        }
        .buttonStyle(.plain)
    }

    private var floatingLiquidGlassHUD: some View {
        HStack(spacing: 12) {
            HStack(spacing: 7) {
                Circle()
                    .fill(gameSession.isPaused ? Color.orange : Color.green)
                    .frame(width: 7, height: 7)

                Text(
                    gameSession.isPaused
                        ? "\(l10n.strings.viewportPausedStatus) · \(settingsStore.graphicsAPILabel)"
                        : "\(gameSession.fpsText) · \(gameSession.speedText) · \(settingsStore.graphicsAPILabel)"
                )
                .font(.caption.monospacedDigit().weight(.medium))
                .foregroundStyle(.primary)
            }

            Divider()
                .frame(height: 14)

            Button {
                gameSession.togglePause()
            } label: {
                Image(systemName: gameSession.isPaused ? "play.fill" : "pause.fill")
                    .font(.system(size: 12, weight: .semibold))
            }
            .buttonStyle(.plain)
            .help(gameSession.isPaused ? l10n.strings.viewportResumeHotkeyHelp : l10n.strings.viewportPauseHotkeyHelp)

            ScreenLayoutQuickMenu(settingsStore: settingsStore)
                .labelStyle(.iconOnly)
                .menuStyle(.borderlessButton)
                .frame(width: 24)
                .help(l10n.strings.viewportSwitchLayoutHelp)

            Button {
                gameSession.stopGame()
            } label: {
                Image(systemName: "stop.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.red)
            }
            .buttonStyle(.plain)
            .help(l10n.strings.viewportStopHelp)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
        .modifier(LiquidGlassCapsuleModifier())
        .shadow(color: .black.opacity(0.32), radius: 12, y: 4)
        .onHover { hovering in
            gameSession.setHudHovered(hovering)
        }
    }
}
