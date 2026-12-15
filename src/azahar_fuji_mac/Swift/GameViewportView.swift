// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private struct ScreenLayoutQuickMenu: View {
    @ObservedObject var settingsStore: SettingsStore

    var body: some View {
        Menu {
            ForEach(SettingsStore.layoutChoices) { choice in
                Button {
                    settingsStore.layoutOption = choice.id
                } label: {
                    if settingsStore.layoutOption == choice.id {
                        Label(choice.title, systemImage: "checkmark")
                    } else {
                        Text(choice.title)
                    }
                }
            }

            Divider()

            Toggle("Bildschirme tauschen", isOn: $settingsStore.swapScreen)
        } label: {
            Label("Screen-Layout", systemImage: "rectangle.split.1x2")
        }
    }
}

struct GameViewportView: View {
    let game: FujiGameMetadata
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject var settingsStore: SettingsStore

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

            if let toastMessage = gameSession.screenshotToastMessage {
                VStack {
                    screenshotToast(message: toastMessage)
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
        .navigationSubtitle(gameSession.windowSubtitle(apiLabel: settingsStore.graphicsAPILabel))
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button {
                    gameSession.stopGame()
                } label: {
                    Label("Stopp", systemImage: "stop.fill")
                }
                .help("Emulation stoppen und zur Bibliothek zurückkehren (⌘.)")

                Button {
                    gameSession.togglePause()
                } label: {
                    Label(
                        gameSession.isPaused ? "Fortsetzen" : "Pausieren",
                        systemImage: gameSession.isPaused ? "play.fill" : "pause.fill"
                    )
                }
                .help(gameSession.isPaused ? "Fortsetzen (⌘P)" : "Pausieren (⌘P)")
            }

            ToolbarItemGroup(placement: .primaryAction) {
                ScreenLayoutQuickMenu(settingsStore: settingsStore)
                    .help("Screen-Layout wechseln")

                Button {
                    gameSession.captureScreenshot()
                } label: {
                    Label("Screenshot", systemImage: "camera")
                }
                .disabled(gameSession.isCapturingScreenshot || gameSession.isPaused)
                .help("Screenshot speichern")

                Button {
                    openSettings()
                } label: {
                    Label("Einstellungen", systemImage: "gearshape")
                }
                .help("Einstellungen öffnen (⌘,)")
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
                    validateInput: { text in
                        gameSession.validateKeyboardInput(text, requestId: request.requestId)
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
                Image(systemName: gameSession.lastScreenshotURL != nil ? "camera.fill" : "exclamationmark.triangle.fill")
                    .foregroundStyle(gameSession.lastScreenshotURL != nil ? Color.accentColor : Color.orange)
                Text(message)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                if gameSession.lastScreenshotURL != nil {
                    Text("Im Finder zeigen")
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
                        ? "Pausiert · \(settingsStore.graphicsAPILabel)"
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
            .help(gameSession.isPaused ? "Fortsetzen (⌘P)" : "Pausieren (⌘P)")

            ScreenLayoutQuickMenu(settingsStore: settingsStore)
                .labelStyle(.iconOnly)
                .menuStyle(.borderlessButton)
                .frame(width: 24)
                .help("Screen-Layout wechseln")

            Button {
                gameSession.stopGame()
            } label: {
                Image(systemName: "stop.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.red)
            }
            .buttonStyle(.plain)
            .help("Emulation stoppen (⌘.)")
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
