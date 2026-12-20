// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private final class WindowAccessorNSView: NSView {
    var onResolveWindow: ((NSWindow) -> Void)?

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard let window else { return }
        onResolveWindow?(window)
        DispatchQueue.main.async { [weak self] in
            guard let self, let currentWindow = self.window else { return }
            self.onResolveWindow?(currentWindow)
        }
    }
}

private struct MainWindowAccessor: NSViewRepresentable {
    @ObservedObject var gameSession: GameSessionStore

    func makeNSView(context: Context) -> WindowAccessorNSView {
        let view = WindowAccessorNSView(frame: .zero)
        view.onResolveWindow = { window in
            gameSession.attachMainWindow(window)
        }
        return view
    }

    func updateNSView(_ nsView: WindowAccessorNSView, context: Context) {
        nsView.onResolveWindow = { window in
            gameSession.attachMainWindow(window)
        }
        if let window = nsView.window {
            gameSession.attachMainWindow(window)
        }
    }
}

private struct MainContentView: View {
    @ObservedObject var libraryStore: LibraryStore
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject private var l10n = LocalizationStore.shared
    let appDelegate: FujiAppDelegate

    var body: some View {
        Group {
            if let activeGame = gameSession.activeGame {
                NavigationStack {
                    GameViewportView(
                        game: activeGame,
                        gameSession: gameSession,
                        settingsStore: settingsStore
                    )
                }
            } else {
                LibraryView(
                    libraryStore: libraryStore,
                    gameSession: gameSession,
                    settingsStore: settingsStore
                )
            }
        }
        .background(MainWindowAccessor(gameSession: gameSession))
        .onAppear {
            appDelegate.gameSession = gameSession
        }
        .onChange(of: gameSession.isPlaying) { _, isPlaying in
            if !isPlaying {
                settingsStore.reloadSystemProfile()
            }
        }
        .alert(
            l10n.strings.alertEmulationErrorTitle,
            isPresented: Binding(
                get: { gameSession.lastErrorMessage != nil },
                set: { if !$0 { gameSession.lastErrorMessage = nil } }
            )
        ) {
            Button(l10n.strings.ok, role: .cancel) {
                gameSession.lastErrorMessage = nil
            }
        } message: {
            Text(gameSession.lastErrorMessage ?? "")
        }
    }
}

@main
struct AzaharFujiApp: App {
    @NSApplicationDelegateAdaptor(FujiAppDelegate.self) private var appDelegate
    @StateObject private var localization = LocalizationStore.shared
    @StateObject private var settingsStore = SettingsStore()
    @StateObject private var libraryStore = LibraryStore()
    @StateObject private var gameSession = GameSessionStore()

    var body: some Scene {
        WindowGroup("Azahar Fuji") {
            MainContentView(
                libraryStore: libraryStore,
                gameSession: gameSession,
                settingsStore: settingsStore,
                appDelegate: appDelegate
            )
            .frame(minWidth: 740, minHeight: 500)
        }
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button(localization.strings.menuOpenROM) {
                    libraryStore.promptOpenROM { game in
                        gameSession.launchGame(game)
                    }
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button(localization.strings.menuInstallCIA) {
                    libraryStore.promptInstallCIA()
                }
                .keyboardShortcut("i", modifiers: [.command, .shift])
                .disabled(gameSession.isPlaying || libraryStore.isInstallingCIA)

                Button(localization.strings.menuAddROMFolder) {
                    libraryStore.promptAddFolder()
                }
                .keyboardShortcut("o", modifiers: [.command, .shift])

                Divider()

                Button(localization.strings.menuRefreshLibrary) {
                    libraryStore.refresh()
                }
                .keyboardShortcut("r", modifiers: [.command])
                .disabled(libraryStore.isScanning || gameSession.isPlaying)
            }

            CommandMenu(localization.strings.menuEmulation) {
                Button(gameSession.isPaused ? localization.strings.menuResume : localization.strings.menuPause) {
                    gameSession.togglePause()
                }
                .keyboardShortcut("p", modifiers: [.command])
                .disabled(!gameSession.isPlaying)

                Button(localization.strings.menuStopEmulation) {
                    gameSession.stopGame()
                }
                .keyboardShortcut(".", modifiers: [.command])
                .disabled(!gameSession.isPlaying)

                Button(localization.strings.menuTakeScreenshot) {
                    gameSession.captureScreenshot()
                }
                .disabled(!gameSession.isPlaying || gameSession.isPaused || gameSession.isCapturingScreenshot)

                Divider()

                Toggle(localization.strings.menuPreferGamepad, isOn: $settingsStore.preferGamepadInput)
                    .keyboardShortcut("g", modifiers: [.command, .shift])
            }
        }

        Settings {
            SettingsView(
                settingsStore: settingsStore,
                libraryStore: libraryStore,
                gameSession: gameSession
            )
        }
        .windowResizability(.contentSize)
    }
}

@MainActor
final class FujiAppDelegate: NSObject, NSApplicationDelegate {
    weak var gameSession: GameSessionStore?

    func applicationDidFinishLaunching(_ notification: Notification) {
        FujiCoreController.shared().initializeCore()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        gameSession?.stopGame()
        FujiCoreController.shared().stopGameSync()
        return .terminateNow
    }

    func applicationWillTerminate(_ notification: Notification) {
        FujiCoreController.shared().shutdownApp()
    }
}
