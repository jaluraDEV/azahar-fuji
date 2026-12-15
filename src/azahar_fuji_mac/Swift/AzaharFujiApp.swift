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
        .alert(
            "Emulationsfehler",
            isPresented: Binding(
                get: { gameSession.lastErrorMessage != nil },
                set: { if !$0 { gameSession.lastErrorMessage = nil } }
            )
        ) {
            Button("OK", role: .cancel) {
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
                Button("ROM öffnen…") {
                    libraryStore.promptOpenROM { game in
                        gameSession.launchGame(game)
                    }
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button("ROM-Ordner hinzufügen…") {
                    libraryStore.promptAddFolder()
                }
                .keyboardShortcut("o", modifiers: [.command, .shift])

                Divider()

                Button("Bibliothek aktualisieren") {
                    libraryStore.refresh()
                }
                .keyboardShortcut("r", modifiers: [.command])
                .disabled(libraryStore.isScanning || gameSession.isPlaying)
            }

            CommandMenu("Emulation") {
                Button(gameSession.isPaused ? "Fortsetzen" : "Pausieren") {
                    gameSession.togglePause()
                }
                .keyboardShortcut("p", modifiers: [.command])
                .disabled(!gameSession.isPlaying)

                Button("Emulation stoppen") {
                    gameSession.stopGame()
                }
                .keyboardShortcut(".", modifiers: [.command])
                .disabled(!gameSession.isPlaying)

                Button("Screenshot aufnehmen") {
                    gameSession.captureScreenshot()
                }
                .disabled(!gameSession.isPlaying || gameSession.isPaused || gameSession.isCapturingScreenshot)

                Divider()

                Toggle("SDL2-Gamepad bevorzugen", isOn: $settingsStore.preferGamepadInput)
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
