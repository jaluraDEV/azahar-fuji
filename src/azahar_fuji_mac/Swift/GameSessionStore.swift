// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import Combine
import QuartzCore
import SwiftUI

final class MainWindowDelegateProxy: NSObject, NSWindowDelegate {
    nonisolated(unsafe) weak var originalDelegate: (any NSWindowDelegate)?
    weak var sessionStore: GameSessionStore?

    override func responds(to aSelector: Selector!) -> Bool {
        if super.responds(to: aSelector) {
            return true
        }
        return originalDelegate?.responds(to: aSelector) ?? false
    }

    override func forwardingTarget(for aSelector: Selector!) -> Any? {
        if super.responds(to: aSelector) {
            return self
        }
        return originalDelegate
    }

    @MainActor
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if let sessionStore, sessionStore.isPlaying {
            sessionStore.stopGame()
        }
        return originalDelegate?.windowShouldClose?(sender) ?? true
    }

    @MainActor
    func windowWillClose(_ notification: Notification) {
        if let sessionStore, sessionStore.isPlaying {
            sessionStore.stopGame()
        }
        originalDelegate?.windowWillClose?(notification)
    }
}

/// Central session coordinator for integrated single-window gameplay, live performance HUD,
/// screenshot capture, and crash-free synchronous teardown on stop/close/quit.
@MainActor
final class GameSessionStore: ObservableObject {
    @Published var activeGame: FujiGameMetadata?
    @Published var isPaused: Bool = false
    @Published var fpsText: String = "0 FPS"
    @Published var speedText: String = "100 %"
    @Published var hudVisible: Bool = true
    @Published var lastErrorMessage: String?
    @Published var screenshotToastMessage: String?
    @Published private(set) var lastScreenshotURL: URL?
    @Published private(set) var isCapturingScreenshot: Bool = false

    private var startedGamePath: String?
    private var statsTimer: Timer?
    private var hudFadeTimer: Timer?
    private var toastTimer: Timer?
    private var stopObserver: NSObjectProtocol?
    private var isHudHovered: Bool = false

    private weak var mainWindow: NSWindow?
    private var windowDelegateProxy: MainWindowDelegateProxy?

    var isPlaying: Bool {
        activeGame != nil
    }

    func windowSubtitle(apiLabel: String) -> String {
        guard isPlaying else { return "" }
        if isPaused {
            return "Pausiert · \(apiLabel)"
        }
        return "\(fpsText) · \(speedText) · \(apiLabel)"
    }

    func attachMainWindow(_ window: NSWindow) {
        if mainWindow !== window {
            mainWindow = window
        }

        if let currentProxy = windowDelegateProxy, window.delegate === currentProxy {
            return
        }

        let proxy = windowDelegateProxy ?? MainWindowDelegateProxy()
        proxy.sessionStore = self
        if let existing = window.delegate, !(existing is MainWindowDelegateProxy) {
            proxy.originalDelegate = existing
        }
        windowDelegateProxy = proxy
        window.delegate = proxy
    }

    func launchGame(_ game: FujiGameMetadata) {
        if activeGame != nil || FujiCoreController.shared().isRunning() {
            stopGame()
        }

        startedGamePath = nil
        isPaused = false
        fpsText = "0 FPS"
        speedText = "100 %"
        hudVisible = true
        isHudHovered = false
        screenshotToastMessage = nil
        lastScreenshotURL = nil
        isCapturingScreenshot = false
        activeGame = game
    }

    func startEngineIfNeeded(
        for game: FujiGameMetadata,
        metalLayer: CAMetalLayer,
        pixelWidth: UInt32,
        pixelHeight: UInt32,
        backingScale: Float,
        hostView: FujiMetalNSView
    ) {
        guard activeGame?.path == game.path else { return }
        guard startedGamePath != game.path else { return }
        guard pixelWidth >= 2, pixelHeight >= 2 else { return }

        startedGamePath = game.path
        metalLayer.contentsScale = CGFloat(backingScale)
        metalLayer.drawableSize = CGSize(width: CGFloat(pixelWidth), height: CGFloat(pixelHeight))

        do {
            try FujiCoreController.shared().startGame(
                atPath: game.path,
                metalLayer: metalLayer,
                pixelWidth: pixelWidth,
                pixelHeight: pixelHeight,
                backingScale: backingScale
            )
        } catch {
            lastErrorMessage = error.localizedDescription
            stopGame()
            return
        }

        DispatchQueue.main.async { [weak hostView] in
            guard let hostView, let window = hostView.window, window.attachedSheet == nil else {
                return
            }
            window.makeFirstResponder(hostView)
        }

        observeCoreStopNotification()
        startPerfStatsTimer()
        scheduleHudFadeOut()
    }

    func togglePause() {
        guard isPlaying else { return }
        isPaused.toggle()
        FujiCoreController.shared().setPaused(isPaused)

        if isPaused {
            hudFadeTimer?.invalidate()
            hudFadeTimer = nil
            withAnimation(.easeOut(duration: 0.2)) {
                hudVisible = true
            }
        } else {
            notifyMouseActivity()
        }
    }

    func stopGame() {
        statsTimer?.invalidate()
        statsTimer = nil
        hudFadeTimer?.invalidate()
        hudFadeTimer = nil
        toastTimer?.invalidate()
        toastTimer = nil

        if let observer = stopObserver {
            NotificationCenter.default.removeObserver(observer)
            stopObserver = nil
        }

        // Detach CAMetalLayer and join `emu_thread` synchronously before unmounting the viewport.
        FujiCoreController.shared().stopGameSync()

        startedGamePath = nil
        activeGame = nil
        isPaused = false
        fpsText = "0 FPS"
        speedText = "100 %"
        hudVisible = true
        isHudHovered = false
        screenshotToastMessage = nil
        lastScreenshotURL = nil
        isCapturingScreenshot = false
    }

    func notifyMouseActivity() {
        guard isPlaying else { return }
        if !hudVisible {
            withAnimation(.easeOut(duration: 0.18)) {
                hudVisible = true
            }
        }
        scheduleHudFadeOut()
    }

    func setHudHovered(_ hovered: Bool) {
        isHudHovered = hovered
        if hovered {
            hudFadeTimer?.invalidate()
            hudFadeTimer = nil
            if !hudVisible {
                withAnimation(.easeOut(duration: 0.18)) {
                    hudVisible = true
                }
            }
        } else {
            scheduleHudFadeOut()
        }
    }

    func captureScreenshot() {
        guard isPlaying, !isCapturingScreenshot else { return }
        if isPaused {
            showToast("Für Screenshot bitte Emulation fortsetzen", url: nil)
            return
        }

        guard let destinationURL = makeScreenshotDestinationURL() else {
            showToast("Screenshot-Ordner konnte nicht erstellt werden", url: nil)
            return
        }

        isCapturingScreenshot = true
        FujiCoreController.shared().captureScreenshot(to: destinationURL) { [weak self] success, errorMessage in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isCapturingScreenshot = false
                guard self.isPlaying else { return }
                if success {
                    self.showToast(
                        "Screenshot gespeichert: \(destinationURL.lastPathComponent)",
                        url: destinationURL
                    )
                } else {
                    self.showToast(
                        errorMessage ?? "Screenshot konnte nicht erstellt werden",
                        url: nil
                    )
                }
            }
        }
    }

    private func scheduleHudFadeOut() {
        hudFadeTimer?.invalidate()
        hudFadeTimer = nil
        guard isPlaying, !isPaused, !isHudHovered else { return }

        hudFadeTimer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.isPlaying, !self.isPaused, !self.isHudHovered else {
                    return
                }
                withAnimation(.easeInOut(duration: 0.25)) {
                    self.hudVisible = false
                }
            }
        }
    }

    private func showToast(_ message: String, url: URL?) {
        toastTimer?.invalidate()
        lastScreenshotURL = url
        withAnimation(.easeOut(duration: 0.2)) {
            screenshotToastMessage = message
        }
        toastTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                withAnimation(.easeInOut(duration: 0.25)) {
                    self.screenshotToastMessage = nil
                }
            }
        }
    }

    private func makeScreenshotDestinationURL() -> URL? {
        let fm = FileManager.default
        let baseFolder: URL
        if let picturesDir = fm.urls(for: .picturesDirectory, in: .userDomainMask).first {
            baseFolder = picturesDir.appendingPathComponent("Azahar Fuji", isDirectory: true)
        } else if let desktopDir = fm.urls(for: .desktopDirectory, in: .userDomainMask).first {
            baseFolder = desktopDir
        } else {
            return nil
        }

        do {
            try fm.createDirectory(at: baseFolder, withIntermediateDirectories: true)
        } catch {
            return nil
        }

        let rawTitle = activeGame?.title ?? "Azahar Fuji"
        let invalidChars = CharacterSet(charactersIn: "/:\\?%*|\"<>")
        let cleanTitle = rawTitle
            .components(separatedBy: invalidChars)
            .joined(separator: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let titlePrefix = cleanTitle.isEmpty ? "Azahar Fuji" : cleanTitle

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH-mm-ss"
        let stamp = formatter.string(from: Date())

        var candidate = baseFolder.appendingPathComponent("\(titlePrefix) \(stamp).png")
        var suffix = 1
        while fm.fileExists(atPath: candidate.path) {
            candidate = baseFolder.appendingPathComponent("\(titlePrefix) \(stamp)-\(suffix).png")
            suffix += 1
        }
        return candidate
    }

    private func observeCoreStopNotification() {
        if let observer = stopObserver {
            NotificationCenter.default.removeObserver(observer)
        }
        stopObserver = NotificationCenter.default.addObserver(
            forName: .FujiEmulationDidStop,
            object: nil,
            queue: .main
        ) { [weak self] notification in
            let errorText = notification.userInfo?["error"] as? String
            Task { @MainActor [weak self] in
                guard let self else { return }
                if let errorText, !errorText.isEmpty {
                    self.lastErrorMessage = errorText
                }
                self.stopGame()
            }
        }
    }

    private func startPerfStatsTimer() {
        statsTimer?.invalidate()
        statsTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshStats()
            }
        }
    }

    private func refreshStats() {
        let core = FujiCoreController.shared()
        guard isPlaying, core.isRunning() else { return }
        core.pollPerfStats()
        let fps = core.currentFPS()
        let speed = core.currentEmulationSpeed()
        if fps > 0.1 || speed > 0.1 {
            fpsText = String(format: "%.0f FPS", fps)
            speedText = String(format: "%.0f %%", speed)
        }
    }
}
