// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import Combine
import QuartzCore
import SwiftUI

extension FujiKeyboardRequest: @unchecked Sendable {}
extension FujiKeyboardErrorRequest: @unchecked Sendable {}
extension FujiMiiEntry: @unchecked Sendable {}
extension FujiMiiSelectorRequest: @unchecked Sendable {}

enum ActiveAppletSheet: Identifiable {
    case keyboard(FujiKeyboardRequest)
    case keyboardError(FujiKeyboardErrorRequest)
    case miiSelector(FujiMiiSelectorRequest)

    var id: String {
        switch self {
        case .keyboard(let request):
            return "keyboard-\(request.requestId)"
        case .keyboardError(let request):
            return "keyboardError-\(request.requestId)"
        case .miiSelector(let request):
            return "miiSelector-\(request.requestId)"
        }
    }
}

enum ScreenshotToastState {
    case paused
    case folderCreationFailed
    case saved(filename: String, url: URL)
    case captureFailed(NSError?)
    case saveStateSaved(slot: Int)
    case saveStateLoaded(slot: Int)
    case saveStateFailed(missing: Bool)
    case saveStateBuildMismatch(build: String)

    @MainActor
    func message(using l10n: LocalizationStore) -> String {
        switch self {
        case .paused:
            return l10n.strings.screenshotPausedToast
        case .folderCreationFailed:
            return l10n.strings.screenshotFolderErrorToast
        case .saved(let filename, _):
            return "\(l10n.strings.screenshotSavedPrefix): \(filename)"
        case .captureFailed(let error):
            return l10n.screenshotErrorMessage(
                for: error ?? NSError(domain: FujiScreenshotErrorDomain, code: 0)
            )
        case .saveStateSaved(let slot):
            return "\(l10n.strings.saveStateSavedPrefix): \(l10n.strings.saveStateSlotPrefix) \(slot)"
        case .saveStateLoaded(let slot):
            return "\(l10n.strings.saveStateLoadedPrefix): \(l10n.strings.saveStateSlotPrefix) \(slot)"
        case .saveStateFailed(let missing):
            return missing ? l10n.strings.saveStateNotFoundToast : l10n.strings.saveStateFailedToast
        case .saveStateBuildMismatch(let build):
            let base = l10n.strings.saveStateBuildMismatchToast
            return build.isEmpty ? base : "\(base) (\(build))"
        }
    }

    var fileURL: URL? {
        if case .saved(_, let url) = self {
            return url
        }
        return nil
    }
}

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
    @Published var screenshotToast: ScreenshotToastState?
    @Published private(set) var lastScreenshotURL: URL?
    @Published private(set) var isCapturingScreenshot: Bool = false
    @Published private(set) var saveStateRevision: Int = 0
    private var didCheckAutoTest: Bool = false

    @Published var activeKeyboardRequest: FujiKeyboardRequest?
    @Published var activeKeyboardError: FujiKeyboardErrorRequest?
    @Published var activeMiiSelectorRequest: FujiMiiSelectorRequest?
    @Published var activeAppletSheet: ActiveAppletSheet?

    private var startedGamePath: String?
    private var statsTimer: Timer?
    private var hudFadeTimer: Timer?
    private var toastTimer: Timer?
    private var stopObserver: NSObjectProtocol?
    private var isHudHovered: Bool = false
    private var pendingSheetWorkItem: DispatchWorkItem?

    private weak var mainWindow: NSWindow?
    private weak var metalHostView: FujiMetalNSView?
    private var windowDelegateProxy: MainWindowDelegateProxy?

    init() {
        let core = FujiCoreController.shared()
        core.softwareKeyboardRequestHandler = { [weak self] request in
            Task { @MainActor [weak self] in
                self?.presentKeyboardRequest(request)
            }
        }
        core.softwareKeyboardErrorHandler = { [weak self] request in
            Task { @MainActor [weak self] in
                self?.presentKeyboardErrorRequest(request)
            }
        }
        core.miiSelectorRequestHandler = { [weak self] request in
            Task { @MainActor [weak self] in
                self?.presentMiiSelectorRequest(request)
            }
        }
    }

    var isPlaying: Bool {
        activeGame != nil
    }

    func windowSubtitle(apiLabel: String, pausedLabel: String) -> String {
        guard isPlaying else { return "" }
        if isPaused {
            return "\(pausedLabel) · \(apiLabel)"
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

    func registerMetalHostView(_ hostView: FujiMetalNSView) {
        if metalHostView !== hostView {
            metalHostView = hostView
        }
    }

    func restoreViewportFocus() {
        DispatchQueue.main.async { [weak self] in
            guard let self,
                  self.isPlaying,
                  let hostView = self.metalHostView,
                  let window = hostView.window,
                  window.attachedSheet == nil else {
                return
            }
            window.makeFirstResponder(hostView)
        }
    }

    func validateKeyboardInputCode(_ text: String, requestId: UInt64) -> FujiKeyboardValidationError {
        FujiCoreController.shared().validateSoftwareKeyboardInputCode(text, requestId: requestId)
    }

    func submitKeyboard(requestId: UInt64, text: String, button: UInt8) {
        clearAppletRequests(endAttachedSheet: false)
        FujiCoreController.shared().submitSoftwareKeyboardRequestId(requestId, text: text, button: button)
    }

    func dismissKeyboardError(requestId: UInt64) {
        clearAppletRequests(endAttachedSheet: false)
        FujiCoreController.shared().dismissSoftwareKeyboardErrorRequestId(requestId)
    }

    func submitMiiSelector(requestId: UInt64, cancelled: Bool, selectedIndex: Int) {
        clearAppletRequests(endAttachedSheet: false)
        FujiCoreController.shared().submitMiiSelectorRequestId(
            requestId,
            cancelled: cancelled,
            selectedIndex: selectedIndex
        )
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
        screenshotToast = nil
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

        registerMetalHostView(hostView)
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
        FujiCoreController.shared().autoTestDidStartGame()
    }

    func startAutoTestIfConfigured() {
        guard !didCheckAutoTest else { return }
        didCheckAutoTest = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            guard let self, !self.isPlaying else { return }
            guard let meta = FujiCoreController.shared().autoTestGameMetadata() else { return }
            self.launchGame(meta)
        }
    }

    func hasSaveState(slot: Int) -> Bool {
        _ = saveStateRevision
        guard let tid = activeGame?.titleID, tid != 0 else { return false }
        return FujiCoreController.shared().hasSaveState(inSlot: UInt32(slot), forTitleID: tid)
    }

    func saveStateLabel(slot: Int, l10n: LocalizationStore) -> String {
        _ = saveStateRevision
        let base = "\(l10n.strings.saveStateSlotPrefix) \(slot)"
        guard let tid = activeGame?.titleID, tid != 0 else { return base }
        if let ts = FujiCoreController.shared().saveStateTimestamp(inSlot: UInt32(slot), forTitleID: tid) {
            let fmt = DateFormatter()
            fmt.dateStyle = .short
            fmt.timeStyle = .short
            return "\(base) — \(fmt.string(from: ts))"
        }
        return "\(base) (\(l10n.strings.saveStateEmpty))"
    }

    func saveState(slot: Int) {
        guard isPlaying else { return }
        if FujiCoreController.shared().saveState(toSlot: UInt32(slot)) {
            showToast(.saveStateSaved(slot: slot))
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { [weak self] in
                self?.saveStateRevision += 1
            }
        } else {
            showToast(.saveStateFailed(missing: false))
        }
    }

    func loadState(slot: Int) {
        guard isPlaying else { return }
        guard hasSaveState(slot: slot) else {
            showToast(.saveStateFailed(missing: true))
            return
        }
        if let tid = activeGame?.titleID, tid != 0,
           let mismatchBuild = FujiCoreController.shared().saveStateBuildMismatch(
               inSlot: UInt32(slot), forTitleID: tid
           ) {
            showToast(.saveStateBuildMismatch(build: mismatchBuild))
            return
        }
        if FujiCoreController.shared().loadState(fromSlot: UInt32(slot)) {
            showToast(.saveStateLoaded(slot: slot))
        } else {
            showToast(.saveStateFailed(missing: false))
        }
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

        clearAppletRequests(endAttachedSheet: true)

        // Detach CAMetalLayer and join `emu_thread` synchronously before unmounting the viewport.
        FujiCoreController.shared().stopGameSync()

        startedGamePath = nil
        metalHostView = nil
        activeGame = nil
        isPaused = false
        fpsText = "0 FPS"
        speedText = "100 %"
        hudVisible = true
        isHudHovered = false
        screenshotToast = nil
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
            showToast(.paused)
            return
        }

        guard let destinationURL = makeScreenshotDestinationURL() else {
            showToast(.folderCreationFailed)
            return
        }

        isCapturingScreenshot = true
        FujiCoreController.shared().captureScreenshot(to: destinationURL) { [weak self] success, error in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isCapturingScreenshot = false
                guard self.isPlaying else { return }
                if success {
                    self.showToast(.saved(filename: destinationURL.lastPathComponent, url: destinationURL))
                } else {
                    self.showToast(.captureFailed(error as NSError?))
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

    private func showToast(_ state: ScreenshotToastState) {
        toastTimer?.invalidate()
        lastScreenshotURL = state.fileURL
        withAnimation(.easeOut(duration: 0.2)) {
            screenshotToast = state
        }
        toastTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                withAnimation(.easeInOut(duration: 0.25)) {
                    self.screenshotToast = nil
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
        formatter.locale = Locale(identifier: "en_US_POSIX")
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
                self.clearAppletRequests(endAttachedSheet: true)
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
        let displayedFPS = core.currentDisplayedFPS()
        let fiActive = core.isFrameInterpolationActive()
        let speed = core.currentEmulationSpeed()
        if fps > 0.1 || speed > 0.1 {
            if fiActive && displayedFPS > fps + 5.0 {
                fpsText = String(format: "%.0f → %.0f FPS", fps, displayedFPS)
            } else {
                fpsText = String(format: "%.0f FPS", fps)
            }
            speedText = String(format: "%.0f %%", speed)
        }
    }

    private func presentKeyboardRequest(_ request: FujiKeyboardRequest) {
        scheduleAppletSheet(.keyboard(request))
    }

    private func presentKeyboardErrorRequest(_ request: FujiKeyboardErrorRequest) {
        scheduleAppletSheet(.keyboardError(request))
    }

    private func presentMiiSelectorRequest(_ request: FujiMiiSelectorRequest) {
        scheduleAppletSheet(.miiSelector(request))
    }

    private func scheduleAppletSheet(_ sheet: ActiveAppletSheet, retriesRemaining: Int = 20) {
        pendingSheetWorkItem?.cancel()
        pendingSheetWorkItem = nil
        guard isPlaying else { return }

        // Avoid presenting a new sheet while a previous AppKit sheet is still animating closed.
        if activeAppletSheet == nil,
           let window = mainWindow ?? metalHostView?.window,
           window.attachedSheet != nil,
           retriesRemaining > 0 {
            let workItem = DispatchWorkItem { [weak self] in
                Task { @MainActor [weak self] in
                    self?.scheduleAppletSheet(sheet, retriesRemaining: retriesRemaining - 1)
                }
            }
            pendingSheetWorkItem = workItem
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.03, execute: workItem)
            return
        }

        switch sheet {
        case .keyboard(let request):
            activeKeyboardRequest = request
            activeKeyboardError = nil
            activeMiiSelectorRequest = nil
        case .keyboardError(let request):
            activeKeyboardRequest = nil
            activeKeyboardError = request
            activeMiiSelectorRequest = nil
        case .miiSelector(let request):
            activeKeyboardRequest = nil
            activeKeyboardError = nil
            activeMiiSelectorRequest = request
        }
        activeAppletSheet = sheet
    }

    private func clearAppletRequests(endAttachedSheet: Bool) {
        pendingSheetWorkItem?.cancel()
        pendingSheetWorkItem = nil
        activeKeyboardRequest = nil
        activeKeyboardError = nil
        activeMiiSelectorRequest = nil
        activeAppletSheet = nil

        if endAttachedSheet,
           let window = mainWindow ?? metalHostView?.window,
           let sheet = window.attachedSheet {
            window.endSheet(sheet)
        }
    }
}
