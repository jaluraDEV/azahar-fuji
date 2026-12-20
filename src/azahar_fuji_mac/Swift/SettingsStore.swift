// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import Combine
import SwiftUI

extension FujiControlBinding: @unchecked Sendable {}
extension FujiCountryEntry: @unchecked Sendable {}
extension FujiSystemProfile: @unchecked Sendable {}

enum SettingsCategory: CaseIterable, Identifiable, Hashable {
    case general
    case graphics
    case audio
    case controls
    case system

    var id: Self { self }

    @MainActor
    func title(using l10n: LocalizationStore) -> String {
        l10n.categoryTitle(for: self)
    }

    var symbolName: String {
        switch self {
        case .general: return "gearshape.fill"
        case .graphics: return "display"
        case .audio: return "speaker.wave.2.fill"
        case .controls: return "gamecontroller.fill"
        case .system: return "cpu"
        }
    }

    var badgeColor: Color {
        switch self {
        case .general: return Color(nsColor: .systemGray)
        case .graphics: return .blue
        case .audio: return .pink
        case .controls: return .purple
        case .system: return .orange
        }
    }
}

@MainActor
final class SettingsStore: ObservableObject {
    struct LayoutChoice: Identifiable {
        let id: Int

        @MainActor
        func title(using l10n: LocalizationStore) -> String {
            l10n.layoutTitle(for: id)
        }
    }

    static let layoutChoices: [LayoutChoice] = [
        LayoutChoice(id: 0),
        LayoutChoice(id: 1),
        LayoutChoice(id: 2),
        LayoutChoice(id: 3),
        LayoutChoice(id: 5),
    ]

    @Published var selectedCategory: SettingsCategory = .general

    // Graphics
    @Published var graphicsAPI: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var resolutionFactor: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var enableMetalFXUpscaling: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enableMetalFXFrameInterpolation: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var anisotropicFiltering: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var metalAsyncShaderCompilation: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var vulkanAsyncShaderCompilation: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var useDiskShaderCache: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var useVSync: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var layoutOption: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var swapScreen: Bool {
        didSet { pushToCoreIfReady() }
    }

    // Audio
    @Published var volume: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enableAudioStretching: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var audioOutputBackend: Int {
        didSet {
            pushToCoreIfReady()
            if !isApplyingSnapshot {
                refreshAudioDevices()
            }
        }
    }
    @Published var audioOutputDevice: String {
        didSet {
            pushToCoreIfReady()
            if !isApplyingSnapshot {
                refreshAudioDevices()
            }
        }
    }
    @Published private(set) var availableAudioOutputDevices: [String] = []
    @Published private(set) var activeAudioBackendDisplayName: String = "CoreAudio"
    @Published private(set) var activeAudioDeviceSummary: String = "Auto"

    // System
    @Published var isNew3DS: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var regionValue: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var initClock: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var initTime: UInt64 {
        didSet { pushToCoreIfReady() }
    }
    @Published var initTimeOffset: Int64 {
        didSet { pushToCoreIfReady() }
    }
    @Published var useFrameLimit: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var frameLimitPercent: Double {
        didSet { pushToCoreIfReady() }
    }

    // Persistent 3DS NAND/PTM Profile (strictly separate from NSUserDefaults / per-game overrides)
    @Published var consoleUsername: String {
        didSet {
            guard !isApplyingProfile else { return }
            let clamped = Self.clampUsernameUTF16(consoleUsername)
            if clamped != consoleUsername {
                consoleUsername = clamped
                return
            }
            scheduleUsernameProfilePush()
        }
    }
    @Published var consoleBirthMonth: Int {
        didSet {
            guard !isApplyingProfile else { return }
            let clampedMonth = min(max(consoleBirthMonth, 1), 12)
            if clampedMonth != consoleBirthMonth {
                consoleBirthMonth = clampedMonth
                return
            }
            let maxDay = Self.daysInMonth(clampedMonth)
            if consoleBirthDay < 1 || consoleBirthDay > maxDay {
                let prev = isApplyingProfile
                isApplyingProfile = true
                consoleBirthDay = min(max(consoleBirthDay, 1), maxDay)
                isApplyingProfile = prev
            }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published var consoleBirthDay: Int {
        didSet {
            guard !isApplyingProfile else { return }
            let clampedDay = min(max(consoleBirthDay, 1), Self.daysInMonth(consoleBirthMonth))
            if clampedDay != consoleBirthDay {
                consoleBirthDay = clampedDay
                return
            }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published var consoleSystemLanguage: Int {
        didSet {
            guard !isApplyingProfile else { return }
            let clamped = min(max(consoleSystemLanguage, 0), 11)
            if clamped != consoleSystemLanguage {
                consoleSystemLanguage = clamped
                return
            }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published var consoleCountryCode: Int {
        didSet {
            guard !isApplyingProfile else { return }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published var consoleSoundOutputMode: Int {
        didSet {
            guard !isApplyingProfile else { return }
            let clamped = min(max(consoleSoundOutputMode, 0), 2)
            if clamped != consoleSoundOutputMode {
                consoleSoundOutputMode = clamped
                return
            }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published var consolePlayCoins: Int {
        didSet {
            guard !isApplyingProfile else { return }
            let clamped = min(max(consolePlayCoins, 0), 300)
            if clamped != consolePlayCoins {
                consolePlayCoins = clamped
                return
            }
            pushSystemProfileIfReady(fallbackEmptyUsername: false)
        }
    }
    @Published private(set) var availableCountries: [FujiCountryEntry] = []
    @Published private(set) var profileErrorMessage: String?

    // Controls
    @Published var preferGamepadInput: Bool {
        didSet {
            pushToCoreIfReady()
            if !isApplyingSnapshot {
                refreshControlBindings()
            }
        }
    }
    @Published var enableControllerMotion: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enableDualSenseTouchpad: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enableControllerHaptics: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published private(set) var hasConnectedGamepad: Bool = false
    @Published private(set) var connectedGamepadName: String?
    @Published private(set) var connectedGamepadIsNative: Bool = false
    @Published private(set) var connectedGamepadBatteryLevel: Float = -1.0
    @Published private(set) var connectedGamepadBatteryState: Int = -1
    @Published private(set) var connectedGamepadSupportsMotion: Bool = false
    @Published private(set) var connectedGamepadSupportsTouchpad: Bool = false
    @Published private(set) var connectedGamepadSupportsHaptics: Bool = false
    @Published private(set) var controlBindings: [FujiControlBinding] = []

    nonisolated(unsafe) private var controllerObserver: NSObjectProtocol?
    nonisolated(unsafe) private var audioDevicesObserver: NSObjectProtocol?

    private static let daysInMonthTable = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    private var isApplyingSnapshot = true
    private var isApplyingProfile = true
    private var usernameDebounceWorkItem: DispatchWorkItem?
    private var lastCommittedUsername: String = "AZAHAR"

    init() {
        let core = FujiCoreController.shared()
        let snapshot = core.currentSettingsSnapshot()
        let profile = core.currentSystemProfile()
        let countries = core.availableCountries()

        self.graphicsAPI = Int(snapshot.graphicsAPI)
        self.resolutionFactor = Int(snapshot.resolutionFactor)
        self.enableMetalFXUpscaling = snapshot.enableMetalFXUpscaling
        self.enableMetalFXFrameInterpolation = snapshot.enableMetalFXFrameInterpolation
        self.anisotropicFiltering = Int(snapshot.anisotropicFiltering)
        self.metalAsyncShaderCompilation = snapshot.metalAsyncShaderCompilation
        self.vulkanAsyncShaderCompilation = snapshot.vulkanAsyncShaderCompilation
        self.useDiskShaderCache = snapshot.useDiskShaderCache
        self.useVSync = snapshot.useVSync
        self.layoutOption = Int(snapshot.layoutOption)
        self.swapScreen = snapshot.swapScreen
        self.volume = Double(snapshot.volume)
        self.enableAudioStretching = snapshot.enableAudioStretching
        self.audioOutputBackend = Int(snapshot.audioOutputBackend)
        self.audioOutputDevice = snapshot.audioOutputDevice.isEmpty ? "Auto" : snapshot.audioOutputDevice
        self.isNew3DS = snapshot.isNew3DS
        self.regionValue = Int(snapshot.regionValue)
        self.initClock = Int(snapshot.initClock)
        self.initTime = snapshot.initTime
        self.initTimeOffset = snapshot.initTimeOffset
        self.useFrameLimit = snapshot.useFrameLimit
        self.frameLimitPercent = snapshot.frameLimitPercent

        let initialUsername = Self.clampUsernameUTF16(profile.username)
        let resolvedUsername = initialUsername.isEmpty ? "AZAHAR" : initialUsername
        let initialMonth = min(max(Int(profile.birthMonth), 1), 12)
        let initialDay = min(max(Int(profile.birthDay), 1), Self.daysInMonth(initialMonth))
        self.consoleUsername = resolvedUsername
        self.lastCommittedUsername = resolvedUsername
        self.consoleBirthMonth = initialMonth
        self.consoleBirthDay = initialDay
        self.consoleSystemLanguage = min(max(Int(profile.systemLanguage), 0), 11)
        self.consoleCountryCode = Int(profile.countryCode)
        self.consoleSoundOutputMode = min(max(Int(profile.soundOutputMode), 0), 2)
        self.consolePlayCoins = min(max(Int(profile.playCoins), 0), 300)
        self.availableCountries = countries

        self.preferGamepadInput = snapshot.preferGamepadInput
        self.enableControllerMotion = snapshot.enableControllerMotion
        self.enableDualSenseTouchpad = snapshot.enableDualSenseTouchpad
        self.enableControllerHaptics = snapshot.enableControllerHaptics
        self.isApplyingSnapshot = false
        self.isApplyingProfile = false
        refreshGamepadStatus()
        refreshAudioDevices()

        self.controllerObserver = NotificationCenter.default.addObserver(
            forName: .FujiControllerDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshGamepadStatus()
            }
        }
        self.audioDevicesObserver = NotificationCenter.default.addObserver(
            forName: .FujiAudioDevicesDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshAudioDevices()
            }
        }
    }

    deinit {
        if let controllerObserver {
            NotificationCenter.default.removeObserver(controllerObserver)
        }
        if let audioDevicesObserver {
            NotificationCenter.default.removeObserver(audioDevicesObserver)
        }
    }

    var graphicsAPILabel: String {
        switch graphicsAPI {
        case 1: return "Vulkan"
        case 2: return "Software"
        default: return "Metal"
        }
    }

    var resolutionStatusLabel: String {
        resolutionFactor == 0 ? "Auto" : "\(resolutionFactor)×"
    }

    var rendererStatusPills: [String] {
        var pills = [graphicsAPILabel]
        switch graphicsAPI {
        case 0: // Metal
            pills.append(resolutionStatusLabel)
            if metalAsyncShaderCompilation {
                pills.append("Async")
            }
            if enableMetalFXUpscaling {
                pills.append("MetalFX")
            }
            if enableMetalFXFrameInterpolation {
                pills.append("MetalFX FI")
            }
        case 1: // Vulkan
            pills.append(resolutionStatusLabel)
            if vulkanAsyncShaderCompilation {
                pills.append("Async")
            }
        default: // Software
            break
        }
        return pills
    }

    func refreshAudioDevices() {
        let core = FujiCoreController.shared()
        availableAudioOutputDevices = core.availableAudioOutputDevices()
        activeAudioBackendDisplayName = core.activeAudioBackendDisplayName()
        activeAudioDeviceSummary = core.activeAudioDeviceSummary()
    }

    func refreshGamepadStatus() {
        let core = FujiCoreController.shared()
        hasConnectedGamepad = core.hasConnectedGamepad()
        connectedGamepadName = core.connectedGamepadName()
        connectedGamepadIsNative = core.connectedGamepadIsNative()
        connectedGamepadBatteryLevel = core.connectedGamepadBatteryLevel()
        connectedGamepadBatteryState = core.connectedGamepadBatteryState()
        connectedGamepadSupportsMotion = core.connectedGamepadSupportsMotion()
        connectedGamepadSupportsTouchpad = core.connectedGamepadSupportsTouchpad()
        connectedGamepadSupportsHaptics = core.connectedGamepadSupportsHaptics()
        controlBindings = core.controlBindings()
    }

    func testGamepadHaptics() {
        FujiCoreController.shared().testConnectedGamepadHaptics()
    }

    func refreshControlBindings() {
        controlBindings = FujiCoreController.shared().controlBindings()
    }

    func setKeyboardKeyCode(_ macKeyCode: UInt16, forControlID controlID: String) {
        FujiCoreController.shared().setKeyboardKeyCode(macKeyCode, forControlID: controlID)
        refreshControlBindings()
    }

    func beginGamepadCapture() {
        FujiCoreController.shared().beginGamepadInputCapture()
    }

    func pollGamepadCapture(forControlID controlID: String) -> Bool {
        if FujiCoreController.shared().pollGamepadCapture(forControlID: controlID) {
            refreshGamepadStatus()
            return true
        }
        return false
    }

    func cancelGamepadCapture() {
        FujiCoreController.shared().cancelGamepadInputCapture()
    }

    func resetControlBindings() {
        FujiCoreController.shared().resetControlBindingsToDefaults()
        refreshGamepadStatus()
    }

    func resetToDefaults() {
        let defaults = FujiCoreController.shared().resetSettingsToDefaults()
        apply(snapshot: defaults)
    }

    static func daysInMonth(_ month: Int) -> Int {
        let clamped = min(max(month, 1), 12)
        return daysInMonthTable[clamped - 1]
    }

    static func clampUsernameUTF16(_ value: String) -> String {
        let units = Array(value.utf16)
        guard units.count > 10 else { return value }
        var limit = 10
        if UTF16.isLeadSurrogate(units[limit - 1]) {
            limit -= 1
        }
        return String(decoding: units.prefix(limit), as: UTF16.self)
    }

    static var minFixedInitDate: Date {
        var components = DateComponents()
        components.year = 2000
        components.month = 1
        components.day = 1
        components.hour = 0
        components.minute = 0
        components.second = 0
        return Calendar.current.date(from: components) ?? Date(timeIntervalSince1970: 946_684_800)
    }

    var offsetDays: Int {
        min(max(Int(initTimeOffset / 86_400), -36_500), 36_500)
    }

    var offsetSecondsOfDay: Int {
        let daysSeconds = Int64(offsetDays) * 86_400
        let raw = Int(abs(initTimeOffset) - abs(daysSeconds))
        return min(max(raw, 0), 86_399)
    }

    var offsetHours: Int {
        offsetSecondsOfDay / 3_600
    }

    var offsetMinutes: Int {
        (offsetSecondsOfDay % 3_600) / 60
    }

    func setClockOffset(days: Int, hours: Int, minutes: Int) {
        let clampedDays = min(max(days, -3_650), 3_650)
        let clampedHours = min(max(hours, 0), 23)
        let clampedMinutes = min(max(minutes, 0), 59)
        let secondsOfDay = Int64(clampedHours * 3_600 + clampedMinutes * 60)
        let daysSeconds = Int64(clampedDays) * 86_400
        initTimeOffset = clampedDays < 0 ? (daysSeconds - secondsOfDay) : (daysSeconds + secondsOfDay)
    }

    func resetClockOffset() {
        initTimeOffset = 0
    }

    func previewClockDate(from now: Date = Date()) -> Date {
        let totalSeconds = Int64(offsetDays) * 86_400 + Int64(offsetSecondsOfDay)
        return now.addingTimeInterval(TimeInterval(totalSeconds))
    }

    func isCountryValidForCurrentRegion(_ region: Int) -> Bool {
        FujiCoreController.shared().isCountryCode(consoleCountryCode, validForRegion: region)
    }

    func reloadSystemProfile() {
        usernameDebounceWorkItem?.cancel()
        usernameDebounceWorkItem = nil

        let profile = FujiCoreController.shared().currentSystemProfile()
        isApplyingProfile = true
        defer { isApplyingProfile = false }

        let loadedName = Self.clampUsernameUTF16(profile.username)
        consoleUsername = loadedName.isEmpty ? "AZAHAR" : loadedName
        lastCommittedUsername = consoleUsername
        let month = min(max(Int(profile.birthMonth), 1), 12)
        consoleBirthMonth = month
        consoleBirthDay = min(max(Int(profile.birthDay), 1), Self.daysInMonth(month))
        consoleSystemLanguage = min(max(Int(profile.systemLanguage), 0), 11)
        consoleCountryCode = Int(profile.countryCode)
        consoleSoundOutputMode = min(max(Int(profile.soundOutputMode), 0), 2)
        consolePlayCoins = min(max(Int(profile.playCoins), 0), 300)
        profileErrorMessage = nil
    }

    func commitConsoleUsername() {
        usernameDebounceWorkItem?.cancel()
        usernameDebounceWorkItem = nil
        if consoleUsername.isEmpty {
            isApplyingProfile = true
            consoleUsername = "AZAHAR"
            isApplyingProfile = false
        }
        pushSystemProfileIfReady(fallbackEmptyUsername: true)
    }

    private func scheduleUsernameProfilePush() {
        usernameDebounceWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.usernameDebounceWorkItem = nil
                guard !self.consoleUsername.isEmpty else { return }
                self.pushSystemProfileIfReady(fallbackEmptyUsername: false)
            }
        }
        usernameDebounceWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45, execute: item)
    }

    private func pushSystemProfileIfReady(fallbackEmptyUsername: Bool) {
        guard !isApplyingProfile else { return }
        usernameDebounceWorkItem?.cancel()
        usernameDebounceWorkItem = nil

        let profile = FujiSystemProfile()
        if consoleUsername.isEmpty {
            profile.username = fallbackEmptyUsername ? "AZAHAR" : lastCommittedUsername
        } else {
            profile.username = Self.clampUsernameUTF16(consoleUsername)
        }
        profile.birthMonth = consoleBirthMonth
        profile.birthDay = consoleBirthDay
        profile.systemLanguage = consoleSystemLanguage
        profile.countryCode = consoleCountryCode
        profile.soundOutputMode = consoleSoundOutputMode
        profile.playCoins = consolePlayCoins

        do {
            try FujiCoreController.shared().apply(profile)
            lastCommittedUsername = Self.clampUsernameUTF16(profile.username)
            profileErrorMessage = nil
        } catch {
            profileErrorMessage = error.localizedDescription
        }
    }

    private func apply(snapshot: FujiSettingsSnapshot) {
        isApplyingSnapshot = true
        defer { isApplyingSnapshot = false }

        graphicsAPI = Int(snapshot.graphicsAPI)
        resolutionFactor = Int(snapshot.resolutionFactor)
        enableMetalFXUpscaling = snapshot.enableMetalFXUpscaling
        enableMetalFXFrameInterpolation = snapshot.enableMetalFXFrameInterpolation
        anisotropicFiltering = Int(snapshot.anisotropicFiltering)
        metalAsyncShaderCompilation = snapshot.metalAsyncShaderCompilation
        vulkanAsyncShaderCompilation = snapshot.vulkanAsyncShaderCompilation
        useDiskShaderCache = snapshot.useDiskShaderCache
        useVSync = snapshot.useVSync
        layoutOption = Int(snapshot.layoutOption)
        swapScreen = snapshot.swapScreen
        volume = Double(snapshot.volume)
        enableAudioStretching = snapshot.enableAudioStretching
        audioOutputBackend = Int(snapshot.audioOutputBackend)
        audioOutputDevice = snapshot.audioOutputDevice.isEmpty ? "Auto" : snapshot.audioOutputDevice
        isNew3DS = snapshot.isNew3DS
        regionValue = Int(snapshot.regionValue)
        initClock = Int(snapshot.initClock)
        initTime = snapshot.initTime
        initTimeOffset = snapshot.initTimeOffset
        useFrameLimit = snapshot.useFrameLimit
        frameLimitPercent = snapshot.frameLimitPercent
        preferGamepadInput = snapshot.preferGamepadInput
        enableControllerMotion = snapshot.enableControllerMotion
        enableDualSenseTouchpad = snapshot.enableDualSenseTouchpad
        enableControllerHaptics = snapshot.enableControllerHaptics
    }

    private func pushToCoreIfReady() {
        guard !isApplyingSnapshot else { return }
        let snapshot = FujiSettingsSnapshot()
        snapshot.graphicsAPI = UInt32(max(0, graphicsAPI))
        snapshot.resolutionFactor = UInt32(max(0, resolutionFactor))
        snapshot.enableMetalFXUpscaling = enableMetalFXUpscaling
        snapshot.enableMetalFXFrameInterpolation = enableMetalFXFrameInterpolation
        snapshot.anisotropicFiltering = UInt32(max(0, anisotropicFiltering))
        snapshot.metalAsyncShaderCompilation = metalAsyncShaderCompilation
        snapshot.vulkanAsyncShaderCompilation = vulkanAsyncShaderCompilation
        snapshot.useDiskShaderCache = useDiskShaderCache
        snapshot.useVSync = useVSync
        snapshot.layoutOption = UInt32(max(0, layoutOption))
        snapshot.swapScreen = swapScreen
        snapshot.volume = Float(volume)
        snapshot.enableAudioStretching = enableAudioStretching
        snapshot.audioOutputBackend = UInt32(max(0, audioOutputBackend))
        snapshot.audioOutputDevice = audioOutputDevice.isEmpty ? "Auto" : audioOutputDevice
        snapshot.isNew3DS = isNew3DS
        snapshot.regionValue = Int32(regionValue)
        snapshot.initClock = initClock
        snapshot.initTime = initTime
        snapshot.initTimeOffset = initTimeOffset
        snapshot.useFrameLimit = useFrameLimit
        snapshot.frameLimitPercent = frameLimitPercent
        snapshot.preferGamepadInput = preferGamepadInput
        snapshot.enableControllerMotion = enableControllerMotion
        snapshot.enableDualSenseTouchpad = enableDualSenseTouchpad
        snapshot.enableControllerHaptics = enableControllerHaptics
        FujiCoreController.shared().apply(snapshot)
    }
}
