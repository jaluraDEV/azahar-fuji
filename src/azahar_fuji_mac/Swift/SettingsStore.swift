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
    @Published var enableMetalEnhanced: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedPreset: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSSAOEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSSAOStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSSAORadius: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSunShadowsEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedShadowMode: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSunShadowStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSunShadowLength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSunAzimuth: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSunElevation: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFov: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRelightEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRelightStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimAngle: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimColorR: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimColorG: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedRimColorB: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogStart: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogEnd: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogColorR: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogColorG: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedFogColorB: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedOutlineEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedOutlineStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedBloomEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedBloomStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedBloomThreshold: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedDoFEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedDoFStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedDoFFocus: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedDoFRange: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedKuwaharaEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedKuwaharaRadius: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedGradeStrength: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSplitEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSplitPos: Double {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSubdivEnabled: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSubdivLevel: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var enhancedSubdivStrength: Double {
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
        self.enableMetalEnhanced = snapshot.enableMetalEnhanced
        self.enhancedPreset = Int(snapshot.enhancedPreset)
        self.enhancedSSAOEnabled = snapshot.enhancedSSAOEnabled
        self.enhancedSSAOStrength = Double(snapshot.enhancedSSAOStrength)
        self.enhancedSSAORadius = Double(snapshot.enhancedSSAORadius)
        self.enhancedSunShadowsEnabled = snapshot.enhancedSunShadowsEnabled
        self.enhancedShadowMode = Int(snapshot.enhancedShadowMode)
        self.enhancedSunShadowStrength = Double(snapshot.enhancedSunShadowStrength)
        self.enhancedSunShadowLength = Double(snapshot.enhancedSunShadowLength)
        self.enhancedSunAzimuth = Double(snapshot.enhancedSunAzimuth)
        self.enhancedSunElevation = Double(snapshot.enhancedSunElevation)
        self.enhancedFov = Double(snapshot.enhancedFov)
        self.enhancedRelightEnabled = snapshot.enhancedRelightEnabled
        self.enhancedRelightStrength = Double(snapshot.enhancedRelightStrength)
        self.enhancedRimEnabled = snapshot.enhancedRimEnabled
        self.enhancedRimStrength = Double(snapshot.enhancedRimStrength)
        self.enhancedRimAngle = Double(snapshot.enhancedRimAngle)
        self.enhancedRimColorR = Double(snapshot.enhancedRimColorR)
        self.enhancedRimColorG = Double(snapshot.enhancedRimColorG)
        self.enhancedRimColorB = Double(snapshot.enhancedRimColorB)
        self.enhancedFogEnabled = snapshot.enhancedFogEnabled
        self.enhancedFogStart = Double(snapshot.enhancedFogStart)
        self.enhancedFogEnd = Double(snapshot.enhancedFogEnd)
        self.enhancedFogStrength = Double(snapshot.enhancedFogStrength)
        self.enhancedFogColorR = Double(snapshot.enhancedFogColorR)
        self.enhancedFogColorG = Double(snapshot.enhancedFogColorG)
        self.enhancedFogColorB = Double(snapshot.enhancedFogColorB)
        self.enhancedOutlineEnabled = snapshot.enhancedOutlineEnabled
        self.enhancedOutlineStrength = Double(snapshot.enhancedOutlineStrength)
        self.enhancedBloomEnabled = snapshot.enhancedBloomEnabled
        self.enhancedBloomStrength = Double(snapshot.enhancedBloomStrength)
        self.enhancedBloomThreshold = Double(snapshot.enhancedBloomThreshold)
        self.enhancedDoFEnabled = snapshot.enhancedDoFEnabled
        self.enhancedDoFStrength = Double(snapshot.enhancedDoFStrength)
        self.enhancedDoFFocus = Double(snapshot.enhancedDoFFocus)
        self.enhancedDoFRange = Double(snapshot.enhancedDoFRange)
        self.enhancedKuwaharaEnabled = snapshot.enhancedKuwaharaEnabled
        self.enhancedKuwaharaRadius = Double(snapshot.enhancedKuwaharaRadius)
        self.enhancedGradeStrength = Double(snapshot.enhancedGradeStrength)
        self.enhancedSplitEnabled = snapshot.enhancedSplitEnabled
        self.enhancedSplitPos = Double(snapshot.enhancedSplitPos)
        self.enhancedSubdivEnabled = snapshot.enhancedSubdivEnabled
        self.enhancedSubdivLevel = Int(snapshot.enhancedSubdivLevel)
        self.enhancedSubdivStrength = Double(snapshot.enhancedSubdivStrength)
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
            if enableMetalEnhanced {
                pills.append("Enhanced")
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

    func applyEnhancedPreset(_ preset: Int) {
        isApplyingSnapshot = true
        enhancedPreset = preset
        switch preset {
        case 1: // Subtle / Dezent
            enhancedSSAOEnabled = true; enhancedSSAOStrength = 0.75; enhancedSSAORadius = 1.05
            enhancedSunShadowsEnabled = false; enhancedSunShadowStrength = 0.0; enhancedSunShadowLength = 1.0
            enhancedSunAzimuth = 215; enhancedSunElevation = 48
            enhancedRelightEnabled = false; enhancedRelightStrength = 0.0
            enhancedRimEnabled = true; enhancedRimStrength = 0.30; enhancedRimAngle = 130
            enhancedRimColorR = 1.0; enhancedRimColorG = 0.94; enhancedRimColorB = 0.84
            enhancedFogEnabled = true; enhancedFogStart = 0.14; enhancedFogEnd = 0.85; enhancedFogStrength = 0.12
            enhancedFogColorR = 0.76; enhancedFogColorG = 0.85; enhancedFogColorB = 0.96
            enhancedOutlineEnabled = false; enhancedOutlineStrength = 0.30
            enhancedBloomEnabled = false; enhancedBloomStrength = 0.0; enhancedBloomThreshold = 0.86
            enhancedDoFEnabled = false; enhancedDoFStrength = 0.0; enhancedDoFFocus = 0.08; enhancedDoFRange = 0.14
            enhancedKuwaharaEnabled = false; enhancedKuwaharaRadius = 2.0
            enhancedGradeStrength = 0.15
        case 2: // Switch Remake
            enhancedSSAOEnabled = true; enhancedSSAOStrength = 1.15; enhancedSSAORadius = 1.35
            enhancedSunShadowsEnabled = true; enhancedSunShadowStrength = 0.65; enhancedSunShadowLength = 1.25
            enhancedSunAzimuth = 215; enhancedSunElevation = 48
            enhancedRelightEnabled = true; enhancedRelightStrength = 0.55
            enhancedRimEnabled = true; enhancedRimStrength = 0.65; enhancedRimAngle = 130
            enhancedRimColorR = 1.0; enhancedRimColorG = 0.94; enhancedRimColorB = 0.80
            enhancedFogEnabled = true; enhancedFogStart = 0.14; enhancedFogEnd = 0.82; enhancedFogStrength = 0.16
            enhancedFogColorR = 0.76; enhancedFogColorG = 0.85; enhancedFogColorB = 0.96
            enhancedOutlineEnabled = false; enhancedOutlineStrength = 0.35
            enhancedBloomEnabled = true; enhancedBloomStrength = 0.22; enhancedBloomThreshold = 0.84
            enhancedDoFEnabled = true; enhancedDoFStrength = 0.35; enhancedDoFFocus = 0.08; enhancedDoFRange = 0.14
            enhancedKuwaharaEnabled = false; enhancedKuwaharaRadius = 2.0
            enhancedGradeStrength = 0.40
        case 3: // Painterly (reDS Kuwahara look)
            enhancedSSAOEnabled = true; enhancedSSAOStrength = 1.25; enhancedSSAORadius = 1.40
            enhancedSunShadowsEnabled = true; enhancedSunShadowStrength = 0.72; enhancedSunShadowLength = 1.35
            enhancedSunAzimuth = 215; enhancedSunElevation = 44
            enhancedRelightEnabled = true; enhancedRelightStrength = 0.68
            enhancedRimEnabled = true; enhancedRimStrength = 0.75; enhancedRimAngle = 130
            enhancedRimColorR = 1.0; enhancedRimColorG = 0.92; enhancedRimColorB = 0.74
            enhancedFogEnabled = true; enhancedFogStart = 0.14; enhancedFogEnd = 0.78; enhancedFogStrength = 0.18
            enhancedFogColorR = 0.82; enhancedFogColorG = 0.87; enhancedFogColorB = 0.96
            enhancedOutlineEnabled = true; enhancedOutlineStrength = 0.35
            enhancedBloomEnabled = true; enhancedBloomStrength = 0.26; enhancedBloomThreshold = 0.82
            enhancedDoFEnabled = true; enhancedDoFStrength = 0.32; enhancedDoFFocus = 0.08; enhancedDoFRange = 0.14
            enhancedKuwaharaEnabled = true; enhancedKuwaharaRadius = 2.0
            enhancedGradeStrength = 0.50
        case 4: // Kino / Diorama (Golden Hour)
            enhancedSSAOEnabled = true; enhancedSSAOStrength = 1.30; enhancedSSAORadius = 1.45
            enhancedSunShadowsEnabled = true; enhancedSunShadowStrength = 0.80; enhancedSunShadowLength = 1.65
            enhancedSunAzimuth = 225; enhancedSunElevation = 28
            enhancedRelightEnabled = true; enhancedRelightStrength = 0.80
            enhancedRimEnabled = true; enhancedRimStrength = 0.85; enhancedRimAngle = 135
            enhancedRimColorR = 1.0; enhancedRimColorG = 0.86; enhancedRimColorB = 0.62
            enhancedFogEnabled = true; enhancedFogStart = 0.12; enhancedFogEnd = 0.72; enhancedFogStrength = 0.24
            enhancedFogColorR = 0.90; enhancedFogColorG = 0.82; enhancedFogColorB = 0.74
            enhancedOutlineEnabled = false; enhancedOutlineStrength = 0.30
            enhancedBloomEnabled = true; enhancedBloomStrength = 0.32; enhancedBloomThreshold = 0.80
            enhancedDoFEnabled = true; enhancedDoFStrength = 0.65; enhancedDoFFocus = 0.07; enhancedDoFRange = 0.12
            enhancedKuwaharaEnabled = false; enhancedKuwaharaRadius = 2.0
            enhancedGradeStrength = 0.55
        default:
            break
        }
        isApplyingSnapshot = false
        pushToCoreIfReady()
    }

    private func apply(snapshot: FujiSettingsSnapshot) {
        isApplyingSnapshot = true
        defer { isApplyingSnapshot = false }

        graphicsAPI = Int(snapshot.graphicsAPI)
        resolutionFactor = Int(snapshot.resolutionFactor)
        enableMetalFXUpscaling = snapshot.enableMetalFXUpscaling
        enableMetalFXFrameInterpolation = snapshot.enableMetalFXFrameInterpolation
        enableMetalEnhanced = snapshot.enableMetalEnhanced
        enhancedPreset = Int(snapshot.enhancedPreset)
        enhancedSSAOEnabled = snapshot.enhancedSSAOEnabled
        enhancedSSAOStrength = Double(snapshot.enhancedSSAOStrength)
        enhancedSSAORadius = Double(snapshot.enhancedSSAORadius)
        enhancedSunShadowsEnabled = snapshot.enhancedSunShadowsEnabled
        enhancedShadowMode = Int(snapshot.enhancedShadowMode)
        enhancedSunShadowStrength = Double(snapshot.enhancedSunShadowStrength)
        enhancedSunShadowLength = Double(snapshot.enhancedSunShadowLength)
        enhancedSunAzimuth = Double(snapshot.enhancedSunAzimuth)
        enhancedSunElevation = Double(snapshot.enhancedSunElevation)
        enhancedFov = Double(snapshot.enhancedFov)
        enhancedRelightEnabled = snapshot.enhancedRelightEnabled
        enhancedRelightStrength = Double(snapshot.enhancedRelightStrength)
        enhancedRimEnabled = snapshot.enhancedRimEnabled
        enhancedRimStrength = Double(snapshot.enhancedRimStrength)
        enhancedRimAngle = Double(snapshot.enhancedRimAngle)
        enhancedRimColorR = Double(snapshot.enhancedRimColorR)
        enhancedRimColorG = Double(snapshot.enhancedRimColorG)
        enhancedRimColorB = Double(snapshot.enhancedRimColorB)
        enhancedFogEnabled = snapshot.enhancedFogEnabled
        enhancedFogStart = Double(snapshot.enhancedFogStart)
        enhancedFogEnd = Double(snapshot.enhancedFogEnd)
        enhancedFogStrength = Double(snapshot.enhancedFogStrength)
        enhancedFogColorR = Double(snapshot.enhancedFogColorR)
        enhancedFogColorG = Double(snapshot.enhancedFogColorG)
        enhancedFogColorB = Double(snapshot.enhancedFogColorB)
        enhancedOutlineEnabled = snapshot.enhancedOutlineEnabled
        enhancedOutlineStrength = Double(snapshot.enhancedOutlineStrength)
        enhancedBloomEnabled = snapshot.enhancedBloomEnabled
        enhancedBloomStrength = Double(snapshot.enhancedBloomStrength)
        enhancedBloomThreshold = Double(snapshot.enhancedBloomThreshold)
        enhancedDoFEnabled = snapshot.enhancedDoFEnabled
        enhancedDoFStrength = Double(snapshot.enhancedDoFStrength)
        enhancedDoFFocus = Double(snapshot.enhancedDoFFocus)
        enhancedDoFRange = Double(snapshot.enhancedDoFRange)
        enhancedKuwaharaEnabled = snapshot.enhancedKuwaharaEnabled
        enhancedKuwaharaRadius = Double(snapshot.enhancedKuwaharaRadius)
        enhancedGradeStrength = Double(snapshot.enhancedGradeStrength)
        enhancedSplitEnabled = snapshot.enhancedSplitEnabled
        enhancedSplitPos = Double(snapshot.enhancedSplitPos)
        enhancedSubdivEnabled = snapshot.enhancedSubdivEnabled
        enhancedSubdivLevel = Int(snapshot.enhancedSubdivLevel)
        enhancedSubdivStrength = Double(snapshot.enhancedSubdivStrength)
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
        snapshot.enableMetalEnhanced = enableMetalEnhanced
        snapshot.enhancedPreset = UInt32(min(max(enhancedPreset, 0), 4))
        snapshot.enhancedSSAOEnabled = enhancedSSAOEnabled
        snapshot.enhancedSSAOStrength = Float(enhancedSSAOStrength)
        snapshot.enhancedSSAORadius = Float(enhancedSSAORadius)
        snapshot.enhancedSunShadowsEnabled = enhancedSunShadowsEnabled
        snapshot.enhancedShadowMode = UInt32(min(max(enhancedShadowMode, 0), 1))
        snapshot.enhancedSunShadowStrength = Float(enhancedSunShadowStrength)
        snapshot.enhancedSunShadowLength = Float(enhancedSunShadowLength)
        snapshot.enhancedSunAzimuth = Float(enhancedSunAzimuth)
        snapshot.enhancedSunElevation = Float(enhancedSunElevation)
        snapshot.enhancedFov = Float(enhancedFov)
        snapshot.enhancedRelightEnabled = enhancedRelightEnabled
        snapshot.enhancedRelightStrength = Float(enhancedRelightStrength)
        snapshot.enhancedRimEnabled = enhancedRimEnabled
        snapshot.enhancedRimStrength = Float(enhancedRimStrength)
        snapshot.enhancedRimAngle = Float(enhancedRimAngle)
        snapshot.enhancedRimColorR = Float(enhancedRimColorR)
        snapshot.enhancedRimColorG = Float(enhancedRimColorG)
        snapshot.enhancedRimColorB = Float(enhancedRimColorB)
        snapshot.enhancedFogEnabled = enhancedFogEnabled
        snapshot.enhancedFogStart = Float(enhancedFogStart)
        snapshot.enhancedFogEnd = Float(enhancedFogEnd)
        snapshot.enhancedFogStrength = Float(enhancedFogStrength)
        snapshot.enhancedFogColorR = Float(enhancedFogColorR)
        snapshot.enhancedFogColorG = Float(enhancedFogColorG)
        snapshot.enhancedFogColorB = Float(enhancedFogColorB)
        snapshot.enhancedOutlineEnabled = enhancedOutlineEnabled
        snapshot.enhancedOutlineStrength = Float(enhancedOutlineStrength)
        snapshot.enhancedBloomEnabled = enhancedBloomEnabled
        snapshot.enhancedBloomStrength = Float(enhancedBloomStrength)
        snapshot.enhancedBloomThreshold = Float(enhancedBloomThreshold)
        snapshot.enhancedDoFEnabled = enhancedDoFEnabled
        snapshot.enhancedDoFStrength = Float(enhancedDoFStrength)
        snapshot.enhancedDoFFocus = Float(enhancedDoFFocus)
        snapshot.enhancedDoFRange = Float(enhancedDoFRange)
        snapshot.enhancedKuwaharaEnabled = enhancedKuwaharaEnabled
        snapshot.enhancedKuwaharaRadius = Float(enhancedKuwaharaRadius)
        snapshot.enhancedGradeStrength = Float(enhancedGradeStrength)
        snapshot.enhancedSplitEnabled = enhancedSplitEnabled
        snapshot.enhancedSplitPos = Float(enhancedSplitPos)
        snapshot.enhancedSubdivEnabled = enhancedSubdivEnabled
        snapshot.enhancedSubdivLevel = UInt32(min(max(enhancedSubdivLevel, 1), 3))
        snapshot.enhancedSubdivStrength = Float(enhancedSubdivStrength)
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
