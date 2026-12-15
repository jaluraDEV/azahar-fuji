// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import Combine
import SwiftUI

extension FujiControlBinding: @unchecked Sendable {}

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

    // System
    @Published var isNew3DS: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var regionValue: Int {
        didSet { pushToCoreIfReady() }
    }
    @Published var useFrameLimit: Bool {
        didSet { pushToCoreIfReady() }
    }
    @Published var frameLimitPercent: Double {
        didSet { pushToCoreIfReady() }
    }

    // Controls
    @Published var preferGamepadInput: Bool {
        didSet {
            pushToCoreIfReady()
            if !isApplyingSnapshot {
                refreshControlBindings()
            }
        }
    }
    @Published private(set) var hasConnectedGamepad: Bool = false
    @Published private(set) var connectedGamepadName: String?
    @Published private(set) var controlBindings: [FujiControlBinding] = []

    private var isApplyingSnapshot = true

    init() {
        let core = FujiCoreController.shared()
        let snapshot = core.currentSettingsSnapshot()
        self.graphicsAPI = Int(snapshot.graphicsAPI)
        self.resolutionFactor = Int(snapshot.resolutionFactor)
        self.enableMetalFXUpscaling = snapshot.enableMetalFXUpscaling
        self.anisotropicFiltering = Int(snapshot.anisotropicFiltering)
        self.metalAsyncShaderCompilation = snapshot.metalAsyncShaderCompilation
        self.vulkanAsyncShaderCompilation = snapshot.vulkanAsyncShaderCompilation
        self.useDiskShaderCache = snapshot.useDiskShaderCache
        self.useVSync = snapshot.useVSync
        self.layoutOption = Int(snapshot.layoutOption)
        self.swapScreen = snapshot.swapScreen
        self.volume = Double(snapshot.volume)
        self.enableAudioStretching = snapshot.enableAudioStretching
        self.isNew3DS = snapshot.isNew3DS
        self.regionValue = Int(snapshot.regionValue)
        self.useFrameLimit = snapshot.useFrameLimit
        self.frameLimitPercent = snapshot.frameLimitPercent
        self.preferGamepadInput = snapshot.preferGamepadInput
        self.isApplyingSnapshot = false
        refreshGamepadStatus()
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

    func refreshGamepadStatus() {
        let core = FujiCoreController.shared()
        hasConnectedGamepad = core.hasConnectedGamepad()
        connectedGamepadName = core.connectedGamepadName()
        controlBindings = core.controlBindings()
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

    private func apply(snapshot: FujiSettingsSnapshot) {
        isApplyingSnapshot = true
        defer { isApplyingSnapshot = false }

        graphicsAPI = Int(snapshot.graphicsAPI)
        resolutionFactor = Int(snapshot.resolutionFactor)
        enableMetalFXUpscaling = snapshot.enableMetalFXUpscaling
        anisotropicFiltering = Int(snapshot.anisotropicFiltering)
        metalAsyncShaderCompilation = snapshot.metalAsyncShaderCompilation
        vulkanAsyncShaderCompilation = snapshot.vulkanAsyncShaderCompilation
        useDiskShaderCache = snapshot.useDiskShaderCache
        useVSync = snapshot.useVSync
        layoutOption = Int(snapshot.layoutOption)
        swapScreen = snapshot.swapScreen
        volume = Double(snapshot.volume)
        enableAudioStretching = snapshot.enableAudioStretching
        isNew3DS = snapshot.isNew3DS
        regionValue = Int(snapshot.regionValue)
        useFrameLimit = snapshot.useFrameLimit
        frameLimitPercent = snapshot.frameLimitPercent
        preferGamepadInput = snapshot.preferGamepadInput
    }

    private func pushToCoreIfReady() {
        guard !isApplyingSnapshot else { return }
        let snapshot = FujiSettingsSnapshot()
        snapshot.graphicsAPI = UInt32(max(0, graphicsAPI))
        snapshot.resolutionFactor = UInt32(max(0, resolutionFactor))
        snapshot.enableMetalFXUpscaling = enableMetalFXUpscaling
        snapshot.anisotropicFiltering = UInt32(max(0, anisotropicFiltering))
        snapshot.metalAsyncShaderCompilation = metalAsyncShaderCompilation
        snapshot.vulkanAsyncShaderCompilation = vulkanAsyncShaderCompilation
        snapshot.useDiskShaderCache = useDiskShaderCache
        snapshot.useVSync = useVSync
        snapshot.layoutOption = UInt32(max(0, layoutOption))
        snapshot.swapScreen = swapScreen
        snapshot.volume = Float(volume)
        snapshot.enableAudioStretching = enableAudioStretching
        snapshot.isNew3DS = isNew3DS
        snapshot.regionValue = Int32(regionValue)
        snapshot.useFrameLimit = useFrameLimit
        snapshot.frameLimitPercent = frameLimitPercent
        snapshot.preferGamepadInput = preferGamepadInput
        FujiCoreController.shared().apply(snapshot)
    }
}
