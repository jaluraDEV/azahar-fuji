import AppKit
import SwiftUI

extension FujiGamePathsInfo: @unchecked Sendable {}
extension FujiPerGameOverrides: @unchecked Sendable {}

enum InspectorTab: Int, Hashable {
    case overview = 0
    case settings = 1
}

private enum OverrideSentinel {
    static let global: Int = -100
}

@MainActor
private final class GameInspectorViewModel: ObservableObject {
    let game: FujiGameMetadata
    let onOverridesChanged: () -> Void

    @Published var selectedTab: InspectorTab
    @Published private(set) var pathsInfo: FujiGamePathsInfo
    @Published var isShowingClearCacheAlert = false
    @Published var didCopyTitleID = false
    @Published var deletedCacheFileCount: Int?

    @Published var overrides: FujiPerGameOverrides
    @Published private(set) var hasAnyOverride: Bool

    init(
        game: FujiGameMetadata,
        initialTab: InspectorTab,
        onOverridesChanged: @escaping () -> Void
    ) {
        self.game = game
        self.onOverridesChanged = onOverridesChanged
        self.selectedTab = (game.titleID == 0 && initialTab == .settings) ? .overview : initialTab
        self.pathsInfo = FujiCoreController.shared().pathsInfo(
            forTitleID: game.titleID,
            extdataID: game.extdataID
        )
        let loaded = FujiCoreController.shared().perGameOverrides(forTitleID: game.titleID)
        let copy = (loaded.copy() as? FujiPerGameOverrides) ?? FujiPerGameOverrides()
        self.overrides = copy
        self.hasAnyOverride = copy.hasAnyOverride
    }

    func refreshPathsInfo() {
        pathsInfo = FujiCoreController.shared().pathsInfo(
            forTitleID: game.titleID,
            extdataID: game.extdataID
        )
    }

    func copyTitleID() {
        guard game.titleID != 0 else { return }
        let hex = String(format: "%016llX", game.titleID)
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(hex, forType: .string)
        didCopyTitleID = true
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(1.5))
            self?.didCopyTitleID = false
        }
    }

    func revealROMInFinder() {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: game.path)])
    }

    func openDirectory(_ path: String, createIfMissing: Bool) {
        _ = FujiCoreController.shared().ensureAndRevealDirectory(
            atPath: path,
            createIfMissing: createIfMissing
        )
        refreshPathsInfo()
    }

    func clearShaderCache() {
        let deleted = FujiCoreController.shared().clearMetalShaderCache(forTitleID: game.titleID)
        refreshPathsInfo()
        if deleted > 0 {
            deletedCacheFileCount = Int(deleted)
        }
    }

    func resetAllOverrides() {
        guard game.titleID != 0 else { return }
        FujiCoreController.shared().resetPerGameOverrides(forTitleID: game.titleID)
        overrides = FujiPerGameOverrides()
        hasAnyOverride = false
        onOverridesChanged()
    }

    func updateOverride(_ mutate: (FujiPerGameOverrides) -> Void) {
        guard game.titleID != 0 else { return }
        let updated = (overrides.copy() as? FujiPerGameOverrides) ?? FujiPerGameOverrides()
        mutate(updated)
        FujiCoreController.shared().save(updated, forTitleID: game.titleID)
        overrides = updated
        hasAnyOverride = updated.hasAnyOverride
        onOverridesChanged()
    }
}

struct GameInspectorSheet: View {
    let game: FujiGameMetadata
    let icon: NSImage?
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject private var l10n = LocalizationStore.shared
    let onOverridesChanged: () -> Void

    @Environment(\.dismiss) private var dismiss
    @StateObject private var viewModel: GameInspectorViewModel

    init(
        game: FujiGameMetadata,
        icon: NSImage?,
        initialTab: InspectorTab,
        settingsStore: SettingsStore,
        gameSession: GameSessionStore,
        onOverridesChanged: @escaping () -> Void
    ) {
        self.game = game
        self.icon = icon
        self.settingsStore = settingsStore
        self.gameSession = gameSession
        self.onOverridesChanged = onOverridesChanged
        _viewModel = StateObject(
            wrappedValue: GameInspectorViewModel(
                game: game,
                initialTab: initialTab,
                onOverridesChanged: onOverridesChanged
            )
        )
    }

    private var isCurrentlyPlaying: Bool {
        gameSession.isPlaying && gameSession.activeGame?.path == game.path
    }

    private var effectiveGraphicsAPI: Int {
        viewModel.overrides.graphicsAPI?.intValue ?? settingsStore.graphicsAPI
    }

    var body: some View {
        VStack(spacing: 0) {
            headerSection
                .padding(.horizontal, 20)
                .padding(.top, 18)
                .padding(.bottom, 12)

            Picker("", selection: $viewModel.selectedTab) {
                Text(l10n.strings.inspectorTabOverview).tag(InspectorTab.overview)
                Text(l10n.strings.inspectorTabSettings).tag(InspectorTab.settings)
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .padding(.horizontal, 20)
            .padding(.bottom, 12)

            Divider()

            ScrollView {
                Group {
                    if viewModel.selectedTab == .overview {
                        overviewTab
                    } else {
                        settingsTab
                    }
                }
                .padding(20)
            }

            Divider()

            footerBar
                .padding(.horizontal, 20)
                .padding(.vertical, 12)
        }
        .frame(width: 560, height: 560)
        .alert(l10n.strings.inspectorClearCacheAlertTitle, isPresented: $viewModel.isShowingClearCacheAlert) {
            Button(l10n.strings.cancel, role: .cancel) {}
            Button(l10n.strings.inspectorClearCacheConfirm, role: .destructive) {
                viewModel.clearShaderCache()
            }
        } message: {
            Text(
                l10n.clearCacheAlertMessage(
                    bytes: viewModel.pathsInfo.shaderCacheBytes,
                    count: viewModel.pathsInfo.shaderCacheFileCount
                )
            )
        }
    }

    // MARK: - Header

    private var headerTitle: String {
        let trimmed = game.title.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            return trimmed
        }
        return URL(fileURLWithPath: game.path).deletingPathExtension().lastPathComponent
    }

    private var headerSection: some View {
        HStack(alignment: .top, spacing: 14) {
            Group {
                if let icon {
                    Image(nsImage: icon)
                        .resizable()
                        .interpolation(.high)
                } else {
                    ZStack {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(Color.secondary.opacity(0.14))
                        Image(systemName: "gamecontroller.fill")
                            .font(.title2)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .frame(width: 48, height: 48)
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
            )

            VStack(alignment: .leading, spacing: 5) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(headerTitle)
                        .font(.headline)
                        .lineLimit(1)

                    if isCurrentlyPlaying {
                        Text(l10n.strings.inspectorRunningBadge)
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.green.opacity(0.16), in: Capsule())
                            .foregroundStyle(.green)
                    }
                }

                let subtitle = headerSubtitle
                if !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }

                HStack(spacing: 6) {
                    if let region = l10n.regionBadge(for: game.region) {
                        inspectorBadge(region, tint: .blue)
                    }

                    inspectorBadge(l10n.extensionBadge(for: game), tint: .secondary)

                    if game.fileSize > 0 {
                        inspectorBadge(l10n.formatByteCount(game.fileSize), tint: .secondary)
                    }

                    if game.titleID != 0 {
                        Button {
                            viewModel.copyTitleID()
                        } label: {
                            HStack(spacing: 4) {
                                Text(String(format: "%016llX", game.titleID))
                                    .font(.caption2.monospaced())
                                Image(systemName: viewModel.didCopyTitleID ? "checkmark" : "doc.on.doc")
                                    .font(.caption2)
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(Color.secondary.opacity(0.14), in: Capsule())
                            .foregroundStyle(viewModel.didCopyTitleID ? .green : .secondary)
                        }
                        .buttonStyle(.plain)
                        .help(l10n.strings.inspectorCopyTitleIDHelp)
                    }
                }
                .padding(.top, 2)
            }

            Spacer(minLength: 0)
        }
    }

    private var headerSubtitle: String {
        let trimmedLong = game.longTitle
            .replacingOccurrences(of: "\n", with: " · ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedPublisher = game.publisher.trimmingCharacters(in: .whitespacesAndNewlines)

        if !trimmedLong.isEmpty && !trimmedPublisher.isEmpty
            && trimmedLong.caseInsensitiveCompare(headerTitle) != .orderedSame {
            return "\(trimmedLong) — \(trimmedPublisher)"
        }
        if !trimmedLong.isEmpty
            && trimmedLong.caseInsensitiveCompare(headerTitle) != .orderedSame {
            return trimmedLong
        }
        return trimmedPublisher
    }

    private func inspectorBadge(_ label: String, tint: Color) -> some View {
        Text(label)
            .font(.caption2.weight(.medium))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(tint.opacity(0.14), in: Capsule())
            .foregroundStyle(tint == .secondary ? Color.secondary : tint)
    }

    // MARK: - Tab 1: Overview & Files

    private var overviewTab: some View {
        VStack(alignment: .leading, spacing: 18) {
            metadataSection

            if game.isApplication && game.titleID != 0 {
                foldersSection
                shaderCacheSection
            } else {
                homebrewNoticeSection
            }
        }
    }

    private var metadataSection: some View {
        GroupBox(l10n.strings.inspectorMetadataSection) {
            VStack(alignment: .leading, spacing: 10) {
                metadataRow(label: l10n.strings.titleIDLabel) {
                    if game.titleID != 0 {
                        HStack(spacing: 6) {
                            Text(String(format: "%016llX", game.titleID))
                                .font(.callout.monospaced())
                                .textSelection(.enabled)
                            Button {
                                viewModel.copyTitleID()
                            } label: {
                                Image(systemName: viewModel.didCopyTitleID ? "checkmark.circle.fill" : "doc.on.doc")
                                    .foregroundStyle(viewModel.didCopyTitleID ? .green : .secondary)
                            }
                            .buttonStyle(.borderless)
                            .help(l10n.strings.inspectorCopyTitleIDShortHelp)
                        }
                    } else {
                        Text(l10n.strings.inspectorNotPresentHomebrew)
                            .foregroundStyle(.secondary)
                    }
                }

                if game.extdataID != 0 {
                    metadataRow(label: l10n.strings.inspectorExtDataID) {
                        Text(String(format: "%016llX", game.extdataID))
                            .font(.callout.monospaced())
                            .textSelection(.enabled)
                    }
                }

                metadataRow(label: l10n.strings.inspectorFileSize) {
                    Text(game.fileSize > 0 ? l10n.formatByteCount(game.fileSize) : l10n.strings.unknown)
                }

                metadataRow(label: l10n.strings.inspectorLocation) {
                    Text(game.isInstalled ? l10n.strings.inspectorLocationInstalled : l10n.strings.inspectorLocationROMFile)
                }

                metadataRow(label: l10n.strings.inspectorFilePath) {
                    HStack(alignment: .center, spacing: 8) {
                        Text(game.path)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                            .truncationMode(.middle)
                            .textSelection(.enabled)

                        Spacer(minLength: 4)

                        Button(l10n.strings.revealInFinder) {
                            viewModel.revealROMInFinder()
                        }
                        .controlSize(.small)
                    }
                }
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func metadataRow<Content: View>(label: String, @ViewBuilder content: () -> Content) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(label)
                .font(.callout)
                .foregroundStyle(.secondary)
                .frame(width: 110, alignment: .leading)
            content()
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var foldersSection: some View {
        GroupBox(l10n.strings.inspectorFoldersSection) {
            VStack(alignment: .leading, spacing: 10) {
                folderActionRow(
                    title: l10n.strings.inspectorSaveDataFolder,
                    path: viewModel.pathsInfo.saveDataPath,
                    exists: viewModel.pathsInfo.saveDataExists,
                    statusWhenMissing: l10n.strings.inspectorFolderEmpty,
                    createIfMissing: false,
                    disableWhenMissing: true
                )

                if game.extdataID != 0 {
                    Divider()
                    folderActionRow(
                        title: l10n.strings.inspectorExtDataFolder,
                        path: viewModel.pathsInfo.extdataPath,
                        exists: viewModel.pathsInfo.extdataExists,
                        statusWhenMissing: l10n.strings.inspectorFolderEmpty,
                        createIfMissing: false,
                        disableWhenMissing: true
                    )
                }

                Divider()

                folderActionRow(
                    title: l10n.strings.inspectorModsFolder,
                    path: viewModel.pathsInfo.modsPath,
                    exists: viewModel.pathsInfo.modsExists,
                    statusWhenMissing: l10n.strings.inspectorFolderWillCreate,
                    createIfMissing: true,
                    disableWhenMissing: false
                )

                Divider()

                folderActionRow(
                    title: l10n.strings.inspectorCustomTexturesFolder,
                    path: viewModel.pathsInfo.customTexturesPath,
                    exists: viewModel.pathsInfo.customTexturesExists,
                    statusWhenMissing: l10n.strings.inspectorFolderWillCreate,
                    createIfMissing: true,
                    disableWhenMissing: false
                )
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func folderActionRow(
        title: String,
        path: String,
        exists: Bool,
        statusWhenMissing: String,
        createIfMissing: Bool,
        disableWhenMissing: Bool
    ) -> some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.callout.weight(.medium))
                    Text(exists ? l10n.strings.inspectorFolderExists : statusWhenMissing)
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(
                            (exists ? Color.green : Color.secondary).opacity(0.14),
                            in: Capsule()
                        )
                        .foregroundStyle(exists ? .green : .secondary)
                }

                Text(path)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }

            Spacer(minLength: 8)

            Button(l10n.strings.inspectorOpenFolder) {
                viewModel.openDirectory(path, createIfMissing: createIfMissing)
            }
            .controlSize(.small)
            .disabled(path.isEmpty || (disableWhenMissing && !exists))
        }
    }

    private var shaderCacheSection: some View {
        GroupBox(l10n.strings.inspectorShaderCacheSection) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        if viewModel.pathsInfo.shaderCacheFileCount > 0 {
                            Text(
                                l10n.cacheFilesSummary(
                                    bytes: viewModel.pathsInfo.shaderCacheBytes,
                                    count: viewModel.pathsInfo.shaderCacheFileCount
                                )
                            )
                            .font(.callout.weight(.medium))
                        } else {
                            Text(l10n.strings.inspectorNoCache)
                                .font(.callout.weight(.medium))
                                .foregroundStyle(.secondary)
                        }

                        Text(viewModel.pathsInfo.shaderCacheDirectory)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }

                    Spacer(minLength: 8)

                    Button(l10n.strings.inspectorClearShaderCache, role: .destructive) {
                        viewModel.isShowingClearCacheAlert = true
                    }
                    .controlSize(.small)
                    .disabled(viewModel.pathsInfo.shaderCacheFileCount == 0 || isCurrentlyPlaying)
                }

                if isCurrentlyPlaying {
                    Text(l10n.strings.inspectorClearCacheDisabledRunning)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else if let deletedCount = viewModel.deletedCacheFileCount {
                    Text(l10n.cacheClearedBanner(count: deletedCount))
                        .font(.caption)
                        .foregroundStyle(.green)
                }
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var homebrewNoticeSection: some View {
        GroupBox(l10n.strings.inspectorManagementSection) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "info.circle")
                    .foregroundStyle(.secondary)
                    .font(.title3)
                Text(l10n.strings.inspectorHomebrewOverviewNotice)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: - Tab 2: Per-Game Settings

    private var settingsTab: some View {
        VStack(alignment: .leading, spacing: 16) {
            if game.titleID == 0 {
                GroupBox {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: "slider.horizontal.3")
                            .foregroundStyle(.secondary)
                            .font(.title3)
                        Text(l10n.strings.inspectorHomebrewSettingsNotice)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                overridesHeaderBar

                if isCurrentlyPlaying {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "info.circle.fill")
                            .foregroundStyle(.blue)
                        Text(l10n.strings.inspectorLiveSettingsBanner)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.blue.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                }

                graphicsOverridesSection
                displayOverridesSection
                systemOverridesSection
            }
        }
    }

    private var overridesHeaderBar: some View {
        HStack {
            HStack(spacing: 6) {
                Circle()
                    .fill(viewModel.hasAnyOverride ? Color.accentColor : Color.secondary.opacity(0.4))
                    .frame(width: 8, height: 8)
                Text(
                    viewModel.hasAnyOverride
                        ? l10n.strings.inspectorUsingCustomOverrides
                        : l10n.strings.inspectorFollowingGlobal
                )
                .font(.callout.weight(.medium))
            }

            Spacer()

            Button(l10n.strings.inspectorResetAllToGlobal) {
                viewModel.resetAllOverrides()
            }
            .controlSize(.small)
            .disabled(!viewModel.hasAnyOverride)
        }
    }

    private var graphicsOverridesSection: some View {
        GroupBox(l10n.strings.inspectorGroupGraphics) {
            VStack(spacing: 10) {
                overrideIntPicker(
                    title: l10n.strings.settingsGraphicsAPI,
                    globalLabel: settingsStore.graphicsAPILabel,
                    current: viewModel.overrides.graphicsAPI,
                    choices: [(0, "Metal"), (1, "Vulkan"), (2, "Software")]
                ) { $0.graphicsAPI = $1 }

                Divider()

                overrideIntPicker(
                    title: l10n.strings.inspectorResolution,
                    globalLabel: settingsStore.resolutionStatusLabel,
                    current: viewModel.overrides.resolutionFactor,
                    choices: [(0, l10n.strings.auto), (1, "1×"), (2, "2×"), (3, "3×"), (4, "4×"), (5, "5×"), (6, "6×")]
                ) { $0.resolutionFactor = $1 }

                if effectiveGraphicsAPI == 0 {
                    Divider()

                    overrideBoolPicker(
                        title: l10n.strings.inspectorMetalFXUpscaling,
                        globalValue: settingsStore.enableMetalFXUpscaling,
                        current: viewModel.overrides.enableMetalFXUpscaling
                    ) { $0.enableMetalFXUpscaling = $1 }

                    Divider()

                    overrideBoolPicker(
                        title: l10n.strings.inspectorMetalFXFrameInterpolation,
                        globalValue: settingsStore.enableMetalFXFrameInterpolation,
                        current: viewModel.overrides.enableMetalFXFrameInterpolation
                    ) { $0.enableMetalFXFrameInterpolation = $1 }

                    Divider()

                    overrideBoolPicker(
                        title: l10n.strings.inspectorAsyncShadersMetal,
                        globalValue: settingsStore.metalAsyncShaderCompilation,
                        current: viewModel.overrides.metalAsyncShaderCompilation
                    ) { $0.metalAsyncShaderCompilation = $1 }
                } else if effectiveGraphicsAPI == 1 {
                    Divider()

                    overrideBoolPicker(
                        title: l10n.strings.inspectorAsyncShadersVulkan,
                        globalValue: settingsStore.vulkanAsyncShaderCompilation,
                        current: viewModel.overrides.vulkanAsyncShaderCompilation
                    ) { $0.vulkanAsyncShaderCompilation = $1 }
                }

                Divider()

                overrideIntPicker(
                    title: l10n.strings.settingsAnisotropicFiltering,
                    globalLabel: anisotropicLabel(for: settingsStore.anisotropicFiltering),
                    current: viewModel.overrides.anisotropicFiltering,
                    choices: [(0, "Auto (1×)"), (1, "2×"), (2, "4×"), (3, "8×"), (4, "16×")]
                ) { $0.anisotropicFiltering = $1 }

                Divider()

                overrideBoolPicker(
                    title: l10n.strings.inspectorDiskShaderCache,
                    globalValue: settingsStore.useDiskShaderCache,
                    current: viewModel.overrides.useDiskShaderCache
                ) { $0.useDiskShaderCache = $1 }

                Divider()

                overrideBoolPicker(
                    title: "VSync",
                    globalValue: settingsStore.useVSync,
                    current: viewModel.overrides.useVSync
                ) { $0.useVSync = $1 }

                Divider()

                overrideBoolPicker(
                    title: l10n.strings.inspectorCustomTextures,
                    globalValue: false,
                    current: viewModel.overrides.useCustomTextures
                ) { $0.useCustomTextures = $1 }
            }
            .padding(6)
        }
    }

    private var displayOverridesSection: some View {
        GroupBox(l10n.strings.inspectorGroupDisplay) {
            VStack(spacing: 10) {
                overrideIntPicker(
                    title: l10n.strings.settingsScreenLayout,
                    globalLabel: l10n.layoutTitle(for: settingsStore.layoutOption),
                    current: viewModel.overrides.layoutOption,
                    choices: SettingsStore.layoutChoices.map { ($0.id, $0.title(using: l10n)) }
                ) { $0.layoutOption = $1 }

                Divider()

                overrideBoolPicker(
                    title: l10n.strings.settingsSwapScreens,
                    globalValue: settingsStore.swapScreen,
                    current: viewModel.overrides.swapScreen
                ) { $0.swapScreen = $1 }
            }
            .padding(6)
        }
    }

    private var systemOverridesSection: some View {
        GroupBox(l10n.strings.inspectorGroupSystem) {
            VStack(spacing: 10) {
                overrideBoolPicker(
                    title: l10n.strings.settingsNew3DSMode,
                    globalValue: settingsStore.isNew3DS,
                    current: viewModel.overrides.isNew3DS
                ) { $0.isNew3DS = $1 }

                Divider()

                overrideIntPicker(
                    title: l10n.strings.inspectorRegion,
                    globalLabel: l10n.regionDisplayName(for: settingsStore.regionValue),
                    current: viewModel.overrides.regionValue,
                    choices: [-1, 0, 1, 2, 3, 4, 5, 6].map { ($0, l10n.regionDisplayName(for: $0)) }
                ) { $0.regionValue = $1 }

                Divider()

                overrideBoolPicker(
                    title: l10n.strings.inspectorFrameLimitEnabled,
                    globalValue: settingsStore.useFrameLimit,
                    current: viewModel.overrides.useFrameLimit
                ) { $0.useFrameLimit = $1 }

                Divider()

                frameLimitPercentControl
            }
            .padding(6)
        }
    }

    private var frameLimitPercentControl: some View {
        let isOverridden = viewModel.overrides.frameLimitPercent != nil
        let globalPercent = Int(settingsStore.frameLimitPercent.rounded())
        let effectivePercent = viewModel.overrides.frameLimitPercent?.intValue ?? globalPercent

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(l10n.strings.inspectorFrameLimitPercent)
                    .font(.callout)
                Spacer()
                Picker(
                    "",
                    selection: Binding<Int>(
                        get: { isOverridden ? 1 : 0 },
                        set: { mode in
                            viewModel.updateOverride { target in
                                if mode == 0 {
                                    target.frameLimitPercent = nil
                                } else if target.frameLimitPercent == nil {
                                    target.frameLimitPercent = NSNumber(value: globalPercent)
                                }
                            }
                        }
                    )
                ) {
                    Text(l10n.globalOption("\(globalPercent) %")).tag(0)
                    Text(l10n.strings.inspectorCustomValue).tag(1)
                }
                .labelsHidden()
                .frame(width: 210)
            }

            if isOverridden {
                HStack(spacing: 10) {
                    Slider(
                        value: Binding<Double>(
                            get: { Double(effectivePercent) },
                            set: { newValue in
                                let clamped = min(max(Int(newValue.rounded()), 10), 400)
                                viewModel.updateOverride { target in
                                    target.frameLimitPercent = NSNumber(value: clamped)
                                }
                            }
                        ),
                        in: 10...400,
                        step: 5
                    )
                    Text("\(effectivePercent) %")
                        .font(.callout.monospacedDigit())
                        .frame(width: 52, alignment: .trailing)
                }
            }
        }
    }

    private func overrideBoolPicker(
        title: String,
        globalValue: Bool,
        current: NSNumber?,
        assign: @escaping (FujiPerGameOverrides, NSNumber?) -> Void
    ) -> some View {
        let globalText = globalValue ? l10n.strings.enabled : l10n.strings.disabled
        return HStack {
            Text(title)
                .font(.callout)
            Spacer()
            Picker(
                "",
                selection: Binding<Int>(
                    get: {
                        guard let current else { return OverrideSentinel.global }
                        return current.boolValue ? 1 : 0
                    },
                    set: { newTag in
                        let value: NSNumber? = (newTag == OverrideSentinel.global)
                            ? nil
                            : NSNumber(value: newTag == 1)
                        viewModel.updateOverride { target in
                            assign(target, value)
                        }
                    }
                )
            ) {
                Text(l10n.globalOption(globalText)).tag(OverrideSentinel.global)
                Text(l10n.strings.enabled).tag(1)
                Text(l10n.strings.disabled).tag(0)
            }
            .labelsHidden()
            .frame(width: 210)
        }
    }

    private func overrideIntPicker(
        title: String,
        globalLabel: String,
        current: NSNumber?,
        choices: [(Int, String)],
        assign: @escaping (FujiPerGameOverrides, NSNumber?) -> Void
    ) -> some View {
        HStack {
            Text(title)
                .font(.callout)
            Spacer()
            Picker(
                "",
                selection: Binding<Int>(
                    get: { current?.intValue ?? OverrideSentinel.global },
                    set: { newTag in
                        let value: NSNumber? = (newTag == OverrideSentinel.global)
                            ? nil
                            : NSNumber(value: newTag)
                        viewModel.updateOverride { target in
                            assign(target, value)
                        }
                    }
                )
            ) {
                Text(l10n.globalOption(globalLabel)).tag(OverrideSentinel.global)
                ForEach(choices, id: \.0) { choice in
                    Text(choice.1).tag(choice.0)
                }
            }
            .labelsHidden()
            .frame(width: 210)
        }
    }

    // MARK: - Footer

    private var footerBar: some View {
        HStack {
            if game.titleID != 0 {
                Text(l10n.strings.inspectorAutoSaveFooter)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button(l10n.strings.done) {
                dismiss()
            }
            .keyboardShortcut(.defaultAction)
        }
    }

    // MARK: - Helpers

    private func anisotropicLabel(for value: Int) -> String {
        switch value {
        case 1: return "2×"
        case 2: return "4×"
        case 3: return "8×"
        case 4: return "16×"
        default: return "Auto (1×)"
        }
    }
}
