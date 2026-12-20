// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import Combine
import SwiftUI
import UniformTypeIdentifiers

extension FujiGameMetadata: @unchecked Sendable {}

enum LibraryViewMode: String, CaseIterable, Identifiable {
    case list
    case grid

    var id: String { rawValue }
}

enum LibrarySortOrder: String, CaseIterable, Identifiable {
    case title = "Name"
    case region = "Region"
    case size = "Size"

    var id: String { rawValue }
}

@MainActor
final class LibraryStore: ObservableObject {
    private static let directoriesKey = "fuji.library.romDirectories"
    private static let didImportQtKey = "fuji.library.didAttemptQtConfigImport"
    private static let includeInstalledKey = "fuji.library.includeInstalled"
    private static let viewModeKey = "fuji.library.viewMode"

    @Published var romDirectories: [String]
    @Published var includeInstalled: Bool {
        didSet {
            guard isInitialized else { return }
            UserDefaults.standard.set(includeInstalled, forKey: Self.includeInstalledKey)
            if oldValue != includeInstalled {
                refresh()
            }
        }
    }
    @Published var viewMode: LibraryViewMode {
        didSet {
            guard isInitialized else { return }
            UserDefaults.standard.set(viewMode.rawValue, forKey: Self.viewModeKey)
        }
    }
    @Published private(set) var games: [FujiGameMetadata] = []
    @Published private(set) var isScanning = false
    @Published private(set) var isInstallingCIA = false
    @Published private(set) var ciaInstallFileName = ""
    @Published private(set) var ciaInstallProgress: Double = 0.0
    @Published var ciaAlertTitle: String?
    @Published var ciaAlertMessage: String?
    @Published var searchText = ""
    @Published var sortOrder: LibrarySortOrder = .title
    @Published private(set) var overriddenTitleIDs: Set<UInt64> = []

    private var iconCache: [String: NSImage] = [:]
    private var isInitialized = false

    init() {
        let defaults = UserDefaults.standard
        let existingDirsObj = defaults.object(forKey: Self.directoriesKey)
        let savedDirs = defaults.stringArray(forKey: Self.directoriesKey) ?? []
        let didImportQt = defaults.bool(forKey: Self.didImportQtKey)

        if existingDirsObj == nil && !didImportQt {
            let imported = Self.importQtConfigDirectories()
            defaults.set(true, forKey: Self.didImportQtKey)
            if !imported.isEmpty {
                defaults.set(imported, forKey: Self.directoriesKey)
            }
            self.romDirectories = imported
        } else {
            self.romDirectories = savedDirs
        }

        if defaults.object(forKey: Self.includeInstalledKey) == nil {
            self.includeInstalled = true
        } else {
            self.includeInstalled = defaults.bool(forKey: Self.includeInstalledKey)
        }

        if let rawMode = defaults.string(forKey: Self.viewModeKey),
           let parsedMode = LibraryViewMode(rawValue: rawMode) {
            self.viewMode = parsedMode
        } else {
            self.viewMode = .list
        }

        self.isInitialized = true
    }

    func refresh() {
        if isScanning || FujiCoreController.shared().isRunning() {
            return
        }
        isScanning = true
        let dirs = romDirectories
        let installed = includeInstalled

        FujiCoreController.shared().scanDirectories(dirs, includeInstalled: installed) { [weak self] scanned in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.games = scanned
                self.refreshPerGameOverrideFlags()
                self.rebuildIconCache(for: scanned)
                self.isScanning = false
            }
        }
    }

    func refreshPerGameOverrideFlags() {
        let controller = FujiCoreController.shared()
        var active = Set<UInt64>()
        for game in games where game.titleID != 0 {
            if controller.hasPerGameOverrides(forTitleID: game.titleID) {
                active.insert(game.titleID)
            }
        }
        overriddenTitleIDs = active
    }

    func hasPerGameOverrides(for game: FujiGameMetadata) -> Bool {
        game.titleID != 0 && overriddenTitleIDs.contains(game.titleID)
    }

    func addDirectories(_ urls: [URL]) {
        var added = false
        for url in urls where url.hasDirectoryPath {
            let path = url.standardizedFileURL.path
            if !romDirectories.contains(path) {
                romDirectories.append(path)
                added = true
            }
        }
        if added {
            UserDefaults.standard.set(romDirectories, forKey: Self.directoriesKey)
            refresh()
        }
    }

    func removeDirectory(_ path: String) {
        romDirectories.removeAll { $0 == path }
        UserDefaults.standard.set(romDirectories, forKey: Self.directoriesKey)
        refresh()
    }

    func promptAddFolder() {
        let strings = LocalizationStore.shared.strings
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = true
        panel.prompt = strings.promptAddFolderButton
        panel.message = strings.promptAddFolderMessage
        if panel.runModal() == .OK {
            addDirectories(panel.urls)
        }
    }

    func promptOpenROM(completion: @escaping (FujiGameMetadata) -> Void) {
        let strings = LocalizationStore.shared.strings
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.prompt = strings.promptOpenROMButton
        let extensions = ["3ds", "cci", "zcci", "bcci", "cxi", "app", "zcxi", "bcxi", "3dsx", "z3dsx", "elf", "axf"]
        panel.allowedContentTypes = extensions.compactMap { UTType(filenameExtension: $0) }
        if panel.runModal() == .OK, let url = panel.url {
            let game = games.first(where: { $0.path == url.path })
                ?? FujiCoreController.shared().metadata(forROMPath: url.path)
            completion(game)
        }
    }

    func promptInstallCIA() {
        guard !isInstallingCIA else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isInstallingCIA else { return }
            let strings = LocalizationStore.shared.strings
            let panel = NSOpenPanel()
            panel.canChooseDirectories = false
            panel.canChooseFiles = true
            panel.allowsMultipleSelection = true
            panel.prompt = strings.toolbarInstallCIA
            let extensions = ["cia", "bcia", "zcia"]
            panel.allowedContentTypes = extensions.compactMap { UTType(filenameExtension: $0) }
            panel.begin { [weak self] response in
                guard response == .OK, !panel.urls.isEmpty else { return }
                let urls = panel.urls
                Task { @MainActor [weak self] in
                    self?.installCIAFiles(urls)
                }
            }
        }
    }

    func installCIAFiles(_ urls: [URL]) {
        guard !isInstallingCIA, !urls.isEmpty else { return }
        let strings = LocalizationStore.shared.strings
        isInstallingCIA = true
        ciaInstallFileName = urls[0].lastPathComponent
        ciaInstallProgress = 0.0

        let paths = urls.map(\.path)
        FujiCoreController.shared().installCIAFiles(
            atPaths: paths,
            progressHandler: { [weak self] fileName, progress in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.ciaInstallFileName = fileName
                    self.ciaInstallProgress = progress
                }
            },
            completion: { [weak self] status, failedFiles in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.isInstallingCIA = false
                    self.ciaInstallProgress = 0.0
                    self.ciaInstallFileName = ""

                    switch status {
                    case .success:
                        self.ciaAlertTitle = strings.ciaInstallSuccessTitle
                        self.ciaAlertMessage = strings.ciaInstallSuccessMessage
                        self.refresh()
                    case .encrypted:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorEncrypted, failedFiles)
                    case .invalid:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorInvalid, failedFiles)
                    case .failedToOpenFile:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorOpenFailed, failedFiles)
                    case .fileNotFound:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorNotFound, failedFiles)
                    case .busy:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = strings.ciaInstallErrorBusy
                    case .aborted, .cannotCheckBundle:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorAborted, failedFiles)
                    @unknown default:
                        self.ciaAlertTitle = strings.ciaInstallErrorTitle
                        self.ciaAlertMessage = self.formatCIAFailure(strings.ciaInstallErrorAborted, failedFiles)
                    }
                }
            }
        )
    }

    private func formatCIAFailure(_ base: String, _ failedFiles: [String]) -> String {
        guard !failedFiles.isEmpty else { return base }
        return "\(base)\n\n\(failedFiles.joined(separator: "\n"))"
    }

    func filteredGames() -> [FujiGameMetadata] {
        var list = games

        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !query.isEmpty {
            list = list.filter {
                $0.title.localizedCaseInsensitiveContains(query) ||
                $0.longTitle.localizedCaseInsensitiveContains(query) ||
                $0.publisher.localizedCaseInsensitiveContains(query) ||
                String(format: "%016llX", $0.titleID).localizedCaseInsensitiveContains(query)
            }
        }

        switch sortOrder {
        case .title:
            list.sort { $0.title.localizedCaseInsensitiveCompare($1.title) == .orderedAscending }
        case .region:
            list.sort {
                let cmp = $0.region.localizedCaseInsensitiveCompare($1.region)
                if cmp == .orderedSame {
                    return $0.title.localizedCaseInsensitiveCompare($1.title) == .orderedAscending
                }
                return cmp == .orderedAscending
            }
        case .size:
            list.sort { $0.fileSize > $1.fileSize }
        }

        return list
    }

    func iconImage(for game: FujiGameMetadata) -> NSImage? {
        iconCache[game.path]
    }

    private func rebuildIconCache(for items: [FujiGameMetadata]) {
        var updated: [String: NSImage] = [:]
        for item in items {
            if let existing = iconCache[item.path] {
                updated[item.path] = existing
            } else if let rgba = item.iconRGBA, let image = Self.makeNSImage(fromRGBA48: rgba) {
                updated[item.path] = image
            }
        }
        iconCache = updated
    }

    private static func makeNSImage(fromRGBA48 data: Data) -> NSImage? {
        let width = 48
        let height = 48
        guard data.count == width * height * 4 else { return nil }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        ) else {
            return nil
        }
        return NSImage(cgImage: cgImage, size: NSSize(width: width, height: height))
    }

    private static func importQtConfigDirectories() -> [String] {
        let baseDir: String
        if let userDir = FujiCoreController.shared().defaultUserDirectoryPath(), !userDir.isEmpty {
            baseDir = userDir
        } else {
            baseDir = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/Azahar")
                .path
        }

        let iniURL = URL(fileURLWithPath: baseDir).appendingPathComponent("config/qt-config.ini")
        guard let contents = try? String(contentsOf: iniURL, encoding: .utf8) else {
            return []
        }

        return parseQtConfigGameDirectories(from: contents)
    }

    static func parseQtConfigGameDirectories(from iniContents: String) -> [String] {
        var result: [String] = []
        var seen = Set<String>()
        var inUISection = false
        let fileManager = FileManager.default

        iniContents.enumerateLines { rawLine, _ in
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix("#") || line.hasPrefix(";") {
                return
            }
            if line.hasPrefix("[") && line.hasSuffix("]") {
                inUISection = (line == "[UI]")
                return
            }
            guard inUISection, let eqIndex = line.firstIndex(of: "=") else {
                return
            }

            let key = String(line[..<eqIndex]).trimmingCharacters(in: .whitespaces)
            let isGameDirPath =
                (key.hasPrefix("Paths\\gamedirs\\") && key.hasSuffix("\\path")) ||
                (key.hasPrefix("Paths/gamedirs/") && key.hasSuffix("/path"))
            guard isGameDirPath else { return }

            var value = String(line[line.index(after: eqIndex)...]).trimmingCharacters(in: .whitespaces)
            if value.hasPrefix("\"") && value.hasSuffix("\"") && value.count >= 2 {
                value = String(value.dropFirst().dropLast())
                value = value.replacingOccurrences(of: "\\\"", with: "\"")
                value = value.replacingOccurrences(of: "\\\\", with: "\\")
            }

            if value.isEmpty || value == "." || value == "INSTALLED" || value == "SYSTEM" {
                return
            }

            let expanded = (value as NSString).expandingTildeInPath
            var isDir: ObjCBool = false
            guard fileManager.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue else {
                return
            }

            let standardized = URL(fileURLWithPath: expanded).standardizedFileURL.path
            if seen.insert(standardized).inserted {
                result.append(standardized)
            }
        }

        return result
    }
}

private struct GameListRowView: View {
    let game: FujiGameMetadata
    let icon: NSImage?
    let isAlternate: Bool
    let isCurrentlyPlaying: Bool
    let hasPerGameOverrides: Bool
    let onLaunch: () -> Void
    let onInspect: (InspectorTab) -> Void
    let onManageFolders: () -> Void

    @ObservedObject private var l10n = LocalizationStore.shared
    @ViewState private var isHovered = false

    var body: some View {
        HStack(spacing: 14) {
            Group {
                if let icon {
                    Image(nsImage: icon)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: 48, height: 48)
                        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                        .shadow(color: .black.opacity(0.22), radius: 3, y: 1.5)
                } else {
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .fill(Color.primary.opacity(0.06))
                        .frame(width: 48, height: 48)
                        .overlay {
                            Image(systemName: "gamecontroller.fill")
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(.secondary)
                        }
                }
            }

            VStack(alignment: .leading, spacing: 3) {
                Text(game.title)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.primary)
                    .lineLimit(1)

                Text(l10n.listSubtitle(for: game))
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: 12)

            HStack(spacing: 6) {
                if hasPerGameOverrides {
                    Image(systemName: "slider.horizontal.3")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(Color.accentColor)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(Color.accentColor.opacity(0.14), in: Capsule())
                        .help(l10n.strings.badgeCustomSettingsHelp)
                }
                if let region = l10n.regionBadge(for: game.region) {
                    Text(region)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(Color.secondary.opacity(0.12)))
                        .lineLimit(1)
                }

                Text(l10n.extensionBadge(for: game))
                    .font(.system(size: 11, weight: .medium).monospaced())
                    .foregroundStyle(game.isInstalled ? Color.accentColor : Color.secondary)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(
                        Capsule().fill(
                            game.isInstalled
                                ? Color.accentColor.opacity(0.12)
                                : Color.secondary.opacity(0.10)
                        )
                    )
                    .lineLimit(1)
            }

            Button(action: onLaunch) {
                Image(systemName: isCurrentlyPlaying ? "waveform" : "play.fill")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 26, height: 26)
                    .background(Circle().fill(Color.accentColor))
            }
            .buttonStyle(.plain)
            .opacity(isHovered || isCurrentlyPlaying ? 1.0 : 0.0)
            .scaleEffect(isHovered || isCurrentlyPlaying ? 1.0 : 0.85)
            .animation(.easeOut(duration: 0.14), value: isHovered)
            .help(l10n.strings.actionPlay)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .frame(minHeight: 60)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(rowBackground)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(
                    isCurrentlyPlaying ? Color.accentColor.opacity(0.45) : Color.clear,
                    lineWidth: 1
                )
        )
        .contentShape(Rectangle())
        .onHover { hovering in
            isHovered = hovering
        }
        .onTapGesture(count: 2, perform: onLaunch)
        .contextMenu {
            GameContextMenu(
                game: game,
                onLaunch: onLaunch,
                onInspect: onInspect,
                onManageFolders: onManageFolders
            )
        }
    }

    private var rowBackground: Color {
        if isCurrentlyPlaying {
            return Color.accentColor.opacity(0.10)
        }
        if isHovered {
            return Color.primary.opacity(0.06)
        }
        return isAlternate ? Color.primary.opacity(0.025) : Color.clear
    }
}

private struct GameTileView: View {
    let game: FujiGameMetadata
    let icon: NSImage?
    let isCurrentlyPlaying: Bool
    let hasPerGameOverrides: Bool
    let onLaunch: () -> Void
    let onInspect: (InspectorTab) -> Void
    let onManageFolders: () -> Void

    @ObservedObject private var l10n = LocalizationStore.shared
    @ViewState private var isHovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ZStack(alignment: .bottomTrailing) {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [
                                Color.primary.opacity(0.06),
                                Color.primary.opacity(0.02),
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(height: 112)
                    .overlay {
                        if let icon {
                            Image(nsImage: icon)
                                .resizable()
                                .interpolation(.high)
                                .frame(width: 72, height: 72)
                                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                                .shadow(color: .black.opacity(0.26), radius: 6, y: 3)
                        } else {
                            Image(systemName: "gamecontroller.fill")
                                .font(.system(size: 34, weight: .semibold))
                                .foregroundStyle(.secondary)
                        }
                    }

                if isHovered || isCurrentlyPlaying {
                    Button(action: onLaunch) {
                        Image(systemName: isCurrentlyPlaying ? "waveform" : "play.fill")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(Circle().fill(Color.accentColor))
                            .shadow(radius: 4, y: 2)
                    }
                    .buttonStyle(.plain)
                    .padding(8)
                    .transition(.scale.combined(with: .opacity))
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(game.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.primary)
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)

                if !game.publisher.isEmpty {
                    Text(game.publisher)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                HStack(spacing: 5) {
                    if hasPerGameOverrides {
                        Image(systemName: "slider.horizontal.3")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(Color.accentColor)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.14), in: Capsule())
                            .help(l10n.strings.badgeCustomSettingsHelp)
                    }
                    if let region = l10n.regionBadge(for: game.region) {
                        Text(region)
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(Color.secondary.opacity(0.14)))
                            .lineLimit(1)
                    }

                    Text(l10n.extensionBadge(for: game))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                .padding(.top, 2)
            }

            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(maxWidth: .infinity, minHeight: 205, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor).opacity(isHovered ? 0.95 : 0.72))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(
                    isCurrentlyPlaying ? Color.accentColor.opacity(0.75) : Color.primary.opacity(isHovered ? 0.18 : 0.08),
                    lineWidth: isCurrentlyPlaying ? 1.5 : 1
                )
        )
        .shadow(color: .black.opacity(isHovered ? 0.14 : 0.05), radius: isHovered ? 10 : 4, y: isHovered ? 4 : 2)
        .scaleEffect(isHovered ? 1.015 : 1.0)
        .animation(.easeOut(duration: 0.15), value: isHovered)
        .onHover { hovering in
            isHovered = hovering
        }
        .onTapGesture(count: 2, perform: onLaunch)
        .contextMenu {
            GameContextMenu(
                game: game,
                onLaunch: onLaunch,
                onInspect: onInspect,
                onManageFolders: onManageFolders
            )
        }
    }
}

private struct GameContextMenu: View {
    let game: FujiGameMetadata
    let onLaunch: () -> Void
    let onInspect: (InspectorTab) -> Void
    let onManageFolders: () -> Void

    @ObservedObject private var l10n = LocalizationStore.shared

    var body: some View {
        Button(l10n.strings.actionPlay) {
            onLaunch()
        }

        Divider()

        Button(l10n.strings.contextGameDetails) {
            onInspect(.overview)
        }
        Button(l10n.strings.contextGameSettings) {
            onInspect(.settings)
        }
        .disabled(game.titleID == 0)

        Divider()

        Button(l10n.strings.revealInFinder) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: game.path)])
        }

        if game.isApplication && game.titleID != 0 {
            let pathsInfo = FujiCoreController.shared().pathsInfo(
                forTitleID: game.titleID,
                extdataID: game.extdataID
            )
            Menu(l10n.strings.contextGameFoldersMenu) {
                if pathsInfo.saveDataExists {
                    Button(l10n.strings.contextOpenSaveFolder) {
                        _ = FujiCoreController.shared().ensureAndRevealDirectory(
                            atPath: pathsInfo.saveDataPath,
                            createIfMissing: false
                        )
                    }
                }
                if game.extdataID != 0 && pathsInfo.extdataExists {
                    Button(l10n.strings.contextOpenExtDataFolder) {
                        _ = FujiCoreController.shared().ensureAndRevealDirectory(
                            atPath: pathsInfo.extdataPath,
                            createIfMissing: false
                        )
                    }
                }
                Button(l10n.strings.contextOpenModsFolder) {
                    _ = FujiCoreController.shared().ensureAndRevealDirectory(
                        atPath: pathsInfo.modsPath,
                        createIfMissing: true
                    )
                }
                Button(l10n.strings.contextOpenCustomTexturesFolder) {
                    _ = FujiCoreController.shared().ensureAndRevealDirectory(
                        atPath: pathsInfo.customTexturesPath,
                        createIfMissing: true
                    )
                }
            }
        }

        Divider()

        Button(l10n.strings.contextManageROMFolders) {
            onManageFolders()
        }

        if game.titleID != 0 {
            Divider()
            Text(String(format: "%@: %016llX", l10n.strings.titleIDLabel, game.titleID))
        }
    }
}

private struct ManageFoldersSheet: View {
    @ObservedObject var libraryStore: LibraryStore
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject private var l10n = LocalizationStore.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(l10n.strings.manageFoldersTitle)
                        .font(.headline)
                    Text(l10n.strings.manageFoldersSubtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            List {
                if libraryStore.romDirectories.isEmpty {
                    Text(l10n.strings.manageFoldersEmpty)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(libraryStore.romDirectories, id: \.self) { dir in
                        HStack(spacing: 10) {
                            Image(systemName: "folder.fill")
                                .foregroundStyle(Color.accentColor)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(URL(fileURLWithPath: dir).lastPathComponent)
                                    .font(.body)
                                    .lineLimit(1)
                                Text(dir)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer()
                            Button {
                                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: dir)])
                            } label: {
                                Image(systemName: "arrow.up.right.square")
                            }
                            .buttonStyle(.borderless)
                            .help(l10n.strings.revealInFinder)

                            Button {
                                libraryStore.removeDirectory(dir)
                            } label: {
                                Image(systemName: "trash")
                                    .foregroundStyle(.red)
                            }
                            .buttonStyle(.borderless)
                            .disabled(libraryStore.isScanning || gameSession.isPlaying)
                            .help(l10n.strings.settingsRemoveFolderHelp)
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
            .listStyle(.inset(alternatesRowBackgrounds: true))
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

            Toggle(l10n.strings.toggleShowInstalledSDMCLong, isOn: $libraryStore.includeInstalled)
                .disabled(libraryStore.isScanning || gameSession.isPlaying)

            HStack {
                Button {
                    libraryStore.promptAddFolder()
                } label: {
                    Label(l10n.strings.buttonAddFolder, systemImage: "folder.badge.plus")
                }
                .disabled(libraryStore.isScanning || gameSession.isPlaying)

                Spacer()

                Button(l10n.strings.done) {
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(18)
        .frame(width: 500, height: 360)
    }
}

private enum ActiveLibrarySheet: Identifiable {
    case manageFolders
    case gameInspector(FujiGameMetadata, initialTab: InspectorTab)

    var id: String {
        switch self {
        case .manageFolders:
            return "manage-folders"
        case let .gameInspector(game, initialTab):
            return "inspector-\(game.path)-\(initialTab.rawValue)"
        }
    }
}

struct LibraryView: View {
    @ObservedObject var libraryStore: LibraryStore
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject private var l10n = LocalizationStore.shared

    @Environment(\.openSettings) private var openSettings
    @ViewState private var activeSheet: ActiveLibrarySheet?

    private let columns = [
        GridItem(.adaptive(minimum: 164, maximum: 204), spacing: 18)
    ]

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                detailContent
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                statusBar
            }
            .navigationTitle("Azahar Fuji")
            .navigationSubtitle("")
            .searchable(
                text: $libraryStore.searchText,
                placement: .toolbar,
                prompt: l10n.strings.searchPrompt
            )
            .toolbar {
                ToolbarItemGroup(placement: .navigation) {
                    Button {
                        libraryStore.promptAddFolder()
                    } label: {
                        Label(l10n.strings.toolbarAddFolder, systemImage: "folder.badge.plus")
                    }
                    .help(l10n.strings.toolbarAddFolderHelp)

                    Button {
                        libraryStore.promptOpenROM { game in
                            gameSession.launchGame(game)
                        }
                    } label: {
                        Label(l10n.strings.toolbarOpenROM, systemImage: "doc")
                    }
                    .help(l10n.strings.toolbarOpenROMHelp)

                    Button {
                        libraryStore.promptInstallCIA()
                    } label: {
                        Label(l10n.strings.toolbarInstallCIA, systemImage: "square.and.arrow.down")
                    }
                    .disabled(libraryStore.isInstallingCIA || gameSession.isPlaying)
                    .help(l10n.strings.toolbarInstallCIAHelp)
                }

                ToolbarItemGroup(placement: .primaryAction) {
                    Picker(l10n.strings.toolbarViewMode, selection: $libraryStore.viewMode) {
                        Image(systemName: "list.bullet")
                            .tag(LibraryViewMode.list)
                        Image(systemName: "square.grid.2x2")
                            .tag(LibraryViewMode.grid)
                    }
                    .pickerStyle(.segmented)
                    .help(l10n.strings.toolbarViewModeHelp)

                    Button {
                        openSettings()
                    } label: {
                        Label(l10n.strings.settings, systemImage: "gearshape")
                    }
                    .help(l10n.strings.toolbarSettingsHelp)
                }
            }
        }
        .onAppear {
            if libraryStore.games.isEmpty {
                libraryStore.refresh()
            }
        }
        .sheet(item: $activeSheet, onDismiss: {
            libraryStore.refreshPerGameOverrideFlags()
        }) { sheet in
            switch sheet {
            case .manageFolders:
                ManageFoldersSheet(libraryStore: libraryStore, gameSession: gameSession)
            case let .gameInspector(game, initialTab):
                GameInspectorSheet(
                    game: game,
                    icon: libraryStore.iconImage(for: game),
                    initialTab: initialTab,
                    settingsStore: settingsStore,
                    gameSession: gameSession,
                    onOverridesChanged: {
                        libraryStore.refreshPerGameOverrideFlags()
                    }
                )
            }
        }
        .alert(
            libraryStore.ciaAlertTitle ?? "",
            isPresented: Binding(
                get: { libraryStore.ciaAlertTitle != nil },
                set: { if !$0 { libraryStore.ciaAlertTitle = nil; libraryStore.ciaAlertMessage = nil } }
            )
        ) {
            Button(l10n.strings.ok, role: .cancel) {
                libraryStore.ciaAlertTitle = nil
                libraryStore.ciaAlertMessage = nil
            }
        } message: {
            Text(libraryStore.ciaAlertMessage ?? "")
        }
    }

    @ViewBuilder
    private var detailContent: some View {
        let filtered = libraryStore.filteredGames()
        if filtered.isEmpty {
            VStack(spacing: 16) {
                if libraryStore.isScanning && libraryStore.searchText.isEmpty {
                    ProgressView()
                        .controlSize(.large)
                } else {
                    Image(systemName: libraryStore.searchText.isEmpty ? "gamecontroller.fill" : "magnifyingglass")
                        .font(.system(size: 50, weight: .semibold))
                        .foregroundStyle(.secondary)
                }

                Text(emptyHeadline)
                    .font(.title2.weight(.semibold))

                Text(emptySubtitle)
                    .font(.body)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)

                if !libraryStore.searchText.isEmpty {
                    Button(l10n.strings.buttonResetSearch) {
                        libraryStore.searchText = ""
                    }
                    .buttonStyle(.bordered)
                } else if !libraryStore.isScanning {
                    HStack(spacing: 12) {
                        Button {
                            libraryStore.promptAddFolder()
                        } label: {
                            Label(l10n.strings.buttonSelectROMFolder, systemImage: "folder.badge.plus")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)

                        Button {
                            libraryStore.promptOpenROM { game in
                                gameSession.launchGame(game)
                            }
                        } label: {
                            Label(l10n.strings.buttonOpenSingleROM, systemImage: "doc")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                    }
                    .padding(.top, 4)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(32)
        } else {
            ScrollView {
                switch libraryStore.viewMode {
                case .list:
                    LazyVStack(spacing: 2) {
                        ForEach(Array(filtered.enumerated()), id: \.element.path) { index, game in
                            GameListRowView(
                                game: game,
                                icon: libraryStore.iconImage(for: game),
                                isAlternate: index % 2 == 1,
                                isCurrentlyPlaying: gameSession.activeGame?.path == game.path,
                                hasPerGameOverrides: libraryStore.hasPerGameOverrides(for: game),
                                onLaunch: {
                                    gameSession.launchGame(game)
                                },
                                onInspect: { tab in
                                    activeSheet = .gameInspector(game, initialTab: tab)
                                },
                                onManageFolders: {
                                    activeSheet = .manageFolders
                                }
                            )
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)

                case .grid:
                    LazyVGrid(columns: columns, spacing: 18) {
                        ForEach(filtered, id: \.path) { game in
                            GameTileView(
                                game: game,
                                icon: libraryStore.iconImage(for: game),
                                isCurrentlyPlaying: gameSession.activeGame?.path == game.path,
                                hasPerGameOverrides: libraryStore.hasPerGameOverrides(for: game),
                                onLaunch: {
                                    gameSession.launchGame(game)
                                },
                                onInspect: { tab in
                                    activeSheet = .gameInspector(game, initialTab: tab)
                                },
                                onManageFolders: {
                                    activeSheet = .manageFolders
                                }
                            )
                        }
                    }
                    .padding(.horizontal, 22)
                    .padding(.vertical, 18)
                }
            }
        }
    }

    private var statusBar: some View {
        VStack(spacing: 0) {
            Divider()

            HStack(spacing: 10) {
                HStack(spacing: 8) {
                    if libraryStore.isInstallingCIA {
                        ProgressView(value: libraryStore.ciaInstallProgress, total: 1.0)
                            .progressViewStyle(.linear)
                            .frame(width: 90)
                            .animation(nil, value: libraryStore.ciaInstallProgress)
                        Text("\(l10n.strings.ciaInstallingPrefix) \(libraryStore.ciaInstallFileName)… \(Int(libraryStore.ciaInstallProgress * 100))%")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                            .lineLimit(1)
                    } else if libraryStore.isScanning {
                        ProgressView()
                            .controlSize(.small)
                    }

                    if !libraryStore.isInstallingCIA {
                        Text(statusBarCountText)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .monospacedDigit()

                        Text("·")
                            .font(.caption)
                            .foregroundStyle(.tertiary)

                        Button(l10n.strings.statusManageFolders) {
                            activeSheet = .manageFolders
                        }
                        .buttonStyle(.plain)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(Color.accentColor)
                    }
                }

                Spacer(minLength: 12)

                Button {
                    settingsStore.selectedCategory = .graphics
                    openSettings()
                } label: {
                    HStack(spacing: 5) {
                        ForEach(settingsStore.rendererStatusPills, id: \.self) { pill in
                            Text(pill)
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(pill == "MetalFX" ? Color.accentColor : Color.secondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(
                                    Capsule()
                                        .fill(
                                            pill == "MetalFX"
                                                ? Color.accentColor.opacity(0.14)
                                                : Color.primary.opacity(0.06)
                                        )
                                )
                                .overlay(
                                    Capsule()
                                        .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5)
                                )
                        }
                    }
                    .padding(.horizontal, 4)
                    .padding(.vertical, 2)
                    .modifier(LiquidGlassCapsuleModifier())
                }
                .buttonStyle(.plain)
                .help(l10n.strings.statusOpenGraphicsSettingsHelp)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background(.regularMaterial)
        }
    }

    private var statusBarCountText: String {
        l10n.gamesCountText(
            total: libraryStore.games.count,
            filtered: libraryStore.filteredGames().count,
            isSearching: !libraryStore.searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            isScanning: libraryStore.isScanning
        )
    }

    private var emptyHeadline: String {
        if libraryStore.isScanning {
            return l10n.strings.emptyScanningHeadline
        }
        if !libraryStore.searchText.isEmpty {
            return l10n.strings.emptySearchHeadline
        }
        return l10n.strings.emptyLibraryHeadline
    }

    private var emptySubtitle: String {
        if !libraryStore.searchText.isEmpty {
            return l10n.strings.emptySearchSubtitle
        }
        return l10n.strings.emptyLibrarySubtitle
    }
}
