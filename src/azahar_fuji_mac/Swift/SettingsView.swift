// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private struct SettingsSidebarRow: View {
    let category: SettingsCategory
    let title: String
    let isSelected: Bool
    let action: () -> Void

    @ViewState private var isHovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(category.badgeColor.gradient)
                        .frame(width: 22, height: 22)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(.white.opacity(0.22), lineWidth: 0.5)
                        )
                    Image(systemName: category.symbolName)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white)
                }

                Text(title)
                    .font(.system(size: 13, weight: isSelected ? .semibold : .regular))
                    .foregroundStyle(.primary)

                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(
                        isSelected
                            ? Color.accentColor.opacity(0.16)
                            : (isHovered ? Color.primary.opacity(0.05) : Color.clear)
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(
                        isSelected ? Color.accentColor.opacity(0.28) : Color.clear,
                        lineWidth: 0.75
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            isHovered = hovering
        }
    }
}

struct SettingsView: View {
    @ObservedObject var settingsStore: SettingsStore
    @ObservedObject var libraryStore: LibraryStore
    @ObservedObject var gameSession: GameSessionStore
    @ObservedObject private var l10n = LocalizationStore.shared

    var body: some View {
        VStack(spacing: 0) {
            Divider()

            HStack(spacing: 0) {
                sidebar
                    .frame(width: 175)
                    .frame(maxHeight: .infinity, alignment: .top)
                    .background(Color(nsColor: .controlBackgroundColor).opacity(0.45))

                Divider()

                detailPane
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(width: 680, height: 500)
        .onAppear {
            settingsStore.refreshGamepadStatus()
        }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(SettingsCategory.allCases) { category in
                SettingsSidebarRow(
                    category: category,
                    title: category.title(using: l10n),
                    isSelected: settingsStore.selectedCategory == category
                ) {
                    settingsStore.selectedCategory = category
                    if category == .controls {
                        settingsStore.refreshGamepadStatus()
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 10)
        .padding(.top, 14)
        .padding(.bottom, 12)
    }

    @ViewBuilder
    private var detailPane: some View {
        switch settingsStore.selectedCategory {
        case .general:
            generalForm
        case .graphics:
            graphicsForm
        case .audio:
            audioForm
        case .controls:
            ControllerSettingsView(settingsStore: settingsStore)
        case .system:
            systemForm
        }
    }

    private var generalForm: some View {
        Form {
            Section(l10n.strings.settingsROMFoldersSection) {
                if libraryStore.romDirectories.isEmpty {
                    Text(l10n.strings.settingsNoROMFolders)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(libraryStore.romDirectories, id: \.self) { dir in
                        HStack(spacing: 10) {
                            Image(systemName: "folder.fill")
                                .foregroundStyle(Color.accentColor)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(URL(fileURLWithPath: dir).lastPathComponent)
                                    .font(.body)
                                    .lineLimit(1)
                                Text(dir)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer(minLength: 8)
                            Button {
                                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: dir)])
                            } label: {
                                Image(systemName: "arrow.up.right.square")
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.borderless)
                            .help(l10n.strings.revealInFinder)

                            Button {
                                libraryStore.removeDirectory(dir)
                            } label: {
                                Image(systemName: "minus.circle.fill")
                                    .foregroundStyle(.red)
                            }
                            .buttonStyle(.borderless)
                            .disabled(libraryStore.isScanning || gameSession.isPlaying)
                            .help(l10n.strings.settingsRemoveFolderHelp)
                        }
                    }
                }

                HStack {
                    Button {
                        libraryStore.promptAddFolder()
                    } label: {
                        Label(l10n.strings.menuAddROMFolder, systemImage: "folder.badge.plus")
                    }
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)

                    Spacer()

                    Button {
                        libraryStore.refresh()
                    } label: {
                        Label(l10n.strings.settingsRescan, systemImage: "arrow.clockwise")
                    }
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)
                }

                Toggle(l10n.strings.settingsShowInstalledSDMC, isOn: $libraryStore.includeInstalled)
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)
            }

            Section(l10n.strings.settingsBehaviorAndUserData) {
                Picker(l10n.strings.settingsAppLanguage, selection: $l10n.preference) {
                    ForEach(AppLanguagePreference.allCases) { pref in
                        Text(l10n.languagePickerLabel(for: pref)).tag(pref)
                    }
                }

                Picker(l10n.strings.settingsDefaultView, selection: $libraryStore.viewMode) {
                    Text(l10n.strings.settingsViewList).tag(LibraryViewMode.list)
                    Text(l10n.strings.settingsViewGrid).tag(LibraryViewMode.grid)
                }

                let userDir = FujiCoreController.shared().defaultUserDirectoryPath()
                    ?? "~/Library/Application Support/Azahar/"
                LabeledContent(l10n.strings.settingsUserFolder) {
                    HStack(spacing: 8) {
                        Text(userDir)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)

                        Button(l10n.strings.settingsOpenInFinder) {
                            let expanded = (userDir as NSString).expandingTildeInPath
                            NSWorkspace.shared.open(URL(fileURLWithPath: expanded))
                        }
                    }
                }
            }

            Section(l10n.strings.settingsResetSection) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsRestoreDefaultsTitle)
                        Text(l10n.strings.settingsRestoreDefaultsSubtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button(l10n.strings.reset) {
                        settingsStore.resetToDefaults()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private var graphicsForm: some View {
        let isMetal = settingsStore.graphicsAPI == 0
        let isVulkan = settingsStore.graphicsAPI == 1
        let isSoftware = settingsStore.graphicsAPI == 2

        return Form {
            Section {
                Picker(l10n.strings.settingsGraphicsAPI, selection: $settingsStore.graphicsAPI) {
                    Text(l10n.strings.settingsMetalRecommended).tag(0)
                    Text(l10n.strings.settingsVulkanMoltenVK).tag(1)
                    Text("Software").tag(2)
                }
                .disabled(gameSession.isPlaying)
            } header: {
                Text(l10n.strings.settingsRendererHeader)
            } footer: {
                if gameSession.isPlaying {
                    Text(l10n.strings.settingsGraphicsAPILockedFooter)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section(l10n.strings.settingsResolutionHeader) {
                Picker(l10n.strings.settingsResolutionScale, selection: $settingsStore.resolutionFactor) {
                    Text(l10n.strings.settingsResolutionAutoWindow).tag(0)
                    Text(l10n.resolutionNativeLabel(scale: 1, width: 400, height: 240)).tag(1)
                    Text(l10n.resolutionNativeLabel(scale: 2, width: 800, height: 480)).tag(2)
                    Text(l10n.resolutionNativeLabel(scale: 3, width: 1200, height: 720)).tag(3)
                    Text(l10n.resolutionNativeLabel(scale: 4, width: 1600, height: 960)).tag(4)
                    Text(l10n.resolutionNativeLabel(scale: 5, width: 2000, height: 1200)).tag(5)
                    Text(l10n.resolutionNativeLabel(scale: 6, width: 2400, height: 1440)).tag(6)
                }
                .disabled(isSoftware)

                Toggle(isOn: $settingsStore.enableMetalFXUpscaling) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsMetalFXTitle)
                        Text(
                            isMetal
                                ? l10n.strings.settingsMetalFXSubtitle
                                : l10n.strings.settingsMetalFXOnlyMetal
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
                .disabled(!isMetal)

                Picker(l10n.strings.settingsAnisotropicFiltering, selection: $settingsStore.anisotropicFiltering) {
                    Text("Auto (1×)").tag(0)
                    Text("2×").tag(1)
                    Text("4×").tag(2)
                    Text("8×").tag(3)
                    Text("16×").tag(4)
                }
                .disabled(!isMetal)
            }

            Section(l10n.strings.settingsShaderSyncHeader) {
                if isVulkan {
                    Toggle(isOn: $settingsStore.vulkanAsyncShaderCompilation) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(l10n.strings.settingsAsyncVulkanTitle)
                            Text(l10n.strings.settingsAsyncVulkanSubtitle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                } else {
                    Toggle(isOn: $settingsStore.metalAsyncShaderCompilation) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(l10n.strings.settingsAsyncMetalTitle)
                            Text(l10n.strings.settingsAsyncMetalSubtitle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .disabled(isSoftware)
                }

                Toggle(l10n.strings.settingsUseDiskShaderCache, isOn: $settingsStore.useDiskShaderCache)
                    .disabled(isSoftware)

                Toggle("VSync", isOn: $settingsStore.useVSync)
            }

            Section(l10n.strings.settingsScreenLayoutHeader) {
                Picker(l10n.strings.settingsScreenLayout, selection: $settingsStore.layoutOption) {
                    ForEach(SettingsStore.layoutChoices) { choice in
                        Text(choice.title(using: l10n)).tag(choice.id)
                    }
                }

                Toggle(l10n.strings.settingsSwapScreens, isOn: $settingsStore.swapScreen)
            }
        }
        .formStyle(.grouped)
    }

    private var audioForm: some View {
        Form {
            Section(l10n.strings.settingsAudioOutputHeader) {
                LabeledContent(l10n.strings.settingsAudioVolume) {
                    HStack(spacing: 10) {
                        Image(systemName: "speaker.fill")
                            .foregroundStyle(.secondary)
                            .font(.caption)
                        Slider(value: $settingsStore.volume, in: 0.0...1.0, step: 0.01)
                            .frame(maxWidth: 210)
                        Image(systemName: "speaker.wave.3.fill")
                            .foregroundStyle(.secondary)
                            .font(.caption)
                        Text("\(Int((settingsStore.volume * 100).rounded())) %")
                            .font(.body.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 46, alignment: .trailing)
                    }
                }

                Toggle(isOn: $settingsStore.enableAudioStretching) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsAudioStretchTitle)
                        Text(l10n.strings.settingsAudioStretchSubtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section(l10n.strings.settingsAudioBackendHeader) {
                LabeledContent(l10n.strings.settingsAudioOutputLabel) {
                    Text("CoreAudio / Cubeb (Auto)")
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }

    private var systemForm: some View {
        Form {
            Section {
                Toggle(l10n.strings.settingsNew3DSMode, isOn: $settingsStore.isNew3DS)

                Picker(l10n.strings.settingsEmulatedRegion, selection: $settingsStore.regionValue) {
                    ForEach([-1, 0, 1, 2, 3, 4, 5, 6], id: \.self) { code in
                        Text(l10n.regionDisplayName(for: code)).tag(code)
                    }
                }
            } header: {
                Text(l10n.strings.settingsConsoleRegionHeader)
            } footer: {
                Text(l10n.strings.settingsConsoleRegionFooter)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section(l10n.strings.settingsSpeedHeader) {
                Toggle(l10n.strings.settingsLimitEmulationSpeed, isOn: $settingsStore.useFrameLimit)

                LabeledContent(l10n.strings.settingsSpeedLimitLabel) {
                    HStack(spacing: 10) {
                        Slider(value: $settingsStore.frameLimitPercent, in: 10...400, step: 5)
                            .frame(maxWidth: 190)
                        Text("\(Int(settingsStore.frameLimitPercent.rounded())) %")
                            .font(.body.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 52, alignment: .trailing)

                        if abs(settingsStore.frameLimitPercent - 100.0) > 0.5 {
                            Button("100 %") {
                                settingsStore.frameLimitPercent = 100.0
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                    .disabled(!settingsStore.useFrameLimit)
                }
            }
        }
        .formStyle(.grouped)
    }
}
