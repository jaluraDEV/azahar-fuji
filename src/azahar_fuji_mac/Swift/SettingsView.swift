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
        .frame(width: 680, height: 540)
        .onAppear {
            settingsStore.refreshGamepadStatus()
            if !gameSession.isPlaying {
                settingsStore.reloadSystemProfile()
            }
        }
        .onChange(of: gameSession.isPlaying) { _, isPlaying in
            if !isPlaying {
                settingsStore.reloadSystemProfile()
            }
        }
        .onDisappear {
            if !gameSession.isPlaying {
                settingsStore.commitConsoleUsername()
            }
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
                    } else if category == .audio {
                        settingsStore.refreshAudioDevices()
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

                Toggle(isOn: $settingsStore.enableMetalFXFrameInterpolation) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsMetalFXFITitle)
                        Text(
                            isMetal
                                ? l10n.strings.settingsMetalFXFISubtitle
                                : l10n.strings.settingsMetalFXOnlyMetal
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
                .disabled(!isMetal)

                Toggle(isOn: $settingsStore.enableMetalEnhanced) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsEnhancedTitle)
                        Text(
                            isMetal
                                ? l10n.strings.settingsEnhancedSubtitle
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

            if isMetal && settingsStore.enableMetalEnhanced {
                enhancedSection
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

    private var enhancedRimColorBinding: Binding<Color> {
        Binding(
            get: {
                Color(.sRGB,
                      red: settingsStore.enhancedRimColorR,
                      green: settingsStore.enhancedRimColorG,
                      blue: settingsStore.enhancedRimColorB,
                      opacity: 1.0)
            },
            set: { color in
                if let rgb = NSColor(color).usingColorSpace(.sRGB) {
                    settingsStore.enhancedRimColorR = Double(rgb.redComponent)
                    settingsStore.enhancedRimColorG = Double(rgb.greenComponent)
                    settingsStore.enhancedRimColorB = Double(rgb.blueComponent)
                }
            }
        )
    }

    private var enhancedFogColorBinding: Binding<Color> {
        Binding(
            get: {
                Color(.sRGB,
                      red: settingsStore.enhancedFogColorR,
                      green: settingsStore.enhancedFogColorG,
                      blue: settingsStore.enhancedFogColorB,
                      opacity: 1.0)
            },
            set: { color in
                if let rgb = NSColor(color).usingColorSpace(.sRGB) {
                    settingsStore.enhancedFogColorR = Double(rgb.redComponent)
                    settingsStore.enhancedFogColorG = Double(rgb.greenComponent)
                    settingsStore.enhancedFogColorB = Double(rgb.blueComponent)
                }
            }
        )
    }

    private var enhancedSection: some View {
        Section(l10n.strings.settingsEnhancedHeader) {
            Picker(
                l10n.strings.settingsEnhancedPreset,
                selection: Binding(
                    get: { settingsStore.enhancedPreset },
                    set: { settingsStore.applyEnhancedPreset($0) }
                )
            ) {
                Text(l10n.strings.settingsEnhancedPresetSubtle).tag(1)
                Text(l10n.strings.settingsEnhancedPresetRemake).tag(2)
                Text(l10n.strings.settingsEnhancedPresetPainterly).tag(3)
                Text(l10n.strings.settingsEnhancedPresetDiorama).tag(4)
                Text(l10n.strings.settingsEnhancedPresetCustom).tag(0)
            }

            Toggle(l10n.strings.settingsEnhancedSplit, isOn: $settingsStore.enhancedSplitEnabled)
            if settingsStore.enhancedSplitEnabled {
                LabeledContent(l10n.strings.settingsEnhancedSplitPos) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSplitPos, in: 0.05...0.95)
                        Text("\(Int((settingsStore.enhancedSplitPos * 100).rounded()))%")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedSunShadows, isOn: $settingsStore.enhancedSunShadowsEnabled)
            if settingsStore.enhancedSunShadowsEnabled {
                Picker(l10n.strings.settingsEnhancedShadowMode, selection: $settingsStore.enhancedShadowMode) {
                    Text(l10n.strings.settingsEnhancedShadowMode3D).tag(1)
                    Text(l10n.strings.settingsEnhancedShadowModeSS).tag(0)
                }
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSunShadowStrength, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedSunShadowStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedShadowLength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSunShadowLength, in: 0.2...3.0)
                        Text(String(format: "%.2f", settingsStore.enhancedSunShadowLength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedAngle) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSunAzimuth, in: 0.0...360.0)
                        Text("\(Int(settingsStore.enhancedSunAzimuth.rounded()))°")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedElevation) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSunElevation, in: 8.0...82.0)
                        Text("\(Int(settingsStore.enhancedSunElevation.rounded()))°")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedFov) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedFov, in: 20.0...85.0)
                        Text("\(Int(settingsStore.enhancedFov.rounded()))°")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedRelight, isOn: $settingsStore.enhancedRelightEnabled)
            if settingsStore.enhancedRelightEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedRelightStrength, in: 0.0...1.5)
                        Text(String(format: "%.2f", settingsStore.enhancedRelightStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedSSAO, isOn: $settingsStore.enhancedSSAOEnabled)
            if settingsStore.enhancedSSAOEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSSAOStrength, in: 0.0...2.0)
                        Text(String(format: "%.2f", settingsStore.enhancedSSAOStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedRadius) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSSAORadius, in: 0.2...3.0)
                        Text(String(format: "%.2f", settingsStore.enhancedSSAORadius))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedRim, isOn: $settingsStore.enhancedRimEnabled)
            if settingsStore.enhancedRimEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedRimStrength, in: 0.0...2.0)
                        Text(String(format: "%.2f", settingsStore.enhancedRimStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedAngle) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedRimAngle, in: 0.0...360.0)
                        Text("\(Int(settingsStore.enhancedRimAngle.rounded()))°")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                ColorPicker(l10n.strings.settingsEnhancedColor, selection: enhancedRimColorBinding,
                            supportsOpacity: false)
            }

            Toggle(l10n.strings.settingsEnhancedBloom, isOn: $settingsStore.enhancedBloomEnabled)
            if settingsStore.enhancedBloomEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedBloomStrength, in: 0.0...1.5)
                        Text(String(format: "%.2f", settingsStore.enhancedBloomStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedDoF, isOn: $settingsStore.enhancedDoFEnabled)
            if settingsStore.enhancedDoFEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedDoFStrength, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedDoFStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedFog, isOn: $settingsStore.enhancedFogEnabled)
            if settingsStore.enhancedFogEnabled {
                LabeledContent(l10n.strings.settingsEnhancedFogStart) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedFogStart, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedFogStart))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedFogEnd) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedFogEnd, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedFogEnd))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedFogStrength, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedFogStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
                ColorPicker(l10n.strings.settingsEnhancedColor, selection: enhancedFogColorBinding,
                            supportsOpacity: false)
            }

            Toggle(l10n.strings.settingsEnhancedKuwahara, isOn: $settingsStore.enhancedKuwaharaEnabled)
            if settingsStore.enhancedKuwaharaEnabled {
                LabeledContent(l10n.strings.settingsEnhancedRadius) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedKuwaharaRadius, in: 1.0...4.0, step: 1.0)
                        Text("\(Int(settingsStore.enhancedKuwaharaRadius.rounded()))")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Toggle(l10n.strings.settingsEnhancedOutline, isOn: $settingsStore.enhancedOutlineEnabled)
            if settingsStore.enhancedOutlineEnabled {
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedOutlineStrength, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedOutlineStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            LabeledContent(l10n.strings.settingsEnhancedGrade) {
                HStack(spacing: 8) {
                    Slider(value: $settingsStore.enhancedGradeStrength, in: 0.0...1.0)
                    Text(String(format: "%.2f", settingsStore.enhancedGradeStrength))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 34, alignment: .trailing)
                }
            }

            Toggle(l10n.strings.settingsEnhancedSubdiv, isOn: $settingsStore.enhancedSubdivEnabled)
            if settingsStore.enhancedSubdivEnabled {
                Picker(l10n.strings.settingsEnhancedSubdivLevel,
                       selection: $settingsStore.enhancedSubdivLevel) {
                    Text("2×2 (4×)").tag(1)
                    Text("3×3 (9×)").tag(2)
                    Text("4×4 (16×)").tag(3)
                }
                LabeledContent(l10n.strings.settingsEnhancedStrength) {
                    HStack(spacing: 8) {
                        Slider(value: $settingsStore.enhancedSubdivStrength, in: 0.0...1.0)
                        Text(String(format: "%.2f", settingsStore.enhancedSubdivStrength))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }
        }
    }

    private var audioForm: some View {
        Form {
            Section {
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

                Picker(l10n.strings.settingsAudioSoundModeLabel, selection: $settingsStore.consoleSoundOutputMode) {
                    Text(l10n.soundOutputModeName(for: 0)).tag(0)
                    Text(l10n.soundOutputModeName(for: 1)).tag(1)
                    Text(l10n.soundOutputModeName(for: 2)).tag(2)
                }
                .disabled(gameSession.isPlaying)

                Toggle(isOn: $settingsStore.enableAudioStretching) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l10n.strings.settingsAudioStretchTitle)
                        Text(l10n.strings.settingsAudioStretchSubtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            } header: {
                Text(l10n.strings.settingsAudioOutputHeader)
            } footer: {
                if gameSession.isPlaying {
                    Text(l10n.strings.settingsAudioSoundModeLockedFooter)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section(l10n.strings.settingsAudioBackendHeader) {
                Picker(l10n.strings.settingsAudioBackendLabel, selection: $settingsStore.audioOutputBackend) {
                    Text(l10n.strings.settingsAudioBackendAutoCoreAudio).tag(0)
                    Text(l10n.strings.settingsAudioBackendCubeb).tag(1)
                }

                Picker(l10n.strings.settingsAudioOutputLabel, selection: $settingsStore.audioOutputDevice) {
                    Text(l10n.strings.auto).tag("Auto")
                    ForEach(settingsStore.availableAudioOutputDevices, id: \.self) { deviceName in
                        Text(deviceName).tag(deviceName)
                    }
                    if settingsStore.audioOutputDevice != "Auto" &&
                        !settingsStore.availableAudioOutputDevices.contains(settingsStore.audioOutputDevice) {
                        Text(settingsStore.audioOutputDevice).tag(settingsStore.audioOutputDevice)
                    }
                }

                LabeledContent(l10n.strings.settingsAudioActiveDeviceLabel) {
                    Text("\(settingsStore.activeAudioDeviceSummary) · \(settingsStore.activeAudioBackendDisplayName)")
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .onAppear {
                settingsStore.refreshAudioDevices()
            }
        }
        .formStyle(.grouped)
    }

    private var playCoinsBinding: Binding<Int> {
        Binding(
            get: { settingsStore.consolePlayCoins },
            set: { newValue in
                settingsStore.consolePlayCoins = min(max(newValue, 0), 300)
            }
        )
    }

    private var fixedClockDateBinding: Binding<Date> {
        Binding(
            get: {
                let minDate = SettingsStore.minFixedInitDate
                let rawDate = Date(timeIntervalSince1970: TimeInterval(settingsStore.initTime))
                return max(minDate, rawDate)
            },
            set: { newDate in
                let minTimestamp = SettingsStore.minFixedInitDate.timeIntervalSince1970
                let clamped = max(minTimestamp, newDate.timeIntervalSince1970)
                settingsStore.initTime = UInt64(clamped.rounded())
            }
        )
    }

    private var offsetDaysBinding: Binding<Int> {
        Binding(
            get: { settingsStore.offsetDays },
            set: { newDays in
                settingsStore.setClockOffset(
                    days: newDays,
                    hours: settingsStore.offsetHours,
                    minutes: settingsStore.offsetMinutes
                )
            }
        )
    }

    private var offsetHoursBinding: Binding<Int> {
        Binding(
            get: { settingsStore.offsetHours },
            set: { newHours in
                settingsStore.setClockOffset(
                    days: settingsStore.offsetDays,
                    hours: newHours,
                    minutes: settingsStore.offsetMinutes
                )
            }
        )
    }

    private var offsetMinutesBinding: Binding<Int> {
        Binding(
            get: { settingsStore.offsetMinutes },
            set: { newMinutes in
                settingsStore.setClockOffset(
                    days: settingsStore.offsetDays,
                    hours: settingsStore.offsetHours,
                    minutes: newMinutes
                )
            }
        )
    }

    private var systemForm: some View {
        Form {
            if gameSession.isPlaying {
                Section {
                    Label(l10n.strings.settingsSystemLockedBanner, systemImage: "lock.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section {
                Toggle(l10n.strings.settingsNew3DSMode, isOn: $settingsStore.isNew3DS)
                    .disabled(gameSession.isPlaying)

                Picker(l10n.strings.settingsEmulatedRegion, selection: $settingsStore.regionValue) {
                    ForEach([-1, 0, 1, 2, 3, 4, 5, 6], id: \.self) { code in
                        Text(l10n.regionDisplayName(for: code)).tag(code)
                    }
                }
                .disabled(gameSession.isPlaying)
            } header: {
                Text(l10n.strings.settingsConsoleRegionHeader)
            } footer: {
                Text(l10n.strings.settingsConsoleRegionFooter)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section {
                LabeledContent(l10n.strings.settingsUsernameLabel) {
                    HStack(spacing: 8) {
                        TextField(
                            "",
                            text: $settingsStore.consoleUsername,
                            onEditingChanged: { isEditing in
                                if !isEditing {
                                    settingsStore.commitConsoleUsername()
                                }
                            }
                        )
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 170)
                        .onSubmit {
                            settingsStore.commitConsoleUsername()
                        }

                        Text("\(settingsStore.consoleUsername.utf16.count) / 10")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 44, alignment: .trailing)
                    }
                }
                .disabled(gameSession.isPlaying)

                LabeledContent(l10n.strings.settingsBirthdayLabel) {
                    HStack(spacing: 8) {
                        Picker(l10n.strings.settingsBirthMonthLabel, selection: $settingsStore.consoleBirthMonth) {
                            ForEach(1...12, id: \.self) { month in
                                Text(l10n.monthName(for: month)).tag(month)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 132)

                        Picker(l10n.strings.settingsBirthDayLabel, selection: $settingsStore.consoleBirthDay) {
                            ForEach(1...SettingsStore.daysInMonth(settingsStore.consoleBirthMonth), id: \.self) { day in
                                Text("\(day)").tag(day)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 68)
                    }
                }
                .disabled(gameSession.isPlaying)

                VStack(alignment: .leading, spacing: 4) {
                    Picker(l10n.strings.settingsSystemLanguageLabel, selection: $settingsStore.consoleSystemLanguage) {
                        ForEach(0..<12, id: \.self) { languageIndex in
                            Text(l10n.consoleLanguageName(for: languageIndex)).tag(languageIndex)
                        }
                    }

                    if settingsStore.regionValue == -1 {
                        Text(l10n.strings.settingsLanguageAutoRegionHint)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .disabled(gameSession.isPlaying)

                VStack(alignment: .leading, spacing: 4) {
                    Picker(l10n.strings.settingsCountryLabel, selection: $settingsStore.consoleCountryCode) {
                        ForEach(settingsStore.availableCountries, id: \.code) { entry in
                            Text(entry.englishName).tag(Int(entry.code))
                        }
                    }

                    if settingsStore.regionValue >= 0
                        && !settingsStore.isCountryValidForCurrentRegion(settingsStore.regionValue) {
                        Label(l10n.strings.settingsCountryRegionWarning, systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }
                .disabled(gameSession.isPlaying)

                LabeledContent(l10n.strings.settingsPlayCoinsLabel) {
                    HStack(spacing: 8) {
                        TextField("", value: playCoinsBinding, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .multilineTextAlignment(.trailing)
                            .font(.body.monospacedDigit())
                            .frame(width: 68)

                        Stepper("", value: playCoinsBinding, in: 0...300)
                            .labelsHidden()
                    }
                }
                .disabled(gameSession.isPlaying)

                if let errorMessage = settingsStore.profileErrorMessage, !errorMessage.isEmpty {
                    Label("\(l10n.strings.settingsProfileSaveErrorTitle): \(errorMessage)", systemImage: "exclamationmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            } header: {
                Text(l10n.strings.settingsUserProfileHeader)
            }

            Section {
                Picker(l10n.strings.settingsClockModeLabel, selection: $settingsStore.initClock) {
                    Text(l10n.strings.settingsClockSystemTime).tag(0)
                    Text(l10n.strings.settingsClockFixedTime).tag(1)
                }
                .disabled(gameSession.isPlaying)

                if settingsStore.initClock == 1 {
                    DatePicker(
                        l10n.strings.settingsClockStartupTimeLabel,
                        selection: fixedClockDateBinding,
                        in: SettingsStore.minFixedInitDate...,
                        displayedComponents: [.date, .hourAndMinute]
                    )
                    .disabled(gameSession.isPlaying)
                } else {
                    LabeledContent(l10n.strings.settingsClockOffsetDaysLabel) {
                        HStack(spacing: 8) {
                            TextField("", value: offsetDaysBinding, format: .number)
                                .textFieldStyle(.roundedBorder)
                                .multilineTextAlignment(.trailing)
                                .font(.body.monospacedDigit())
                                .frame(width: 72)

                            Stepper("", value: offsetDaysBinding, in: -3_650...3_650)
                                .labelsHidden()
                        }
                    }
                    .disabled(gameSession.isPlaying)

                    HStack(spacing: 12) {
                        Picker(l10n.strings.settingsClockOffsetHoursLabel, selection: offsetHoursBinding) {
                            ForEach(0..<24, id: \.self) { hour in
                                Text(String(format: "%02d h", hour)).tag(hour)
                            }
                        }
                        .frame(maxWidth: 160)

                        Picker(l10n.strings.settingsClockOffsetMinutesLabel, selection: offsetMinutesBinding) {
                            ForEach(0..<60, id: \.self) { minute in
                                Text(String(format: "%02d m", minute)).tag(minute)
                            }
                        }
                        .frame(maxWidth: 170)

                        Spacer()

                        Button(l10n.strings.settingsClockResetOffset) {
                            settingsStore.resetClockOffset()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(settingsStore.initTimeOffset == 0)
                    }
                    .disabled(gameSession.isPlaying)

                    LabeledContent(l10n.strings.settingsClockPreviewLabel) {
                        TimelineView(.periodic(from: .now, by: 1.0)) { context in
                            let preview = settingsStore.previewClockDate(from: context.date)
                            Text(l10n.formatClockPreview(preview))
                                .font(.body.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            } header: {
                Text(l10n.strings.settingsClockHeader)
            } footer: {
                Text(l10n.strings.settingsClockFooter)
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
