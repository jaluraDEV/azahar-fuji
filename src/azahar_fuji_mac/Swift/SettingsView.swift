// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private struct SettingsSidebarRow: View {
    let category: SettingsCategory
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

                Text(category.rawValue)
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
            Section("ROM-Ordner") {
                if libraryStore.romDirectories.isEmpty {
                    Text("Noch keine ROM-Ordner hinzugefügt.")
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
                            .help("Im Finder zeigen")

                            Button {
                                libraryStore.removeDirectory(dir)
                            } label: {
                                Image(systemName: "minus.circle.fill")
                                    .foregroundStyle(.red)
                            }
                            .buttonStyle(.borderless)
                            .disabled(libraryStore.isScanning || gameSession.isPlaying)
                            .help("Ordner entfernen")
                        }
                    }
                }

                HStack {
                    Button {
                        libraryStore.promptAddFolder()
                    } label: {
                        Label("ROM-Ordner hinzufügen…", systemImage: "folder.badge.plus")
                    }
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)

                    Spacer()

                    Button {
                        libraryStore.refresh()
                    } label: {
                        Label("Neu scannen", systemImage: "arrow.clockwise")
                    }
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)
                }

                Toggle("Installierte SDMC-Titel anzeigen", isOn: $libraryStore.includeInstalled)
                    .disabled(libraryStore.isScanning || gameSession.isPlaying)
            }

            Section("Verhalten & Benutzerdaten") {
                Picker("Standardansicht", selection: $libraryStore.viewMode) {
                    Text("Liste").tag(LibraryViewMode.list)
                    Text("Raster").tag(LibraryViewMode.grid)
                }

                let userDir = FujiCoreController.shared().defaultUserDirectoryPath()
                    ?? "~/Library/Application Support/Azahar/"
                LabeledContent("Benutzerordner") {
                    HStack(spacing: 8) {
                        Text(userDir)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)

                        Button("Im Finder öffnen") {
                            let expanded = (userDir as NSString).expandingTildeInPath
                            NSWorkspace.shared.open(URL(fileURLWithPath: expanded))
                        }
                    }
                }
            }

            Section("Zurücksetzen") {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Standardwerte wiederherstellen")
                        Text("Setzt Grafik-, Audio-, Steuerungs- und System-Optionen zurück.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Zurücksetzen") {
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
                Picker("Grafik-API", selection: $settingsStore.graphicsAPI) {
                    Text("Metal (Empfohlen)").tag(0)
                    Text("Vulkan (MoltenVK)").tag(1)
                    Text("Software").tag(2)
                }
                .disabled(gameSession.isPlaying)
            } header: {
                Text("Renderer & Grafik-API")
            } footer: {
                if gameSession.isPlaying {
                    Text("Grafik-API kann nur gewechselt werden, wenn kein Spiel läuft.")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section("Auflösung & Bildqualität") {
                Picker("Auflösungsskalierung", selection: $settingsStore.resolutionFactor) {
                    Text("Auto (Fenstergröße)").tag(0)
                    Text("1× Native (400×240)").tag(1)
                    Text("2× Native (800×480)").tag(2)
                    Text("3× Native (1200×720)").tag(3)
                    Text("4× Native (1600×960)").tag(4)
                    Text("5× Native (2000×1200)").tag(5)
                    Text("6× Native (2400×1440)").tag(6)
                }
                .disabled(isSoftware)

                Toggle(isOn: $settingsStore.enableMetalFXUpscaling) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("MetalFX Spatial Upscaling")
                        Text(
                            isMetal
                                ? "Skaliert gerenderte 3DS-Bildschirme per Apple MetalFX hoch."
                                : "Nur unter Metal verfügbar."
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
                .disabled(!isMetal)

                Picker("Anisotrope Filterung", selection: $settingsStore.anisotropicFiltering) {
                    Text("Auto (1×)").tag(0)
                    Text("2×").tag(1)
                    Text("4×").tag(2)
                    Text("8×").tag(3)
                    Text("16×").tag(4)
                }
                .disabled(!isMetal)
            }

            Section("Shader & Synchronisation") {
                if isVulkan {
                    Toggle(isOn: $settingsStore.vulkanAsyncShaderCompilation) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Asynchrone Shader-Kompilierung (Vulkan)")
                            Text("Kompiliert SPIR-V/MoltenVK-Pipelines asynchron im Hintergrund.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                } else {
                    Toggle(isOn: $settingsStore.metalAsyncShaderCompilation) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Asynchrone Shader-Kompilierung (Metal)")
                            Text("Nutzt den 0-ms-Hybrid-Ubershader-Fallback gegen Shader-Ruckler.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .disabled(isSoftware)
                }

                Toggle("Shader-Disk-Cache verwenden", isOn: $settingsStore.useDiskShaderCache)
                    .disabled(isSoftware)

                Toggle("VSync", isOn: $settingsStore.useVSync)
            }

            Section("Bildschirm-Layout") {
                Picker("Screen-Layout", selection: $settingsStore.layoutOption) {
                    ForEach(SettingsStore.layoutChoices) { choice in
                        Text(choice.title).tag(choice.id)
                    }
                }

                Toggle("Bildschirme tauschen", isOn: $settingsStore.swapScreen)
            }
        }
        .formStyle(.grouped)
    }

    private var audioForm: some View {
        Form {
            Section("Ausgabe") {
                LabeledContent("Lautstärke") {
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
                        Text("Audio strecken (Time-Stretching)")
                        Text("Gleicht leichte Schwankungen der Emulationsgeschwindigkeit aus.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section("Audio-Backend") {
                LabeledContent("Audio-Output") {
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
                Toggle("New 3DS-Modus", isOn: $settingsStore.isNew3DS)

                Picker("Emulierte Region", selection: $settingsStore.regionValue) {
                    Text("Auto").tag(-1)
                    Text("Japan").tag(0)
                    Text("USA").tag(1)
                    Text("Europa").tag(2)
                    Text("Australien").tag(3)
                    Text("China").tag(4)
                    Text("Korea").tag(5)
                    Text("Taiwan").tag(6)
                }
            } header: {
                Text("Konsole & Region")
            } footer: {
                Text("Änderungen an New 3DS-Modus und Region werden beim nächsten Spielstart aktiv.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("Geschwindigkeit") {
                Toggle("Emulationsgeschwindigkeit begrenzen", isOn: $settingsStore.useFrameLimit)

                LabeledContent("Limit") {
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
