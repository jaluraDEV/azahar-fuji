// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import Combine
import Foundation

enum AppLanguagePreference: String, CaseIterable, Identifiable, Sendable {
    case system = "system"
    case german = "de"
    case english = "en"

    var id: String { rawValue }
}

enum ResolvedLanguage: String, Sendable {
    case german = "de"
    case english = "en"
}

struct L10nStrings: Sendable {
    let language: ResolvedLanguage

    // MARK: - Common
    let ok: String
    let cancel: String
    let done: String
    let reset: String
    let unknown: String
    let enabled: String
    let disabled: String
    let auto: String
    let standardLabel: String
    let revealInFinder: String
    let settings: String

    // MARK: - App Menu / Alerts
    let menuOpenROM: String
    let menuInstallCIA: String
    let menuAddROMFolder: String
    let menuRefreshLibrary: String
    let toolbarInstallCIA: String
    let toolbarInstallCIAHelp: String
    let ciaInstallingPrefix: String
    let ciaInstallSuccessTitle: String
    let ciaInstallSuccessMessage: String
    let ciaInstallErrorTitle: String
    let ciaInstallErrorEncrypted: String
    let ciaInstallErrorInvalid: String
    let ciaInstallErrorOpenFailed: String
    let ciaInstallErrorNotFound: String
    let ciaInstallErrorAborted: String
    let ciaInstallErrorBusy: String
    let menuEmulation: String
    let menuResume: String
    let menuPause: String
    let menuStopEmulation: String
    let menuTakeScreenshot: String
    let menuSaveState: String
    let menuLoadState: String
    let menuPreferGamepad: String
    let alertEmulationErrorTitle: String

    // MARK: - Settings Categories & Layout
    let categoryGeneral: String
    let categoryGraphics: String
    let categoryAudio: String
    let categoryControls: String
    let categorySystem: String

    let layoutStandard: String
    let layoutSingleScreen: String
    let layoutLargeScreen: String
    let layoutSideBySide: String
    let layoutHybrid: String

    // MARK: - Settings View
    let settingsROMFoldersSection: String
    let settingsNoROMFolders: String
    let settingsRemoveFolderHelp: String
    let settingsRescan: String
    let settingsShowInstalledSDMC: String
    let settingsBehaviorAndUserData: String
    let settingsAppLanguage: String
    let settingsDefaultView: String
    let settingsViewList: String
    let settingsViewGrid: String
    let settingsUserFolder: String
    let settingsOpenInFinder: String
    let settingsResetSection: String
    let settingsRestoreDefaultsTitle: String
    let settingsRestoreDefaultsSubtitle: String

    let settingsRendererHeader: String
    let settingsGraphicsAPI: String
    let settingsMetalRecommended: String
    let settingsVulkanMoltenVK: String
    let settingsGraphicsAPILockedFooter: String
    let settingsResolutionHeader: String
    let settingsResolutionScale: String
    let settingsResolutionAutoWindow: String
    let settingsNativeSuffix: String
    let settingsMetalFXTitle: String
    let settingsMetalFXSubtitle: String
    let settingsMetalFXOnlyMetal: String
    let settingsMetalFXFITitle: String
    let settingsMetalFXFISubtitle: String
    let settingsEnhancedTitle: String
    let settingsEnhancedSubtitle: String
    let settingsEnhancedHeader: String
    let settingsEnhancedPreset: String
    let settingsEnhancedPresetSubtle: String
    let settingsEnhancedPresetRemake: String
    let settingsEnhancedPresetPainterly: String
    let settingsEnhancedPresetDiorama: String
    let settingsEnhancedPresetCustom: String
    let settingsEnhancedSplit: String
    let settingsEnhancedSplitPos: String
    let settingsEnhancedSSAO: String
    let settingsEnhancedSunShadows: String
    let settingsEnhancedShadowMode: String
    let settingsEnhancedShadowModeSS: String
    let settingsEnhancedShadowMode3D: String
    let settingsEnhancedShadowLength: String
    let settingsEnhancedElevation: String
    let settingsEnhancedFov: String
    let settingsEnhancedRelight: String
    let settingsEnhancedBloom: String
    let settingsEnhancedDoF: String
    let settingsEnhancedKuwahara: String
    let settingsEnhancedGrade: String
    let settingsEnhancedStrength: String
    let settingsEnhancedRadius: String
    let settingsEnhancedRim: String
    let settingsEnhancedAngle: String
    let settingsEnhancedColor: String
    let settingsEnhancedFog: String
    let settingsEnhancedFogStart: String
    let settingsEnhancedFogEnd: String
    let settingsEnhancedOutline: String
    let settingsEnhancedSubdiv: String
    let settingsEnhancedSubdivLevel: String
    let settingsAnisotropicFiltering: String
    let settingsShaderSyncHeader: String
    let settingsAsyncVulkanTitle: String
    let settingsAsyncVulkanSubtitle: String
    let settingsAsyncMetalTitle: String
    let settingsAsyncMetalSubtitle: String
    let settingsUseDiskShaderCache: String
    let settingsScreenLayoutHeader: String
    let settingsScreenLayout: String
    let settingsSwapScreens: String

    let settingsAudioOutputHeader: String
    let settingsAudioVolume: String
    let settingsAudioSoundModeLabel: String
    let settingsSoundModeMono: String
    let settingsSoundModeStereo: String
    let settingsSoundModeSurround: String
    let settingsAudioSoundModeLockedFooter: String
    let settingsAudioStretchTitle: String
    let settingsAudioStretchSubtitle: String
    let settingsAudioBackendHeader: String
    let settingsAudioOutputLabel: String
    let settingsAudioBackendLabel: String
    let settingsAudioBackendAutoCoreAudio: String
    let settingsAudioBackendCubeb: String
    let settingsAudioActiveDeviceLabel: String

    let settingsSystemLockedBanner: String
    let settingsConsoleRegionHeader: String
    let settingsNew3DSMode: String
    let settingsEmulatedRegion: String
    let settingsConsoleRegionFooter: String
    let settingsUserProfileHeader: String
    let settingsUsernameLabel: String
    let settingsBirthdayLabel: String
    let settingsBirthMonthLabel: String
    let settingsBirthDayLabel: String
    let settingsSystemLanguageLabel: String
    let settingsLanguageAutoRegionHint: String
    let settingsCountryLabel: String
    let settingsCountryRegionWarning: String
    let settingsPlayCoinsLabel: String
    let settingsProfileSaveErrorTitle: String
    let settingsClockHeader: String
    let settingsClockModeLabel: String
    let settingsClockSystemTime: String
    let settingsClockFixedTime: String
    let settingsClockStartupTimeLabel: String
    let settingsClockOffsetDaysLabel: String
    let settingsClockOffsetHoursLabel: String
    let settingsClockOffsetMinutesLabel: String
    let settingsClockResetOffset: String
    let settingsClockPreviewLabel: String
    let settingsClockFooter: String
    let settingsSpeedHeader: String
    let settingsLimitEmulationSpeed: String
    let settingsSpeedLimitLabel: String

    // MARK: - Library
    let promptAddFolderButton: String
    let promptAddFolderMessage: String
    let promptOpenROMButton: String
    let badgeInstalled: String
    let badgeCustomSettingsHelp: String
    let actionPlay: String
    let contextGameDetails: String
    let contextGameSettings: String
    let contextGameFoldersMenu: String
    let contextOpenSaveFolder: String
    let contextOpenExtDataFolder: String
    let contextOpenModsFolder: String
    let contextOpenCustomTexturesFolder: String
    let contextManageROMFolders: String
    let titleIDLabel: String

    let manageFoldersTitle: String
    let manageFoldersSubtitle: String
    let manageFoldersEmpty: String
    let toggleShowInstalledSDMCLong: String
    let buttonAddFolder: String

    let searchPrompt: String
    let toolbarAddFolder: String
    let toolbarAddFolderHelp: String
    let toolbarOpenROM: String
    let toolbarOpenROMHelp: String
    let toolbarViewMode: String
    let toolbarViewModeHelp: String
    let toolbarSettingsHelp: String
    let buttonResetSearch: String
    let buttonSelectROMFolder: String
    let buttonOpenSingleROM: String
    let statusManageFolders: String
    let statusOpenGraphicsSettingsHelp: String
    let statusScanningLibrary: String
    let emptyScanningHeadline: String
    let emptySearchHeadline: String
    let emptyLibraryHeadline: String
    let emptySearchSubtitle: String
    let emptyLibrarySubtitle: String

    // MARK: - Game Inspector & Per-Game Settings
    let inspectorTabOverview: String
    let inspectorTabSettings: String
    let inspectorRunningBadge: String
    let inspectorCopyTitleIDHelp: String
    let inspectorCopyTitleIDShortHelp: String
    let inspectorMetadataSection: String
    let inspectorNotPresentHomebrew: String
    let inspectorExtDataID: String
    let inspectorFileSize: String
    let inspectorLocation: String
    let inspectorLocationInstalled: String
    let inspectorLocationROMFile: String
    let inspectorFilePath: String
    let inspectorFoldersSection: String
    let inspectorSaveDataFolder: String
    let inspectorExtDataFolder: String
    let inspectorModsFolder: String
    let inspectorCustomTexturesFolder: String
    let inspectorFolderExists: String
    let inspectorFolderEmpty: String
    let inspectorFolderWillCreate: String
    let inspectorOpenFolder: String
    let inspectorShaderCacheSection: String
    let inspectorNoCache: String
    let inspectorClearShaderCache: String
    let inspectorClearCacheAlertTitle: String
    let inspectorClearCacheConfirm: String
    let inspectorClearCacheDisabledRunning: String
    let inspectorManagementSection: String
    let inspectorHomebrewOverviewNotice: String
    let inspectorHomebrewSettingsNotice: String
    let inspectorUsingCustomOverrides: String
    let inspectorFollowingGlobal: String
    let inspectorResetAllToGlobal: String
    let inspectorLiveSettingsBanner: String
    let inspectorGroupGraphics: String
    let inspectorGroupDisplay: String
    let inspectorGroupSystem: String
    let inspectorResolution: String
    let inspectorMetalFXUpscaling: String
    let inspectorMetalFXFrameInterpolation: String
    let inspectorAsyncShadersMetal: String
    let inspectorAsyncShadersVulkan: String
    let inspectorDiskShaderCache: String
    let inspectorCustomTextures: String
    let inspectorRegion: String
    let inspectorFrameLimitEnabled: String
    let inspectorFrameLimitPercent: String
    let inspectorCustomValue: String
    let inspectorAutoSaveFooter: String

    // MARK: - Controller Settings
    let controllerGroupFace: String
    let controllerGroupShoulder: String
    let controllerGroupCirclePad: String
    let controllerGroupDPad: String
    let controllerGroupSystem: String
    let controllerPressKeyPrompt: String
    let controllerPressKeyEscPrompt: String
    let controllerClickToBindHint: String
    let controllerRebindGamepadOrKeyHelp: String
    let controllerClickToRebindHelp: String
    let controllerGamepadDetectedFallback: String
    let controllerNoGamepad: String
    let controllerRefreshStatusHelp: String
    let controllerAutoUseGamepad: String
    let controllerMotionTitle: String
    let controllerTouchpadTitle: String
    let controllerHapticsTitle: String
    let controllerTestHaptics: String
    let controllerFeaturesSection: String
    let controllerBackendNativeBadge: String
    let controllerBackendSDLBadge: String
    let controllerBatteryCharging: String
    let controllerBatteryFull: String

    // MARK: - Viewport & Session
    let viewportStop: String
    let viewportStopReturnHelp: String
    let viewportStopHelp: String
    let viewportResumeHotkeyHelp: String
    let viewportPauseHotkeyHelp: String
    let viewportSwitchLayoutHelp: String
    let viewportScreenshot: String
    let viewportSaveScreenshotHelp: String
    let viewportPausedStatus: String
    let screenshotPausedToast: String
    let screenshotFolderErrorToast: String
    let screenshotSavedPrefix: String
    let toolbarSaveStates: String
    let saveStateSlotPrefix: String
    let saveStateEmpty: String
    let saveStateSavedPrefix: String
    let saveStateLoadedPrefix: String
    let saveStateFailedToast: String
    let saveStateNotFoundToast: String
    let saveStateBuildMismatchToast: String

    // MARK: - Applets
    let appletKeyboardDefaultTitle: String
    let appletKeyboardNumPadOnly: String
    let appletKeyboardPromptFallback: String
    let appletKeyboardForgotFallback: String
    let appletKeyboardErrorTitle: String
    let appletKeyboardErrorFallback: String
    let appletMiiDefaultTitle: String
    let appletMiiStandardName: String
    let appletMiiSystemDefault: String
    let appletMiiStandardBadge: String

    static let german = L10nStrings(
        language: .german,
        ok: "OK",
        cancel: "Abbrechen",
        done: "Fertig",
        reset: "Zurücksetzen",
        unknown: "Unbekannt",
        enabled: "Ein",
        disabled: "Aus",
        auto: "Auto",
        standardLabel: "Standard",
        revealInFinder: "Im Finder zeigen",
        settings: "Einstellungen",
        menuOpenROM: "ROM öffnen…",
        menuInstallCIA: "CIA installieren…",
        menuAddROMFolder: "ROM-Ordner hinzufügen…",
        menuRefreshLibrary: "Bibliothek aktualisieren",
        toolbarInstallCIA: "CIA installieren",
        toolbarInstallCIAHelp: "CIA-Update, DLC oder Titel installieren (.cia, .bcia, .zcia)",
        ciaInstallingPrefix: "Installiere",
        ciaInstallSuccessTitle: "CIA installiert",
        ciaInstallSuccessMessage: "Alle ausgewählten CIA-Dateien wurden erfolgreich installiert.",
        ciaInstallErrorTitle: "CIA-Installation fehlgeschlagen",
        ciaInstallErrorEncrypted: "Die CIA-Datei ist verschlüsselt und kann nicht installiert werden.",
        ciaInstallErrorInvalid: "Die ausgewählte Datei ist keine gültige CIA-Datei.",
        ciaInstallErrorOpenFailed: "Die CIA-Datei konnte nicht geöffnet werden.",
        ciaInstallErrorNotFound: "Die CIA-Datei wurde nicht gefunden.",
        ciaInstallErrorAborted: "Die Installation wurde abgebrochen. Details stehen im Log.",
        ciaInstallErrorBusy: "Bitte stoppe zuerst das laufende Spiel, bevor du eine CIA installierst.",
        menuEmulation: "Emulation",
        menuResume: "Fortsetzen",
        menuPause: "Pausieren",
        menuStopEmulation: "Emulation stoppen",
        menuTakeScreenshot: "Screenshot aufnehmen",
        menuSaveState: "Spielstand speichern",
        menuLoadState: "Spielstand laden",
        menuPreferGamepad: "Gamepad bevorzugen",
        alertEmulationErrorTitle: "Emulationsfehler",
        categoryGeneral: "Allgemein",
        categoryGraphics: "Grafik",
        categoryAudio: "Audio",
        categoryControls: "Steuerung",
        categorySystem: "System",
        layoutStandard: "Standard",
        layoutSingleScreen: "Einzelbild",
        layoutLargeScreen: "Großer Bildschirm",
        layoutSideBySide: "Nebeneinander",
        layoutHybrid: "Hybrid",
        settingsROMFoldersSection: "ROM-Ordner",
        settingsNoROMFolders: "Noch keine ROM-Ordner hinzugefügt.",
        settingsRemoveFolderHelp: "Ordner entfernen",
        settingsRescan: "Neu scannen",
        settingsShowInstalledSDMC: "Installierte SDMC-Titel anzeigen",
        settingsBehaviorAndUserData: "Verhalten & Benutzerdaten",
        settingsAppLanguage: "App-Sprache",
        settingsDefaultView: "Standardansicht",
        settingsViewList: "Liste",
        settingsViewGrid: "Raster",
        settingsUserFolder: "Benutzerordner",
        settingsOpenInFinder: "Im Finder öffnen",
        settingsResetSection: "Zurücksetzen",
        settingsRestoreDefaultsTitle: "Standardwerte wiederherstellen",
        settingsRestoreDefaultsSubtitle: "Setzt Grafik-, Audio-, Steuerungs- und System-Optionen zurück.",
        settingsRendererHeader: "Renderer & Grafik-API",
        settingsGraphicsAPI: "Grafik-API",
        settingsMetalRecommended: "Metal (Empfohlen)",
        settingsVulkanMoltenVK: "Vulkan (MoltenVK)",
        settingsGraphicsAPILockedFooter: "Grafik-API kann nur gewechselt werden, wenn kein Spiel läuft.",
        settingsResolutionHeader: "Auflösung & Bildqualität",
        settingsResolutionScale: "Auflösungsskalierung",
        settingsResolutionAutoWindow: "Auto (Fenstergröße)",
        settingsNativeSuffix: "Nativ",
        settingsMetalFXTitle: "MetalFX Spatial Upscaling",
        settingsMetalFXSubtitle: "Skaliert gerenderte 3DS-Bildschirme per Apple MetalFX hoch.",
        settingsMetalFXOnlyMetal: "Nur unter Metal verfügbar.",
        settingsMetalFXFITitle: "MetalFX Frame Interpolation (Beta)",
        settingsMetalFXFISubtitle: "Interpoliert den Top-Screen per GPU-Optical-Flow & MetalFX (30 → 60 FPS, 60 → 120 FPS auf ProMotion).",
        settingsEnhancedTitle: "Enhanced Mode (Beta)",
        settingsEnhancedSubtitle: "Depth-basiertes GTAO, Rim Light, atmosphärischer Nebel und feine Tiefenkanten für den Top-Screen.",
        settingsEnhancedHeader: "Enhanced Mode",
        settingsEnhancedPreset: "Preset",
        settingsEnhancedPresetSubtle: "Dezent",
        settingsEnhancedPresetRemake: "Switch-Remake",
        settingsEnhancedPresetPainterly: "Painterly",
        settingsEnhancedPresetDiorama: "Diorama",
        settingsEnhancedPresetCustom: "Eigene",
        settingsEnhancedSplit: "A/B-Vergleich (Original | Enhanced)",
        settingsEnhancedSplitPos: "Trennlinie",
        settingsEnhancedSSAO: "Kontaktschatten (MXAO/GTAO)",
        settingsEnhancedSunShadows: "Sonnenschatten",
        settingsEnhancedShadowMode: "Schatten-Modus",
        settingsEnhancedShadowModeSS: "Screen-Space",
        settingsEnhancedShadowMode3D: "3D Shadow Map (Beta)",
        settingsEnhancedShadowLength: "Schattenlänge",
        settingsEnhancedElevation: "Sonnenhöhe",
        settingsEnhancedFov: "Kamera-FOV (Schatten)",
        settingsEnhancedRelight: "Warm/Cool Relighting",
        settingsEnhancedBloom: "Soft Bloom",
        settingsEnhancedDoF: "Tilt-Shift / Tiefenunschärfe",
        settingsEnhancedKuwahara: "Kuwahara-Filter (Gemalt)",
        settingsEnhancedGrade: "Kontrast & Vibrance",
        settingsEnhancedStrength: "Stärke",
        settingsEnhancedRadius: "Radius",
        settingsEnhancedRim: "Rim Light",
        settingsEnhancedAngle: "Winkel",
        settingsEnhancedColor: "Farbe",
        settingsEnhancedFog: "Depth Fog",
        settingsEnhancedFogStart: "Start",
        settingsEnhancedFogEnd: "Ende",
        settingsEnhancedOutline: "Depth-Outline",
        settingsEnhancedSubdiv: "Geometrie-Glättung (Beta)",
        settingsEnhancedSubdivLevel: "Unterteilung",
        settingsAnisotropicFiltering: "Anisotrope Filterung",
        settingsShaderSyncHeader: "Shader & Synchronisation",
        settingsAsyncVulkanTitle: "Asynchrone Shader-Kompilierung (Vulkan)",
        settingsAsyncVulkanSubtitle: "Kompiliert SPIR-V/MoltenVK-Pipelines asynchron im Hintergrund.",
        settingsAsyncMetalTitle: "Asynchrone Shader-Kompilierung (Metal)",
        settingsAsyncMetalSubtitle: "Nutzt den 0-ms-Hybrid-Ubershader-Fallback gegen Shader-Ruckler.",
        settingsUseDiskShaderCache: "Shader-Disk-Cache verwenden",
        settingsScreenLayoutHeader: "Bildschirm-Layout",
        settingsScreenLayout: "Screen-Layout",
        settingsSwapScreens: "Bildschirme tauschen",
        settingsAudioOutputHeader: "Ausgabe",
        settingsAudioVolume: "Lautstärke",
        settingsAudioSoundModeLabel: "3DS-Soundmodus",
        settingsSoundModeMono: "Mono",
        settingsSoundModeStereo: "Stereo",
        settingsSoundModeSurround: "Surround",
        settingsAudioSoundModeLockedFooter: "Der 3DS-Soundmodus kann nur geändert werden, wenn kein Spiel läuft.",
        settingsAudioStretchTitle: "Audio strecken (Time-Stretching)",
        settingsAudioStretchSubtitle: "Gleicht leichte Schwankungen der Emulationsgeschwindigkeit aus.",
        settingsAudioBackendHeader: "Audio-Backend",
        settingsAudioOutputLabel: "Audio-Output",
        settingsAudioBackendLabel: "Backend",
        settingsAudioBackendAutoCoreAudio: "CoreAudio (Nativ)",
        settingsAudioBackendCubeb: "Cubeb (Fallback)",
        settingsAudioActiveDeviceLabel: "Aktive Ausgabe",
        settingsSystemLockedBanner: "Konsolenprofil-, Regions- und Systemuhr-Einstellungen können nur geändert werden, wenn kein Spiel läuft.",
        settingsConsoleRegionHeader: "Konsole & Region",
        settingsNew3DSMode: "New-3DS-Modus",
        settingsEmulatedRegion: "Emulierte Region",
        settingsConsoleRegionFooter: "Änderungen an New-3DS-Modus und Region werden beim nächsten Spielstart aktiv.",
        settingsUserProfileHeader: "3DS-Benutzerprofil",
        settingsUsernameLabel: "Benutzername",
        settingsBirthdayLabel: "Geburtstag",
        settingsBirthMonthLabel: "Monat",
        settingsBirthDayLabel: "Tag",
        settingsSystemLanguageLabel: "3DS-Systemsprache (Spielsprache)",
        settingsLanguageAutoRegionHint: "Hinweis: Bei automatischer Region kann die Sprache je nach Spielregion überschrieben werden.",
        settingsCountryLabel: "Land",
        settingsCountryRegionWarning: "Hinweis: Dieses Land passt nicht zur gewählten Region. Manche Spiele erwarten eine passende Kombination.",
        settingsPlayCoinsLabel: "Spielmünzen",
        settingsProfileSaveErrorTitle: "3DS-Profil konnte nicht gespeichert werden",
        settingsClockHeader: "Systemuhr",
        settingsClockModeLabel: "Uhrzeit-Modus",
        settingsClockSystemTime: "Echtzeit (Systemuhr)",
        settingsClockFixedTime: "Benutzerdefiniertes Datum",
        settingsClockStartupTimeLabel: "Startdatum & Uhrzeit",
        settingsClockOffsetDaysLabel: "Zeitversatz (Tage)",
        settingsClockOffsetHoursLabel: "Stunden",
        settingsClockOffsetMinutesLabel: "Minuten",
        settingsClockResetOffset: "Zurücksetzen (0)",
        settingsClockPreviewLabel: "Resultierende 3DS-Zeit",
        settingsClockFooter: "Änderungen an der Systemuhr werden beim nächsten Spielstart wirksam.",
        settingsSpeedHeader: "Emulationsgeschwindigkeit",
        settingsLimitEmulationSpeed: "Emulationsgeschwindigkeit begrenzen",
        settingsSpeedLimitLabel: "Limit",
        promptAddFolderButton: "Hinzufügen",
        promptAddFolderMessage: "Wähle einen oder mehrere Ordner mit 3DS-ROMs (.3ds, .cci, .cxi, .3dsx)",
        promptOpenROMButton: "Starten",
        badgeInstalled: "Installiert",
        badgeCustomSettingsHelp: "Eigene Spieleinstellungen aktiv",
        actionPlay: "Spielen",
        contextGameDetails: "Spiel-Details & Dateien…",
        contextGameSettings: "Spieleinstellungen…",
        contextGameFoldersMenu: "Spiel-Ordner",
        contextOpenSaveFolder: "Spielstand-Ordner öffnen",
        contextOpenExtDataFolder: "ExtData-Ordner öffnen",
        contextOpenModsFolder: "Mods-Ordner öffnen",
        contextOpenCustomTexturesFolder: "Custom-Texturen-Ordner öffnen",
        contextManageROMFolders: "ROM-Ordner verwalten…",
        titleIDLabel: "Title-ID",
        manageFoldersTitle: "ROM-Ordner verwalten",
        manageFoldersSubtitle: "Ordner werden automatisch auf unterstützte 3DS-Dateien durchsucht.",
        manageFoldersEmpty: "Keine ROM-Ordner konfiguriert.",
        toggleShowInstalledSDMCLong: "Installierte SDMC-Titel (00040000 / 00040002) anzeigen",
        buttonAddFolder: "Ordner hinzufügen…",
        searchPrompt: "Titel, Publisher oder Title-ID suchen",
        toolbarAddFolder: "Ordner hinzufügen",
        toolbarAddFolderHelp: "ROM-Ordner hinzufügen (⌘⇧O)",
        toolbarOpenROM: "ROM öffnen",
        toolbarOpenROMHelp: "Einzelne ROM öffnen (⌘O)",
        toolbarViewMode: "Ansicht",
        toolbarViewModeHelp: "Zwischen Listen- und Rasteransicht wechseln",
        toolbarSettingsHelp: "Einstellungen öffnen (⌘,)",
        buttonResetSearch: "Suche zurücksetzen",
        buttonSelectROMFolder: "ROM-Ordner auswählen",
        buttonOpenSingleROM: "Einzelne ROM öffnen",
        statusManageFolders: "Ordner verwalten",
        statusOpenGraphicsSettingsHelp: "Grafikeinstellungen öffnen",
        statusScanningLibrary: "Scanne Spielebibliothek…",
        emptyScanningHeadline: "Bibliothek wird gescannt…",
        emptySearchHeadline: "Keine Treffer gefunden",
        emptyLibraryHeadline: "Noch keine 3DS-Spiele in der Bibliothek",
        emptySearchSubtitle: "Passe den Suchbegriff an oder setze das Suchfeld zurück.",
        emptyLibrarySubtitle: "Wähle einen Ordner mit deinen .3ds-, .cci-, .cxi- oder .3dsx-Dateien aus oder starte direkt eine einzelne ROM.",
        inspectorTabOverview: "Übersicht & Dateien",
        inspectorTabSettings: "Spieleinstellungen",
        inspectorRunningBadge: "Läuft gerade",
        inspectorCopyTitleIDHelp: "Title-ID in die Zwischenablage kopieren",
        inspectorCopyTitleIDShortHelp: "Title-ID kopieren",
        inspectorMetadataSection: "Metadaten & Speicherort",
        inspectorNotPresentHomebrew: "Nicht vorhanden (Homebrew / ELF)",
        inspectorExtDataID: "ExtData-ID",
        inspectorFileSize: "Dateigröße",
        inspectorLocation: "Speicherort",
        inspectorLocationInstalled: "Installiert (SDMC / NAND)",
        inspectorLocationROMFile: "ROM-Datei",
        inspectorFilePath: "Dateipfad",
        inspectorFoldersSection: "Spiel-Ordner",
        inspectorSaveDataFolder: "Spielstand-Ordner (Save Data)",
        inspectorExtDataFolder: "Extra-Data-Ordner (ExtData)",
        inspectorModsFolder: "Mods-Ordner",
        inspectorCustomTexturesFolder: "Custom-Texturen-Ordner",
        inspectorFolderExists: "Vorhanden",
        inspectorFolderEmpty: "Noch leer",
        inspectorFolderWillCreate: "Wird beim Öffnen erstellt",
        inspectorOpenFolder: "Ordner öffnen",
        inspectorShaderCacheSection: "Metal-Shader-Cache",
        inspectorNoCache: "Kein Cache vorhanden",
        inspectorClearShaderCache: "Metal-Shader-Cache leeren",
        inspectorClearCacheAlertTitle: "Metal-Shader-Cache leeren?",
        inspectorClearCacheConfirm: "Cache leeren",
        inspectorClearCacheDisabledRunning: "Der Shader-Cache kann nicht geleert werden, während dieses Spiel läuft.",
        inspectorManagementSection: "Verwaltung",
        inspectorHomebrewOverviewNotice: "Save-, Mod-, Custom-Texturen-, Metal-Cache-Verwaltung und individuelle Spieleinstellungen sind nur für 3DS-Anwendungen mit gültiger Title-ID verfügbar.",
        inspectorHomebrewSettingsNotice: "Für Homebrew-Dateien ohne Title-ID können keine individuellen Spieleinstellungen gespeichert werden. Es gelten die globalen Einstellungen.",
        inspectorUsingCustomOverrides: "Dieses Spiel nutzt eigene Einstellungen",
        inspectorFollowingGlobal: "Alle Einstellungen folgen den globalen Vorgaben",
        inspectorResetAllToGlobal: "Alle auf Global zurücksetzen",
        inspectorLiveSettingsBanner: "Live-Optionen (Auflösung, Upscaling, Filterung, Layout, Framelimit, VSync) greifen sofort. Grafik-API, New-3DS, Region, Disk-Shader-Cache und Custom-Texturen werden beim nächsten Start wirksam.",
        inspectorGroupGraphics: "Grafik",
        inspectorGroupDisplay: "Anzeige",
        inspectorGroupSystem: "System & Emulation",
        inspectorResolution: "Auflösung",
        inspectorMetalFXUpscaling: "MetalFX Upscaling",
        inspectorMetalFXFrameInterpolation: "MetalFX Frame Interpolation",
        inspectorAsyncShadersMetal: "Async-Shader (Metal)",
        inspectorAsyncShadersVulkan: "Async-Shader (Vulkan)",
        inspectorDiskShaderCache: "Disk-Shader-Cache",
        inspectorCustomTextures: "Custom-Texturen",
        inspectorRegion: "Region",
        inspectorFrameLimitEnabled: "Framelimit aktiv",
        inspectorFrameLimitPercent: "Framelimit (%)",
        inspectorCustomValue: "Eigener Wert",
        inspectorAutoSaveFooter: "Änderungen werden automatisch gespeichert.",
        controllerGroupFace: "Aktionstasten A / B / X / Y",
        controllerGroupShoulder: "Schultertasten L / R / ZL / ZR",
        controllerGroupCirclePad: "Circle Pad",
        controllerGroupDPad: "Steuerkreuz (D-Pad)",
        controllerGroupSystem: "Systemtasten",
        controllerPressKeyPrompt: "Taste drücken…",
        controllerPressKeyEscPrompt: "Taste drücken… (Esc = Abbruch)",
        controllerClickToBindHint: "Taste anklicken zum Belegen",
        controllerRebindGamepadOrKeyHelp: "Gamepad-Taste oder Tastaturtaste neu belegen",
        controllerClickToRebindHelp: "Klicken zum Neubelegen",
        controllerGamepadDetectedFallback: "Gamepad erkannt",
        controllerNoGamepad: "Kein Gamepad verbunden (Tastatur aktiv)",
        controllerRefreshStatusHelp: "Controller-Status aktualisieren",
        controllerAutoUseGamepad: "Gamepad automatisch verwenden",
        controllerMotionTitle: "Gyroskop-Steuerung (Motion)",
        controllerTouchpadTitle: "DualSense-/DS4-Touchpad als Touchscreen",
        controllerHapticsTitle: "CoreHaptics-Feedback",
        controllerTestHaptics: "Testen",
        controllerFeaturesSection: "Native Controller-Funktionen",
        controllerBackendNativeBadge: "GameController",
        controllerBackendSDLBadge: "SDL2",
        controllerBatteryCharging: "Lädt",
        controllerBatteryFull: "Voll",
        viewportStop: "Stopp",
        viewportStopReturnHelp: "Emulation stoppen und zur Bibliothek zurückkehren (⌘.)",
        viewportStopHelp: "Emulation stoppen (⌘.)",
        viewportResumeHotkeyHelp: "Fortsetzen (⌘P)",
        viewportPauseHotkeyHelp: "Pausieren (⌘P)",
        viewportSwitchLayoutHelp: "Screen-Layout wechseln",
        viewportScreenshot: "Screenshot",
        viewportSaveScreenshotHelp: "Screenshot speichern",
        viewportPausedStatus: "Pausiert",
        screenshotPausedToast: "Für Screenshot bitte Emulation fortsetzen",
        screenshotFolderErrorToast: "Screenshot-Ordner konnte nicht erstellt werden",
        screenshotSavedPrefix: "Screenshot gespeichert",
        toolbarSaveStates: "Spielstände",
        saveStateSlotPrefix: "Slot",
        saveStateEmpty: "leer",
        saveStateSavedPrefix: "Spielstand gespeichert",
        saveStateLoadedPrefix: "Spielstand geladen",
        saveStateFailedToast: "Spielstand konnte nicht gespeichert/geladen werden",
        saveStateNotFoundToast: "Kein Spielstand in diesem Slot vorhanden",
        saveStateBuildMismatchToast: "Spielstand stammt von einem anderen Build — bitte neu speichern",
        appletKeyboardDefaultTitle: "Texteingabe",
        appletKeyboardNumPadOnly: "Nur Zifferneingabe",
        appletKeyboardPromptFallback: "Text eingeben…",
        appletKeyboardForgotFallback: "Vergessen",
        appletKeyboardErrorTitle: "Eingabefehler",
        appletKeyboardErrorFallback: "Unbekannter Eingabefehler.",
        appletMiiDefaultTitle: "Mii auswählen",
        appletMiiStandardName: "Standard-Mii",
        appletMiiSystemDefault: "System-Standard",
        appletMiiStandardBadge: "Standard"
    )

    static let english = L10nStrings(
        language: .english,
        ok: "OK",
        cancel: "Cancel",
        done: "Done",
        reset: "Reset",
        unknown: "Unknown",
        enabled: "On",
        disabled: "Off",
        auto: "Auto",
        standardLabel: "Default",
        revealInFinder: "Reveal in Finder",
        settings: "Settings",
        menuOpenROM: "Open ROM…",
        menuInstallCIA: "Install CIA…",
        menuAddROMFolder: "Add ROM Folder…",
        menuRefreshLibrary: "Refresh Library",
        toolbarInstallCIA: "Install CIA",
        toolbarInstallCIAHelp: "Install a CIA update, DLC, or title (.cia, .bcia, .zcia)",
        ciaInstallingPrefix: "Installing",
        ciaInstallSuccessTitle: "CIA Installed",
        ciaInstallSuccessMessage: "All selected CIA files were installed successfully.",
        ciaInstallErrorTitle: "CIA Installation Failed",
        ciaInstallErrorEncrypted: "The CIA file is encrypted and cannot be installed.",
        ciaInstallErrorInvalid: "The selected file is not a valid CIA file.",
        ciaInstallErrorOpenFailed: "Could not open the selected CIA file.",
        ciaInstallErrorNotFound: "The selected CIA file could not be found.",
        ciaInstallErrorAborted: "The installation was aborted. Check the log for details.",
        ciaInstallErrorBusy: "Stop the running game before installing a CIA file.",
        menuEmulation: "Emulation",
        menuResume: "Resume",
        menuPause: "Pause",
        menuStopEmulation: "Stop Emulation",
        menuTakeScreenshot: "Take Screenshot",
        menuSaveState: "Save State",
        menuLoadState: "Load State",
        menuPreferGamepad: "Prefer Gamepad",
        alertEmulationErrorTitle: "Emulation Error",
        categoryGeneral: "General",
        categoryGraphics: "Graphics",
        categoryAudio: "Audio",
        categoryControls: "Controls",
        categorySystem: "System",
        layoutStandard: "Default",
        layoutSingleScreen: "Single Screen",
        layoutLargeScreen: "Large Screen",
        layoutSideBySide: "Side by Side",
        layoutHybrid: "Hybrid",
        settingsROMFoldersSection: "ROM Folders",
        settingsNoROMFolders: "No ROM folders added yet.",
        settingsRemoveFolderHelp: "Remove folder",
        settingsRescan: "Rescan",
        settingsShowInstalledSDMC: "Show installed SDMC titles",
        settingsBehaviorAndUserData: "Behavior & User Data",
        settingsAppLanguage: "App Language",
        settingsDefaultView: "Default View",
        settingsViewList: "List",
        settingsViewGrid: "Grid",
        settingsUserFolder: "User Folder",
        settingsOpenInFinder: "Open in Finder",
        settingsResetSection: "Reset",
        settingsRestoreDefaultsTitle: "Restore Default Settings",
        settingsRestoreDefaultsSubtitle: "Resets graphics, audio, control, and system options to defaults.",
        settingsRendererHeader: "Renderer & Graphics API",
        settingsGraphicsAPI: "Graphics API",
        settingsMetalRecommended: "Metal (Recommended)",
        settingsVulkanMoltenVK: "Vulkan (MoltenVK)",
        settingsGraphicsAPILockedFooter: "Graphics API can only be changed when no game is running.",
        settingsResolutionHeader: "Resolution & Image Quality",
        settingsResolutionScale: "Resolution Scale",
        settingsResolutionAutoWindow: "Auto (Window Size)",
        settingsNativeSuffix: "Native",
        settingsMetalFXTitle: "MetalFX Spatial Upscaling",
        settingsMetalFXSubtitle: "Upscales rendered 3DS screens using Apple MetalFX.",
        settingsMetalFXOnlyMetal: "Only available with Metal.",
        settingsMetalFXFITitle: "MetalFX Frame Interpolation (Beta)",
        settingsMetalFXFISubtitle: "Interpolates the top screen via GPU optical flow & MetalFX (30 → 60 FPS, 60 → 120 FPS on ProMotion).",
        settingsEnhancedTitle: "Enhanced Mode (Beta)",
        settingsEnhancedSubtitle: "Depth-based GTAO, rim light, atmospheric fog, and subtle depth outlines for the top screen.",
        settingsEnhancedHeader: "Enhanced Mode",
        settingsEnhancedPreset: "Preset",
        settingsEnhancedPresetSubtle: "Subtle",
        settingsEnhancedPresetRemake: "Switch Remake",
        settingsEnhancedPresetPainterly: "Painterly",
        settingsEnhancedPresetDiorama: "Diorama",
        settingsEnhancedPresetCustom: "Custom",
        settingsEnhancedSplit: "A/B Split (Original | Enhanced)",
        settingsEnhancedSplitPos: "Divider",
        settingsEnhancedSSAO: "Contact Shadows (MXAO/GTAO)",
        settingsEnhancedSunShadows: "Sun Shadows",
        settingsEnhancedShadowMode: "Shadow Mode",
        settingsEnhancedShadowModeSS: "Screen-Space",
        settingsEnhancedShadowMode3D: "3D Shadow Map (Beta)",
        settingsEnhancedShadowLength: "Shadow Length",
        settingsEnhancedElevation: "Sun Elevation",
        settingsEnhancedFov: "Camera FOV (Shadows)",
        settingsEnhancedRelight: "Warm/Cool Relighting",
        settingsEnhancedBloom: "Soft Bloom",
        settingsEnhancedDoF: "Tilt-Shift / DoF",
        settingsEnhancedKuwahara: "Kuwahara Filter (Painterly)",
        settingsEnhancedGrade: "Contrast & Vibrance",
        settingsEnhancedStrength: "Strength",
        settingsEnhancedRadius: "Radius",
        settingsEnhancedRim: "Rim Light",
        settingsEnhancedAngle: "Angle",
        settingsEnhancedColor: "Color",
        settingsEnhancedFog: "Depth Fog",
        settingsEnhancedFogStart: "Start",
        settingsEnhancedFogEnd: "End",
        settingsEnhancedOutline: "Depth Outline",
        settingsEnhancedSubdiv: "Mesh Subdivision (Beta)",
        settingsEnhancedSubdivLevel: "Subdivision",
        settingsAnisotropicFiltering: "Anisotropic Filtering",
        settingsShaderSyncHeader: "Shaders & Synchronization",
        settingsAsyncVulkanTitle: "Asynchronous Shader Compilation (Vulkan)",
        settingsAsyncVulkanSubtitle: "Compiles SPIR-V/MoltenVK pipelines asynchronously in the background.",
        settingsAsyncMetalTitle: "Asynchronous Shader Compilation (Metal)",
        settingsAsyncMetalSubtitle: "Uses the 0 ms hybrid ubershader fallback to prevent shader stutter.",
        settingsUseDiskShaderCache: "Use Disk Shader Cache",
        settingsScreenLayoutHeader: "Screen Layout",
        settingsScreenLayout: "Screen Layout",
        settingsSwapScreens: "Swap Screens",
        settingsAudioOutputHeader: "Output",
        settingsAudioVolume: "Volume",
        settingsAudioSoundModeLabel: "3DS Sound Output Mode",
        settingsSoundModeMono: "Mono",
        settingsSoundModeStereo: "Stereo",
        settingsSoundModeSurround: "Surround",
        settingsAudioSoundModeLockedFooter: "3DS sound output mode can only be changed when no game is running.",
        settingsAudioStretchTitle: "Audio Time-Stretching",
        settingsAudioStretchSubtitle: "Smooths out minor variations in emulation speed.",
        settingsAudioBackendHeader: "Audio Backend",
        settingsAudioOutputLabel: "Audio Output",
        settingsAudioBackendLabel: "Backend",
        settingsAudioBackendAutoCoreAudio: "CoreAudio (Native)",
        settingsAudioBackendCubeb: "Cubeb (Fallback)",
        settingsAudioActiveDeviceLabel: "Active Output",
        settingsSystemLockedBanner: "Console profile, region, and system clock settings can only be changed when no game is running.",
        settingsConsoleRegionHeader: "Console & Region",
        settingsNew3DSMode: "New 3DS Mode",
        settingsEmulatedRegion: "Emulated Region",
        settingsConsoleRegionFooter: "Changes to New 3DS mode and region take effect on the next game launch.",
        settingsUserProfileHeader: "3DS User Profile",
        settingsUsernameLabel: "Username",
        settingsBirthdayLabel: "Birthday",
        settingsBirthMonthLabel: "Month",
        settingsBirthDayLabel: "Day",
        settingsSystemLanguageLabel: "3DS System Language (Game Language)",
        settingsLanguageAutoRegionHint: "Note: When region is set to Auto, the language may be overridden depending on the game's region.",
        settingsCountryLabel: "Country",
        settingsCountryRegionWarning: "Warning: This country does not match the selected region. Some games expect a matching region/country pair.",
        settingsPlayCoinsLabel: "Play Coins",
        settingsProfileSaveErrorTitle: "Could Not Save 3DS Profile",
        settingsClockHeader: "System Clock",
        settingsClockModeLabel: "Clock Mode",
        settingsClockSystemTime: "System Clock",
        settingsClockFixedTime: "Fixed Time",
        settingsClockStartupTimeLabel: "Startup Date & Time",
        settingsClockOffsetDaysLabel: "Offset (Days)",
        settingsClockOffsetHoursLabel: "Hours",
        settingsClockOffsetMinutesLabel: "Minutes",
        settingsClockResetOffset: "Reset (0)",
        settingsClockPreviewLabel: "Resulting 3DS Time",
        settingsClockFooter: "System clock changes take effect on the next game launch.",
        settingsSpeedHeader: "Emulation Speed",
        settingsLimitEmulationSpeed: "Limit Emulation Speed",
        settingsSpeedLimitLabel: "Limit",
        promptAddFolderButton: "Add",
        promptAddFolderMessage: "Choose one or more folders with 3DS ROMs (.3ds, .cci, .cxi, .3dsx)",
        promptOpenROMButton: "Launch",
        badgeInstalled: "Installed",
        badgeCustomSettingsHelp: "Custom game settings active",
        actionPlay: "Play",
        contextGameDetails: "Game Details & Files…",
        contextGameSettings: "Game Settings…",
        contextGameFoldersMenu: "Game Folders",
        contextOpenSaveFolder: "Open Save Data Folder",
        contextOpenExtDataFolder: "Open ExtData Folder",
        contextOpenModsFolder: "Open Mods Folder",
        contextOpenCustomTexturesFolder: "Open Custom Textures Folder",
        contextManageROMFolders: "Manage ROM Folders…",
        titleIDLabel: "Title ID",
        manageFoldersTitle: "Manage ROM Folders",
        manageFoldersSubtitle: "Folders are scanned automatically for supported 3DS files.",
        manageFoldersEmpty: "No ROM folders configured.",
        toggleShowInstalledSDMCLong: "Show installed SDMC titles (00040000 / 00040002)",
        buttonAddFolder: "Add Folder…",
        searchPrompt: "Search title, publisher, or Title ID",
        toolbarAddFolder: "Add Folder",
        toolbarAddFolderHelp: "Add ROM Folder (⌘⇧O)",
        toolbarOpenROM: "Open ROM",
        toolbarOpenROMHelp: "Open Single ROM (⌘O)",
        toolbarViewMode: "View",
        toolbarViewModeHelp: "Switch between list and grid view",
        toolbarSettingsHelp: "Open Settings (⌘,)",
        buttonResetSearch: "Clear Search",
        buttonSelectROMFolder: "Choose ROM Folder",
        buttonOpenSingleROM: "Open Single ROM",
        statusManageFolders: "Manage Folders",
        statusOpenGraphicsSettingsHelp: "Open Graphics Settings",
        statusScanningLibrary: "Scanning game library…",
        emptyScanningHeadline: "Scanning library…",
        emptySearchHeadline: "No matches found",
        emptyLibraryHeadline: "No 3DS games in library yet",
        emptySearchSubtitle: "Adjust your search query or clear the search field.",
        emptyLibrarySubtitle: "Choose a folder containing your .3ds, .cci, .cxi, or .3dsx files, or launch a single ROM directly.",
        inspectorTabOverview: "Overview & Files",
        inspectorTabSettings: "Game Settings",
        inspectorRunningBadge: "Running",
        inspectorCopyTitleIDHelp: "Copy Title ID to clipboard",
        inspectorCopyTitleIDShortHelp: "Copy Title ID",
        inspectorMetadataSection: "Metadata & Location",
        inspectorNotPresentHomebrew: "Not available (Homebrew / ELF)",
        inspectorExtDataID: "ExtData ID",
        inspectorFileSize: "File Size",
        inspectorLocation: "Location",
        inspectorLocationInstalled: "Installed (SDMC / NAND)",
        inspectorLocationROMFile: "ROM File",
        inspectorFilePath: "File Path",
        inspectorFoldersSection: "Game Folders",
        inspectorSaveDataFolder: "Save Data Folder",
        inspectorExtDataFolder: "Extra Data Folder (ExtData)",
        inspectorModsFolder: "Mods Folder",
        inspectorCustomTexturesFolder: "Custom Textures Folder",
        inspectorFolderExists: "Exists",
        inspectorFolderEmpty: "Empty",
        inspectorFolderWillCreate: "Created on open",
        inspectorOpenFolder: "Open Folder",
        inspectorShaderCacheSection: "Metal Shader Cache",
        inspectorNoCache: "No cache present",
        inspectorClearShaderCache: "Clear Metal Shader Cache",
        inspectorClearCacheAlertTitle: "Clear Metal Shader Cache?",
        inspectorClearCacheConfirm: "Clear Cache",
        inspectorClearCacheDisabledRunning: "The shader cache cannot be cleared while this game is running.",
        inspectorManagementSection: "Management",
        inspectorHomebrewOverviewNotice: "Save data, mods, custom textures, Metal cache management, and per-game settings are only available for 3DS applications with a valid Title ID.",
        inspectorHomebrewSettingsNotice: "Per-game settings cannot be saved for homebrew files without a Title ID. Global settings apply.",
        inspectorUsingCustomOverrides: "This game uses custom settings",
        inspectorFollowingGlobal: "All settings follow global defaults",
        inspectorResetAllToGlobal: "Reset All to Global",
        inspectorLiveSettingsBanner: "Live options (resolution, upscaling, filtering, layout, frame limit, VSync) apply immediately. Graphics API, New 3DS, region, disk shader cache, and custom textures take effect on next launch.",
        inspectorGroupGraphics: "Graphics",
        inspectorGroupDisplay: "Display",
        inspectorGroupSystem: "System & Emulation",
        inspectorResolution: "Resolution",
        inspectorMetalFXUpscaling: "MetalFX Upscaling",
        inspectorMetalFXFrameInterpolation: "MetalFX Frame Interpolation",
        inspectorAsyncShadersMetal: "Async Shaders (Metal)",
        inspectorAsyncShadersVulkan: "Async Shaders (Vulkan)",
        inspectorDiskShaderCache: "Disk Shader Cache",
        inspectorCustomTextures: "Custom Textures",
        inspectorRegion: "Region",
        inspectorFrameLimitEnabled: "Enable Frame Limit",
        inspectorFrameLimitPercent: "Frame Limit (%)",
        inspectorCustomValue: "Custom Value",
        inspectorAutoSaveFooter: "Changes are saved automatically.",
        controllerGroupFace: "Face Buttons A / B / X / Y",
        controllerGroupShoulder: "Shoulder Buttons L / R / ZL / ZR",
        controllerGroupCirclePad: "Circle Pad",
        controllerGroupDPad: "D-Pad",
        controllerGroupSystem: "System Buttons",
        controllerPressKeyPrompt: "Press a key…",
        controllerPressKeyEscPrompt: "Press a key… (Esc = Cancel)",
        controllerClickToBindHint: "Click a button to bind",
        controllerRebindGamepadOrKeyHelp: "Rebind gamepad button or keyboard key",
        controllerClickToRebindHelp: "Click to rebind",
        controllerGamepadDetectedFallback: "Gamepad detected",
        controllerNoGamepad: "No gamepad connected (keyboard active)",
        controllerRefreshStatusHelp: "Refresh controller status",
        controllerAutoUseGamepad: "Automatically use gamepad",
        controllerMotionTitle: "Gyroscope Motion Controls",
        controllerTouchpadTitle: "DualSense/DS4 Touchpad as Touchscreen",
        controllerHapticsTitle: "CoreHaptics Feedback",
        controllerTestHaptics: "Test",
        controllerFeaturesSection: "Native Controller Features",
        controllerBackendNativeBadge: "GameController",
        controllerBackendSDLBadge: "SDL2",
        controllerBatteryCharging: "Charging",
        controllerBatteryFull: "Full",
        viewportStop: "Stop",
        viewportStopReturnHelp: "Stop emulation and return to library (⌘.)",
        viewportStopHelp: "Stop emulation (⌘.)",
        viewportResumeHotkeyHelp: "Resume (⌘P)",
        viewportPauseHotkeyHelp: "Pause (⌘P)",
        viewportSwitchLayoutHelp: "Switch screen layout",
        viewportScreenshot: "Screenshot",
        viewportSaveScreenshotHelp: "Save screenshot",
        viewportPausedStatus: "Paused",
        screenshotPausedToast: "Resume emulation to take a screenshot",
        screenshotFolderErrorToast: "Could not create screenshots folder",
        screenshotSavedPrefix: "Screenshot saved",
        toolbarSaveStates: "Save States",
        saveStateSlotPrefix: "Slot",
        saveStateEmpty: "empty",
        saveStateSavedPrefix: "State saved",
        saveStateLoadedPrefix: "State loaded",
        saveStateFailedToast: "Could not save/load state",
        saveStateNotFoundToast: "No save state in this slot",
        saveStateBuildMismatchToast: "Save state is from a different build — please re-save",
        appletKeyboardDefaultTitle: "Text Input",
        appletKeyboardNumPadOnly: "Digits only",
        appletKeyboardPromptFallback: "Enter text…",
        appletKeyboardForgotFallback: "I Forgot",
        appletKeyboardErrorTitle: "Input Error",
        appletKeyboardErrorFallback: "Unknown input error.",
        appletMiiDefaultTitle: "Select a Mii",
        appletMiiStandardName: "Default Mii",
        appletMiiSystemDefault: "System Default",
        appletMiiStandardBadge: "Default"
    )
}

@MainActor
final class LocalizationStore: ObservableObject {
    static let shared = LocalizationStore()

    private static let languageKey = "fuji.settings.uiLanguage"

    @Published var preference: AppLanguagePreference {
        didSet {
            UserDefaults.standard.set(preference.rawValue, forKey: Self.languageKey)
            updateResolvedLanguage()
        }
    }

    @Published private(set) var resolvedLanguage: ResolvedLanguage

    private var localeObserver: NSObjectProtocol?

    private init() {
        let raw = UserDefaults.standard.string(forKey: Self.languageKey)
        let parsed = raw.flatMap(AppLanguagePreference.init(rawValue:)) ?? .system
        self.preference = parsed
        self.resolvedLanguage = Self.resolve(parsed)
        FujiCoreController.shared().setUILanguageCode(resolvedLanguage.code)

        localeObserver = NotificationCenter.default.addObserver(
            forName: NSLocale.currentLocaleDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.updateResolvedLanguage()
            }
        }
    }

    var strings: L10nStrings {
        resolvedLanguage == .german ? .german : .english
    }

    var systemResolvedLanguage: ResolvedLanguage {
        Self.detectSystemLanguage()
    }

    var effectiveLocale: Locale {
        Locale(identifier: resolvedLanguage == .german ? "de_DE" : "en_US")
    }

    private func updateResolvedLanguage() {
        let next = Self.resolve(preference)
        if next != resolvedLanguage {
            resolvedLanguage = next
        }
        FujiCoreController.shared().setUILanguageCode(next.code)
    }

    static func detectSystemLanguage() -> ResolvedLanguage {
        for raw in Locale.preferredLanguages {
            let parsed = Locale(identifier: raw)
            let code = parsed.language.languageCode?.identifier.lowercased()
                ?? raw.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map { String($0).lowercased() }
            if code == "de" {
                return .german
            }
            if code == "en" {
                return .english
            }
        }
        return .english
    }

    private static func resolve(_ preference: AppLanguagePreference) -> ResolvedLanguage {
        switch preference {
        case .system:
            return detectSystemLanguage()
        case .german:
            return .german
        case .english:
            return .english
        }
    }

    // MARK: - Language & Option Helpers

    func languagePickerLabel(for pref: AppLanguagePreference) -> String {
        switch pref {
        case .system:
            let detected = systemResolvedLanguage == .german ? "Deutsch" : "English"
            return "System (\(detected))"
        case .german:
            return "Deutsch"
        case .english:
            return "English"
        }
    }

    func globalOption(_ value: String) -> String {
        "Global (\(value))"
    }

    func formatByteCount(_ bytes: UInt64) -> String {
        formatByteCount(Int64(clamping: bytes))
    }

    func formatByteCount(_ bytes: Int64) -> String {
        let clamped = max(bytes, 0)
        if clamped < 1_000 {
            if resolvedLanguage == .german {
                return clamped == 1 ? "1 Byte" : "\(clamped) Bytes"
            }
            return clamped == 1 ? "1 byte" : "\(clamped) bytes"
        }

        let formatter = NumberFormatter()
        formatter.locale = effectiveLocale
        formatter.numberStyle = .decimal
        formatter.usesGroupingSeparator = true

        let value: Double
        let unit: String
        if clamped < 1_000_000 {
            value = Double(clamped) / 1_000.0
            unit = "KB"
            formatter.minimumFractionDigits = 0
            formatter.maximumFractionDigits = 0
        } else if clamped < 1_000_000_000 {
            value = Double(clamped) / 1_000_000.0
            unit = "MB"
            formatter.minimumFractionDigits = 0
            formatter.maximumFractionDigits = 1
        } else if clamped < 1_000_000_000_000 {
            value = Double(clamped) / 1_000_000_000.0
            unit = "GB"
            formatter.minimumFractionDigits = 0
            formatter.maximumFractionDigits = 2
        } else {
            value = Double(clamped) / 1_000_000_000_000.0
            unit = "TB"
            formatter.minimumFractionDigits = 0
            formatter.maximumFractionDigits = 2
        }

        let formattedNumber = formatter.string(from: NSNumber(value: value)) ?? String(format: "%.1f", value)
        return "\(formattedNumber) \(unit)"
    }

    func gamesCountText(total: Int, filtered: Int, isSearching: Bool, isScanning: Bool) -> String {
        if isScanning && total == 0 {
            return strings.statusScanningLibrary
        }
        if isSearching {
            return resolvedLanguage == .german
                ? "\(filtered) von \(total) Spielen"
                : "\(filtered) of \(total) games"
        }
        if resolvedLanguage == .german {
            return total == 1 ? "1 Spiel" : "\(total) Spiele"
        }
        return total == 1 ? "1 game" : "\(total) games"
    }

    func cacheFilesSummary(bytes: UInt64, count: UInt) -> String {
        let sizeString = formatByteCount(bytes)
        if resolvedLanguage == .german {
            return "\(sizeString) (\(count) \(count == 1 ? "Datei" : "Dateien"))"
        }
        return "\(sizeString) (\(count) \(count == 1 ? "file" : "files"))"
    }

    func clearCacheAlertMessage(bytes: UInt64, count: UInt) -> String {
        let sizeString = formatByteCount(bytes)
        if resolvedLanguage == .german {
            return "Alle \(count) gespeicherten Metal-Shader-Cache-Dateien "
                + "(\(sizeString)) für dieses Spiel werden gelöscht. "
                + "Sie werden beim nächsten Spielen bei Bedarf neu kompiliert."
        }
        let fileWord = count == 1 ? "file" : "files"
        return "All \(count) cached Metal shader \(fileWord) (\(sizeString)) for this game will be deleted. "
            + "They will be recompiled as needed on next launch."
    }

    func cacheClearedBanner(count: Int) -> String {
        if resolvedLanguage == .german {
            return "\(count) Cache-\(count == 1 ? "Datei" : "Dateien") gelöscht."
        }
        return "\(count) cache \(count == 1 ? "file" : "files") deleted."
    }

    func maxDigitsAllowed(_ digits: UInt16) -> String {
        if resolvedLanguage == .german {
            return "Maximal \(digits) Ziffern erlaubt"
        }
        return "Maximum \(digits) digits allowed"
    }

    func miiAvailableCount(_ count: Int) -> String {
        if resolvedLanguage == .german {
            return "\(count) verfügbar"
        }
        return "\(count) available"
    }

    func miiAuthorLine(_ author: String) -> String {
        if resolvedLanguage == .german {
            return "Autor: \(author)"
        }
        return "Author: \(author)"
    }

    func miiFallbackName(index: Int) -> String {
        "Mii #\(max(index, 1))"
    }

    func resolutionNativeLabel(scale: Int, width: Int, height: Int) -> String {
        "\(scale)× \(strings.settingsNativeSuffix) (\(width)×\(height))"
    }

    func layoutTitle(for layoutID: Int) -> String {
        switch layoutID {
        case 1: return strings.layoutSingleScreen
        case 2: return strings.layoutLargeScreen
        case 3: return strings.layoutSideBySide
        case 5: return strings.layoutHybrid
        default: return strings.layoutStandard
        }
    }

    func categoryTitle(for category: SettingsCategory) -> String {
        switch category {
        case .general: return strings.categoryGeneral
        case .graphics: return strings.categoryGraphics
        case .audio: return strings.categoryAudio
        case .controls: return strings.categoryControls
        case .system: return strings.categorySystem
        }
    }

    func controlDisplayName(for controlID: String) -> String {
        switch controlID {
        case "button_a": return "A"
        case "button_b": return "B"
        case "button_x": return "X"
        case "button_y": return "Y"
        case "button_l": return "L"
        case "button_r": return "R"
        case "button_zl": return "ZL"
        case "button_zr": return "ZR"
        case "circle_up": return resolvedLanguage == .german ? "Circle Pad Hoch" : "Circle Pad Up"
        case "circle_down": return resolvedLanguage == .german ? "Circle Pad Runter" : "Circle Pad Down"
        case "circle_left": return resolvedLanguage == .german ? "Circle Pad Links" : "Circle Pad Left"
        case "circle_right": return resolvedLanguage == .german ? "Circle Pad Rechts" : "Circle Pad Right"
        case "button_up": return resolvedLanguage == .german ? "D-Pad Hoch" : "D-Pad Up"
        case "button_down": return resolvedLanguage == .german ? "D-Pad Runter" : "D-Pad Down"
        case "button_left": return resolvedLanguage == .german ? "D-Pad Links" : "D-Pad Left"
        case "button_right": return resolvedLanguage == .german ? "D-Pad Rechts" : "D-Pad Right"
        case "button_start": return "Start"
        case "button_select": return "Select"
        case "button_home": return "Home"
        default: return controlID
        }
    }

    func regionDisplayName(for value: Int) -> String {
        switch value {
        case 0: return "Japan"
        case 1: return "USA"
        case 2: return resolvedLanguage == .german ? "Europa" : "Europe"
        case 3: return resolvedLanguage == .german ? "Australien" : "Australia"
        case 4: return "China"
        case 5: return "Korea"
        case 6: return "Taiwan"
        default: return strings.auto
        }
    }

    func consoleLanguageName(for index: Int) -> String {
        switch index {
        case 0: return resolvedLanguage == .german ? "Japanisch (日本語)" : "Japanese (日本語)"
        case 1: return resolvedLanguage == .german ? "Englisch" : "English"
        case 2: return resolvedLanguage == .german ? "Französisch (Français)" : "French (Français)"
        case 3: return resolvedLanguage == .german ? "Deutsch" : "German (Deutsch)"
        case 4: return resolvedLanguage == .german ? "Italienisch (Italiano)" : "Italian (Italiano)"
        case 5: return resolvedLanguage == .german ? "Spanisch (Español)" : "Spanish (Español)"
        case 6: return resolvedLanguage == .german ? "Vereinfachtes Chinesisch (简体中文)" : "Simplified Chinese (简体中文)"
        case 7: return resolvedLanguage == .german ? "Koreanisch (한국어)" : "Korean (한국어)"
        case 8: return resolvedLanguage == .german ? "Niederländisch (Nederlands)" : "Dutch (Nederlands)"
        case 9: return resolvedLanguage == .german ? "Portugiesisch (Português)" : "Portuguese (Português)"
        case 10: return resolvedLanguage == .german ? "Russisch (Русский)" : "Russian (Русский)"
        case 11: return resolvedLanguage == .german ? "Traditionelles Chinesisch (正體中文)" : "Traditional Chinese (正體中文)"
        default: return resolvedLanguage == .german ? "Englisch" : "English"
        }
    }

    func monthName(for month: Int) -> String {
        let germanMonths = [
            "Januar", "Februar", "März", "April", "Mai", "Juni",
            "Juli", "August", "September", "Oktober", "November", "Dezember"
        ]
        let englishMonths = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
        let index = min(max(month, 1), 12) - 1
        return resolvedLanguage == .german ? germanMonths[index] : englishMonths[index]
    }

    func soundOutputModeName(for mode: Int) -> String {
        switch mode {
        case 0: return strings.settingsSoundModeMono
        case 2: return strings.settingsSoundModeSurround
        default: return strings.settingsSoundModeStereo
        }
    }

    func offsetDaysLabel(for days: Int) -> String {
        if resolvedLanguage == .german {
            return abs(days) == 1 ? "\(days) Tag" : "\(days) Tage"
        }
        return abs(days) == 1 ? "\(days) day" : "\(days) days"
    }

    func formatClockPreview(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = effectiveLocale
        formatter.dateStyle = .medium
        formatter.timeStyle = .medium
        return formatter.string(from: date)
    }

    func regionBadge(for rawRegion: String) -> String? {
        let trimmed = rawRegion.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "Unknown" {
            return nil
        }
        if trimmed == "Region Free" {
            return resolvedLanguage == .german ? "Regionfrei" : "Region Free"
        }

        let parts = trimmed
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .map { part -> String in
                switch part {
                case "Japan": return "JPN"
                case "North America": return "USA"
                case "Europe": return "EUR"
                case "Australia": return "AUS"
                case "China": return "CHN"
                case "Korea": return "KOR"
                case "Taiwan": return "TWN"
                default: return part
                }
            }

        if parts.count >= 3 {
            return "Multi"
        }
        return parts.joined(separator: "/")
    }

    func extensionBadge(for game: FujiGameMetadata) -> String {
        if game.isInstalled {
            return strings.badgeInstalled
        }
        let ext = URL(fileURLWithPath: game.path).pathExtension.lowercased()
        if !ext.isEmpty {
            return ".\(ext)"
        }
        return game.fileType
    }

    func listSubtitle(for game: FujiGameMetadata) -> String {
        let pub = game.publisher.trimmingCharacters(in: .whitespacesAndNewlines)
        let tid = game.titleID != 0 ? String(format: "%016llX", game.titleID) : ""

        if !pub.isEmpty && !tid.isEmpty {
            return "\(pub) · \(tid)"
        }
        if !pub.isEmpty {
            return pub
        }
        if !tid.isEmpty {
            return tid
        }
        return formatByteCount(game.fileSize)
    }

    func keyboardValidationMessage(
        for error: FujiKeyboardValidationError,
        maxTextLength: UInt16,
        maxDigits: UInt16
    ) -> String? {
        switch error {
        case .none:
            return nil
        case .maxDigitsExceeded:
            if resolvedLanguage == .german {
                return "Maximal \(maxDigits) Ziffern erlaubt."
            }
            return "Maximum \(maxDigits) digits allowed."
        case .atSignNotAllowed:
            return resolvedLanguage == .german
                ? "Das Zeichen '@' ist nicht erlaubt."
                : "The '@' character is not allowed."
        case .percentNotAllowed:
            return resolvedLanguage == .german
                ? "Das Zeichen '%' ist nicht erlaubt."
                : "The '%' character is not allowed."
        case .backslashNotAllowed:
            return resolvedLanguage == .german
                ? "Das Zeichen '\\' ist nicht erlaubt."
                : "The '\\' character is not allowed."
        case .profanityNotAllowed:
            return resolvedLanguage == .german
                ? "Diese Eingabe ist nicht zulässig."
                : "This input is not allowed."
        case .callbackFailed:
            return resolvedLanguage == .german
                ? "Die Eingabe wurde von der Anwendung abgelehnt."
                : "The input was rejected by the application."
        case .fixedLengthRequired:
            if resolvedLanguage == .german {
                return "Es sind genau \(maxTextLength) Zeichen erforderlich."
            }
            return "Exactly \(maxTextLength) characters are required."
        case .maxLengthExceeded:
            if resolvedLanguage == .german {
                return "Maximal \(maxTextLength) Zeichen erlaubt."
            }
            return "Maximum \(maxTextLength) characters allowed."
        case .blankInputNotAllowed:
            return resolvedLanguage == .german
                ? "Bitte einen nicht-leeren Text eingeben (nicht nur Leerzeichen)."
                : "Please enter non-blank text (not just spaces)."
        case .emptyInputNotAllowed:
            return resolvedLanguage == .german
                ? "Die Eingabe darf nicht leer sein."
                : "Input must not be empty."
        case .buttonOutOfRange, .unknown:
            return resolvedLanguage == .german ? "Ungültige Eingabe." : "Invalid input."
        @unknown default:
            return resolvedLanguage == .german ? "Ungültige Eingabe." : "Invalid input."
        }
    }

    func screenshotErrorMessage(for error: NSError) -> String {
        if error.domain == FujiScreenshotErrorDomain,
           let code = FujiScreenshotErrorCode(rawValue: error.code) {
            switch code {
            case .noRunningGame:
                return resolvedLanguage == .german
                    ? "Es läuft aktuell kein Spiel."
                    : "No game is currently running."
            case .paused:
                return resolvedLanguage == .german
                    ? "Während Pause ist kein Screenshot möglich."
                    : "Cannot take a screenshot while paused."
            case .notReady:
                return resolvedLanguage == .german
                    ? "Emulation ist nicht bereit."
                    : "Emulation is not ready."
            case .unsupportedInSoftwareRenderer:
                return resolvedLanguage == .german
                    ? "Screenshots werden im Software-Renderer derzeit nicht unterstützt."
                    : "Screenshots are currently not supported in the software renderer."
            case .alreadyInProgress:
                return resolvedLanguage == .german
                    ? "Ein Screenshot wird bereits erstellt."
                    : "A screenshot is already being captured."
            case .bitmapBufferFailed:
                return resolvedLanguage == .german
                    ? "Bitmap-Puffer konnte nicht erstellt werden."
                    : "Failed to allocate bitmap buffer."
            case .writeFailed:
                return resolvedLanguage == .german
                    ? "Screenshot konnte nicht gespeichert werden."
                    : "Failed to save screenshot."
            @unknown default:
                break
            }
        }
        return resolvedLanguage == .german
            ? "Screenshot konnte nicht erstellt werden."
            : "Could not capture screenshot."
    }
}

private extension ResolvedLanguage {
    var code: String { rawValue }
}
