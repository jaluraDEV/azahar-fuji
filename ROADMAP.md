# Azahar Fuji — Apple Silicon Roadmap

Lebendes Ziel- und Architektur-Dokument für die großen Major-Updates nach **`v0.2.1`**. Fokus: **echte Plattform-Sprünge auf Apple Silicon**, keine Kleinigkeiten.

> **Stand:** `v0.4.0` (Dezember 2026, Apple M6 verifiziert)  
> **Ziel-Plattform:** Apple Silicon (`arm64`), **macOS 15.0+** Baseline, optionale Fast-Paths ab **macOS 26.0+** (wie das Liquid Glass HUD).

---

## Erreichte Baseline (`v0.2.1`)

Bereits umgesetzt und als Regressions-Referenz gesetzt:

- **Native SwiftUI & AppKit App** (ohne Qt), Single-Window-Gameplay, Liquid Glass HUD (`macOS 26+`), ProMotion 120Hz+ Pacing, Game Inspector mit 15 Per-Game-Overrides.
- **Native Metal Engine (`renderer_metal`):**
  - `MeshGS` (Apple7+ Hardware-Geometry via `[[object]]` → `[[mesh]]`, −76 % MSL, 3,5× schnelleres Cold-Compile).
  - **True Zero-Cache Cold Start:** `PicaUberVS` + `PicaUberMeshVS` + `PicaUberFS` (NoDiscard Fast-Path + HW-VS-Bridge, 0 Sync/On-Demand-Stalls, 0 Spikes > 100 ms, 99,59 % Frames < 25 ms bei *Luigi's Mansion 2* @ 4×).
  - **Hardware Early-Z & Apple Silicon HSR** via `MTLViewport` + `setScissorRect:` + No-Op-Blend-Erkennung.
  - **Tile-Memory Framebuffer Fetch & ROG** (`[[color(0)]]`, `[[raster_order_group(0)]]`).
  - **GPU-Reinterpretation & Compute Downscaling:** `RGBA8` ↔ `RGB8`, `D24S8` → `RGBA8`, `self_overlap`, `ColorToBuffer` (−97 % bis −99,98 % Downloads/Readbacks).
  - **MetalFX Spatial Upscaling**, 16× AF, Metal-Post-Processing-Shader (`3DS LCD Color`, `CAS`, `CRT Scanlines`, `Bicubic`).
  - **QoS-Trennung & Sharded Cache:** `QOS_CLASS_USER_INTERACTIVE` (Emu/Present) vs. `QOS_CLASS_USER_INITIATED` (Compile-Worker), `.mtlc` v8 + sharded `MTLBinaryArchive`.

---

## Leitprinzipien

1. **Baseline erhalten:** `macOS 15.0` bleibt funktionsfähig; `macOS 26+`-Features (`MTL4*`, `MTLFXFrameInterpolator`) laufen hinter `@available(macOS 26.0, *)` + Runtime-Capability-Check.
2. **Kein Rückschritt beim Cold-Start:** Jede `v0.3`-Änderung muss gegen die `v0.2.1`-Metriken (`sync_lib=0`, `sync_pso=0`, `uber_ondemand=0`, Spikes > 100 ms) bestehen.
3. **Konservative Fallbacks:** Bei Genauigkeits-sensitiven Änderungen (z. B. `half`/FP16, Motion-Vector-Heuristiken, `ETC1`-Hardware-Layout) gibt es Per-Game- bzw. Global-Toggles zum schnellen A/B-Testen.
4. **Saubere Messbarkeit:** Erst Baseline mit `metal_headless_bench` / Real-World-Lauf sichern, dann jeden Baustein isoliert verifizieren.

---

## `v0.3` — Apple Silicon Engine Peak *(abgeschlossen)*

Ziel: Den größten verbleibenden Performance-, Bandbreiten-, VRAM- und Akku-Hebel in `renderer_metal` und im MSL-Codegen heben.

### Checkliste & empfohlene Reihenfolge

- [x] **Phase 1 — TBDR-Speicherarchitektur (`macOS 15+`):** `MTLResidencySet` + `MTLStorageModeMemoryless` + `MTLHeap` *(umgesetzt & mit `MTL_DEBUG_LAYER=1` verifiziert; Real-World-Game-Benchmark offen)*
  - **Ist-Zustand:** Keine Nutzung von `MTLResidencySet`, `MTLStorageModeMemoryless`, `MTLHeap` oder `MTLResourceHazardTrackingModeUntracked`. Jede `Surface` (inkl. `SurfaceMSAA`) wird einzeln als `MTLStorageModePrivate` allokiert (`src/video_core/renderer_metal/mtl_texture_runtime.mm`).
  - **Ziel:**
    - `MTLResidencySet` in `Scheduler`/`Device` statt per-Command-Buffer-Residency-Tracking.
    - Temporäre MSAA- und Depth/Stencil-Attachments als `MTLStorageModeMemoryless` mit `MTLStoreActionMultisampleResolve` / `MTLStoreActionDontCare` → 0 Byte DRAM-Traffic für MSAA auf On-Chip-Tile-Memory.
    - `MTLHeap` (Placement Heap mit Aliasing) als Textur-/RT-Pool gegen Fragmentierung und Allokations-Overhead.
    - *(Optional nach Stabilisierung)* Explizite `MTLFence`/Barrier-Synchronisation für `MTLResourceHazardTrackingModeUntracked`.
  - **Betroffene Dateien:** `mtl_device.{h,mm}`, `mtl_scheduler.{h,mm}`, `mtl_texture_runtime.{h,mm}`, `mtl_blit_helper.mm`.

- [x] **Phase 2 — GPU-Compute-Texture-Pipeline & Hardware-ETC1 (`MTLPixelFormatETC2_RGB8`)** *(umgesetzt & bit-exakt mit `MTL_DEBUG_LAYER=1` verifiziert; Real-World-Game-Benchmark offen)*
  - **Ist-Zustand:** `ETC1` und `ETC1A4` werden in `mtl_device.mm` auf `RGBA8` abgebildet; `texture_decode.cpp` decodiert `ETC1`/`ETC1A4` und `MortonInterleave` auf der CPU. `D24S8`-Uploads werden in `mtl_texture_runtime.mm` per CPU-Schleife entpackt.
  - **Ziel:**
    - Roh-Upload in GPU-Buffer → parallele Metal-Compute-Kernels für Morton-Unswizzle, `RGBA8`-Channel-Swap, `D24S8`-Unpack und `ETC1A4`-Decode.
    - `ETC1` (8-Byte-Endian-Swap je 4×4-Subtile) direkt in **`MTLPixelFormatETC2_RGB8`** — natives Apple-Silicon-Hardware-Sampling (**4× weniger VRAM & Bandbreite** vs. `RGBA8`).
    - Fallback auf CPU-Decode für Rand-/Mip-/Sonderfälle erhalten.
  - **Betroffene Dateien:** `mtl_device.mm`, `mtl_texture_runtime.{h,mm}`, `mtl_blit_helper.{h,mm}`, `src/video_core/host_shaders/metal_blit.metal`, Anbindung an `RasterizerCache`.
  - **Risiko:** `ETC1`-Subtile-Byte-Order, Mip-Level-Alignment und `ETC1`-vs.-`ETC2`-Randfälle (bit-exakt gegen CPU-Decoder testen).

- [x] **Phase 3 — Mixed-Precision (`half`/FP16) & Shader-Spezialisierung (`MTLFunctionConstantValues` / Binary Linking)** *(umgesetzt & mit `MTL_DEBUG_LAYER=1` verifiziert; Real-World-Game-Benchmark offen)*
  - **Ist-Zustand (vor Phase 3):** `src/video_core/shader/generator/msl_*.cpp` hatte `0` `half`-Verwendungen vs. `666` `float`-Verwendungen; `Device::CompileShaderLibrary` (`mtl_device.mm`) rief `newLibraryWithSource:options:nil` auf.
  - **Umgesetzt:**
    - Konfigurierbare `MTLCompileOptions` (`mathMode`: `Relaxed` für Vertex/Mesh/MeshGS, `Fast` für Fragment/`PicaUberFS`, `MTLLanguageVersion3_2` unter `@available(macOS 15.0, *)`, `optimizationLevel`).
    - **Mixed-Precision FP16 (`half`)** in Fragment-/TEV-/Fog-Pfaden (`byteround_h`/`byteround3_h`, `uber_mix_fog`, `half4`/`half3` TEV-Loop; Position, Depth, Shadow, TexCoords, Lighting, Alpha-Test, Truncation, LogicOp und finales Output-Blending für exakte 0-LSB-Parität mit Metals Hardware-Blender bleiben `float`).
    - `[[function_constant(0)]]` (`fc_use_fp16`) via `MTLFunctionConstantValues` in `PicaUberFS` (eine Library für FP16 & FP32 ohne Inlining-Verlust) + `AZAHAR_METAL_DISABLE_FP16=1` / `PipelineCache::SetUseFP16Shaders(...)` A/B-Toggle + `.mtlc` `CACHE_VERSION = 10`.
  - **Betroffene Dateien:** `src/video_core/shader/generator/msl_fs_shader_gen.{h,cpp}`, `mtl_device.{h,mm}`, `mtl_pipeline_cache.{h,mm}`, `mtl_shader_disk_cache.cpp`.
  - **Hinweis:** Ein UI-/Per-Game-Toggle im SwiftUI-Frontend folgt bei Bedarf nach dem ersten Real-World-Test.

- [x] **Phase 4 — Metal 4 Fast-Path (`@available(macOS 26.0, *)`)** *(umgesetzt & beide Pfade — Metal 4 + Metal 3 Fallback — mit `MTL_DEBUG_LAYER=1` sowie im Real-World-Lauf auf Apple M6 verifiziert)*
  - **Ist-Zustand (vor Phase 4):** Metal 3 `id<MTLCommandBuffer>`, pro-Draw-Slot-Binding und sharded Runtime-`MTLBinaryArchive`.
  - **Umgesetzt:**
    - Runtime-/Availability-Trennung hinter `@available(macOS 26.0, *)` + `AZAHAR_METAL_DISABLE_MTL4=1`-Toggle (`Device::SupportsMetal4()`).
    - **`MTL4CommandQueue`** (mit `MTLResidencySet`), 4-Slot-**`MTL4CommandAllocator`**-Ring, 4 wiederverwendbare **`MTL4ArgumentTable`s** (`Vertex`, `Mesh`, `Object`, `Fragment`), `2 MiB`/Slot Inline-Uniform-Ring, `MTL4CommitFeedback`-Timing und GPU-seitige `MTLSharedEvent`-Sync für nahtlose Metal-3/Metal-4-Queue-Übergänge (alle PICA-Render-Passes + `SeedAttachmentFromResolvedMTL4` nativ auf Metal 4).
    - **`MTL4Compiler`** + **`MTL4PipelineDataSetSerializer`** (`CaptureBinaries`) + unveränderliche, atomar geschriebene **`.mtl4archive`**-Shards (inkl. Versiegelung nach `serializeAsArchiveAndFlushToURL:`, da dieser Call den Serializer leert) als Nachfolger des Runtime-`MTLBinaryArchive`.
  - **Betroffene Dateien:** `mtl_device.{h,mm}`, `mtl_scheduler.{h,mm}`, `mtl_pipeline_cache.mm`, `mtl_shader_disk_cache.{h,cpp}`, `mtl_rasterizer.mm`, `mtl_blit_helper.{h,mm}`, `mtl_texture_runtime.mm`, `mtl_present_window.mm`, `renderer_metal.mm`.
  - **Phase 4.5 (Unified Metal 4 Queue & Residency-Fixes):** Real-World-Log zeigte durch den Hybrid-Betrieb (`Render` auf Metal 4, `Blit`/`Compute`/`Present` auf Metal 3) `76.202` Queue-Handoffs und `13,7 s` `wait_stalls`. Jetzt laufen auch `BlitHelper` (Render-Blits/Clears/Resolves + Compute), `TextureRuntime`-Blits, `RendererMetal`-Blits/`MetalPresentScreens` und `PresentWindow`-Textures (`ResidencySet`) nativ auf `MTL4ComputeCommandEncoder` / `MTL4RenderCommandEncoder` derselben `MTL4CommandQueue` (`0` Handoffs im Standardpfad; nur das optionale `MetalFX`-Upscaling nutzt weiter Metal 3 `MTLFXSpatialScaler`). Zusätzlich behoben:
    - **`WriteMetal4InlineBytes` ([mtl_scheduler.mm](src/video_core/renderer_metal/mtl_scheduler.mm)):** Ringbuffer von `2 MiB` auf `4 MiB` erhöht, Alignment auf Apple Silicon von `256` auf `16` Bytes gesenkt, Overflow-Pfad mit laufendem Offset (`≥ 1 MiB`) gepackt (`overflows=0`).
    - **`AccelerateDisplay` ([mtl_rasterizer.mm](src/video_core/renderer_metal/mtl_rasterizer.mm)):** Entfernte das pro-Frame-Überschreiben von `screen_info.width/height` mit den `4×` skalierten Maßen (Pre-Existing-Bug analog zu `vk_rasterizer.cpp`), das ~19.700 unnötige `MetalScreenTexture`-Neuanlagen und `ResidencySet`-Commits verursacht hatte (`PrepareRenderTarget()` klemmt zudem `>= 1`, `ConfigureScreenTexture()` nutzt `retire_tick`).

### Verifikation & Real-World-Messwerte (`v0.3`, Apple M6 @ 4×)

| Metrik | Phase 1–2 (M3, FP32) | Phase 4 (Hybrid) | Phase 4.5 (vor Fixes) | Final `v0.3` |
|---|---:|---:|---:|---:|
| **`handoffs`** | — | `76.202` | `0` | **`0`** |
| **`cmdbufs`** | `6.743` | `159.502` | `6.678` | **`6.858`** (~1,00/Frame) |
| **`wait_stalls`** | `31` (`88,15 ms`) | `25.658` (`13.738,70 ms`) | `31` (`97,46 ms`) | **`32` (`103,41 ms`)** |
| **`mtl4.overflows`** | — | — | *(~4.812)* | **`0`** |
| **`ResidencySet` (adds/removes/commits)** | `77 / 60 / 37` | `30 / 25 / 17` | `24.629 / 24.607 / 6.619` | **`118 / 96 / 70`** |
| **`frame_spikes gt25ms`** | `56` | `178` | `66` | **`53`** (`max 78,84 ms`) |
| **`gpu_time` / Frame** | `7,26 ms` | `6,57 ms` | `6,75 ms` | **`6,71 ms`** *(−7,6 % vs. M3/FP32)* |
| **`uber_libs_ms` / `core_prewarm_ms`** | `783,86 / 875,45 ms` | `710,57 / 837,33 ms` | `766,70 / 869,06 ms` | **`696,38 / 843,67 ms`** *(−11,2 % / −3,6 %)* |
| **Stutter / CPU-Fallback** | `sync=0, cpu_fb=0` | `sync=0, cpu_fb=0` | `sync=0, cpu_fb=0` | **`sync_lib=0, sync_pso=0, uber_ondemand=0, gt100ms=0, cpu_fallbacks=0`** |

- **Beobachtung für später:** `Bridge avg_pso_ms = 110,35 ms` (Metal 3: `33,60 ms`). Im Code wird kein Lock um `newRenderPipelineStateWithDescriptor:` gehalten; die Zeit stammt aus `MTL4Compiler` + `CaptureBinaries` (bzw. formatunabhängigen Metal-4-PSOs) und ist wegen `sync_pso=0` im Gameplay unsichtbar. Bei Bedarf später `CaptureBinaries` vs. `CaptureDescriptors` gegenmessen.

### Exit-Kriterien für `v0.3`

- [x] `MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"` grün (Metal 4: **68/68**, `10.839` Assertions; Metal-3-Fallback: **67/67**, 1 skipped, `10.782` Assertions — jeweils `0` Validation-Fehler).
- [x] `ctest --test-dir build --output-on-failure -C Release` grün (**137/137 / 100 %**, 5 Audio/DSP-Tests regulär übersprungen).
- [x] Real-World-Lauf (Apple M6 @ 4×, `6.826` Frames, echter Zero-Cache-Cold-Start via `azahar-wipe-cache`): `sync_lib=0`, `sync_pso=0`, `uber_ondemand=0`, `gt100ms=0`, `handoffs=0`, `overflows=0`.
- [x] Messbare Verbesserungen dokumentiert (GPU-Framezeit `−7,6 %`, `uber_libs_ms −11,2 %`, `gpu_decode`: `782` Texturen ohne CPU-Fallback, `ResidencySet` `118/96/70`, `handoffs=0`).

---

## `v0.4` — Next-Gen Visuals & Native Apple I/O *(abgeschlossen)*

Ziel: SDL2/Cubeb durch erstklassige Apple-Frameworks ersetzen, CIA-Installation direkt im nativen UI anbieten und einen ersten **sehr experimentellen** MetalFX-Frame-Interpolation-Track ausrollen.

### Umgesetzte Tracks für `v0.4.0`

- [x] **Native `GameController.framework` + `CoreHaptics` (SDL2 ablösen)** *(umgesetzt, `GameController` + `Haptics` mit Xbox-Controller verifiziert)*
  - Native DualSense-, Xbox-, Switch-Pro- und Joy-Con-Erkennung ohne SDL2-Polling (`FujiGameController.{h,mm}`, `FujiBridge.mm`, SDL2 optional als Fallback).
  - DualSense-**Gyro → 3DS-Motion-Controls**, **Touchpad → Bottom-Screen-Touch/Stylus**, Batteriestatus, `CoreHaptics`-Feedback.
- [x] **Native Audio-Engine (`AudioToolbox` / `CoreAudio`) statt Cubeb** *(umgesetzt als nativer `CoreAudioSink` mit `AUHAL`/`DefaultOutput`, Live-Device-Switching & `coreaudio_sink_tests.cpp` verifiziert)*
  - Wait-free Ringbuffer, nahtlose Device-Switches (AirPods/Kopfhörer rein/raus), Cubeb als Fallback erhalten.
- [x] **Nativer CIA-Installer im SwiftUI-Frontend** *(Toolbar-Button `↓`, `Ablage → CIA installieren…` / `⌘⇧I`, `.cia`/`.bcia`/`.zcia`, Mehrfachauswahl, Fortschrittsbalken, automatischer Library-Refresh).*
- [x] **MetalFX Next-Gen: `MTL4FXFrameInterpolator` / `MTLFXFrameInterpolator` & `MTL4FXSpatialScaler` (`macOS 26+`) — *SEHR EXPERIMENTELL*** *(Default `OFF`, globaler + Per-Game-Toggle; 4-Stufen-RGB+Luma-GPU-Optical-Flow, 13-Tap-RGB-Matching, `3×3`-Vektor-Medianfilter, Szenenschnitt-/Duplikat-Schutz, Top-Screen-Fokus, dup-bereinigtes Echt-FPS-HUD `30 → 60 FPS`; Apple M6 @ 240 Hz: `metal4=true`, `handoffs=0`)*
  - **Bekannte Einschränkungen (`v0.4.0`):** In echten 30-FPS-Spielen (z. B. *Animal Crossing: New Leaf*) deutlich flüssigeres Gefühl, aber **sichtbare Interpolations-Artefakte** bei schnellem Laufen, Disocclusions hinter Figuren und dünnen/gestreiften Objekten (z. B. Bahnschranke). Der echte 3DS-Depth-Pfad (`Depth32Float`) ist wegen eines offenen Metal-4-GPU-Timeouts aktuell hinter `AZAHAR_METAL_FI_REAL_DEPTH=1` deaktiviert.
  - **Folgearbeit (`v0.5+`):** Real-Depth-Residency-Fix + direkte **Motion-Vector-Erzeugung** aus `PicaVS`/`MeshVS` (MVP-/Kamera-Reprojection + `Depth32Float`) statt reinem Optical Flow; `MetalFXNormalize`-Zwischenpass einsparen.

### Zurückgestellt / später

- [ ] **HDR / Extended Dynamic Range (EDR) & Display P3** *(zurückgestellt — optionales Auto-HDR + 10/16-Bit gegen Banding)*
  - `CAMetalLayer` (`mtl_present_window.mm`) von festem `MTLPixelFormatBGRA8Unorm` optional auf `RGBA16Float` / `BGR10A2Unorm` + `wantsExtendedDynamicRangeContent` + `CGColorSpace.displayP3` erweitern.
  - Lineare/Wide-Gamut-Ausgabe inkl. abgestimmter `3DS LCD Color`-Pipeline für XDR-Displays.
- [ ] **Hardware-Capture (`ScreenCaptureKit` + `VideoToolbox`)** *(später)*
  - Instant Replay („Letzte 30 Sekunden speichern“) & HEVC/ProRes-Clips direkt über die Apple Media Engine statt CPU-Screenshot-Readback (`screenshot_readback_buffer`).

---

## `v1.0` — Apple Ecosystem Flagship

Ziel: CPU-seitige Skalierung, Apple-Distribution ohne Reibung und echte Plattform-Alleinstellungsmerkmale.

- [ ] **Asynchrones PICA- / Metal-Command-Encoding**
  - Entkopplung von ARM11-Emulation (`emu_thread` in `FujiBridge.mm`) und Metal-Command-Encoding über einen Lock-Free Command Ring Buffer im Unified Memory → niedrigere Frame-Time-Spikes in CPU-limitierten Spielen.
- [ ] **Release-Build-Optimierung (ThinLTO + PGO + Pure Metal Bundle)**
  - `INTERPROCEDURAL_OPTIMIZATION` / ThinLTO für `citra_core`, Dynarmic und `video_core` aktivieren (aktuell in `src/azahar_fuji_mac/CMakeLists.txt` für die Native-App-Targets `OFF`).
  - **Profile-Guided Optimization (PGO)** über reproduzierbare Headless-/Real-World-Workloads.
  - Optional `libMoltenVK.dylib` im reinen Metal-Release aus `BundleNativeApp.cmake` entfernen.
- [ ] **Apple-Ecosystem-Plattformen**
  - **visionOS (Apple Vision Pro):** Echtes natives **Stereo-3D** über `CompositorServices` / `RealityKit` auf Basis des bestehenden `screen_id_l`/`screen_id_r`-Stereo-Pfads (`renderer_metal.mm`) — Top-Screen schwebend in 3D-Tiefe, Bottom-Screen als Touch-Panel davor.
  - **iPad-Companion-App:** Latenzarmes `Network.framework` + `VideoToolbox`-HEVC-Streaming des Bottom-Screens ans iPad inkl. Apple-Pencil-Stylus.
  - *(Perspektivisch)* Gemeinsamer SwiftUI-/Metal-Core für iOS/iPadOS-Standalone (mit sauberer Trennung zwischen JIT/Sideload und `fastinterp`).
- [ ] **First-Class macOS-Release & Cloud-Sync**
  - Developer-ID-Signing + **Notarization** + **Sparkle Auto-Updater** (`xattr -cr`-Workaround aus `README.md` eliminieren).
  - **iCloud Drive / CloudKit Sync** für Saves, Per-Game-Overrides und `.mtlc`-Shader-Listen (mit Konfliktauflösung).
  - **`CoreSpotlight` + `AppIntents`** (Spiele direkt über Spotlight starten / Kurzbefehle).

---

## Standard-Verifikation & Benchmarks

```bash
# Metal-Unit-Tests mit Validation Layer
MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"

# Gesamte Testsuite
ctest --test-dir build --output-on-failure -C Release

# Headless Metal Benchmark
# Target/Binary: src/tests/video_core/metal_headless_bench.mm
```

> **Tipp:** Vor jedem größeren `v0.3`-Schritt eine kurze Baseline-Messung festhalten (GPU-ms, CPU-Encoding-ms, Peak-VRAM, Cold-Compile-ms, `sync_lib`/`sync_pso`/`uber_ondemand`), damit wir den echten Delta-Gewinn pro Phase sauber nachweisen können.
