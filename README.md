<p align="center">
  <img src="dist/azahar_fuji_logo.png" alt="Azahar Fuji" width="220">
</p>

<h1 align="center">Azahar Fuji</h1>

<p align="center">
  A native macOS-first Nintendo 3DS emulator for Apple Silicon — powered by the <strong>Azahar &amp; Citra</strong> core,<br>
  wrapped in a native <strong>SwiftUI</strong> app and a custom <strong>Metal</strong> renderer.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-arm64-000000?style=flat-square&logo=apple" alt="Apple Silicon arm64">
  <img src="https://img.shields.io/badge/macOS-15%2B-007AFF?style=flat-square" alt="macOS 15+">
  <img src="https://img.shields.io/badge/Renderer-Native_Metal-8E44AD?style=flat-square" alt="Native Metal">
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-GPLv3-green?style=flat-square" alt="License: GPLv3"></a>
</p>

> [!NOTE]
> - **Early Public Preview (`v0.4.6`):** Targets **Apple Silicon macOS (`arm64`)** only. Please report Azahar Fuji bugs in this repository's issue tracker rather than upstream Azahar channels.
> - **No Built-In Nintendo Keys:** `ENABLE_BUILTIN_KEYBLOB` is `OFF`. Decrypted titles work out of the box; titles requiring console keys use your own legally dumped `keys.txt` in `sysdata/`.
> - *Azahar Fuji is an independent open-source project and is not affiliated with Nintendo.*

> [!WARNING]
> **MetalFX Frame Interpolation is EXPERIMENTAL:** Disabled by default (`OFF`) and still under active development. In real 30-FPS titles (e.g. *Animal Crossing: New Leaf*, *Pokémon Alpha Sapphire*), `v0.4.6` keeps real 3DS depth passthrough (Metal 3 `MTLFXFrameInterpolator` by default), aligns `Geo-MV` textures to each displayed framebuffer via a `mv_frame_id` ring buffer (including rotating depth textures), skips stale/wrapping uniform registers across multi-pass draws, avoids duplicate right-eye replays, protects stationary 2D dialog/UI overlays over moving 3D scenes via neighbor-gated zero-motion checks, filters false pop-in optical-flow matches on typewriter dialogue text, and cleanly bypasses interpolation during black iris wipes, full-screen fades, and loading icons without resetting history. Use it as an experimental preview feature.

---

## Why Azahar Fuji?

- **Built for Apple Silicon Metal:** Native Objective-C++ Metal renderer (no MoltenVK overhead), designed for smooth 60 FPS gameplay at up to 4× resolution with zero-stutter async shaders and MetalFX Spatial upscaling.
- **100% Native macOS App (No Qt):** Rewritten from scratch in SwiftUI & AppKit — instant launch, single-window gameplay, Liquid Glass HUD on macOS 26+ (material fallback on macOS 15), Retina/HiDPI & ProMotion 120Hz+ support, plus a built-in **CIA Installer** (`.cia`, `.bcia`, `.zcia` via toolbar or `⌘⇧I`).
- **Native Apple I/O:** Uses **`GameController.framework` + `CoreHaptics`** (gyro motion, DualSense/DS4 touchpad, battery badge, haptics test, SDL2 fallback) and a native **`CoreAudio` / `AudioToolbox` sink** with wait-free rendering and live output-device switching (AirPods/headphones/speakers, Cubeb fallback).
- **Modern Library & Per-Game Control:** Cover Grid / List library, Game Inspector with quick Finder links (Saves, Mods, Custom Textures, Shader Cache), and 16 per-game overrides (including opt-in **very experimental** MetalFX Frame Interpolation).
- **Complete 3DS Experience:** Interactive visual 3DS controller mapper (native `GameController` + SDL2 fallback + keyboard), native macOS sheets for Software Keyboard & Mii Selector, full 3DS system profile/clock settings, and instant English/German UI switching.

---

## Quick Start

1. Download the latest `Azahar Fuji.app` from [**GitHub Releases**](https://github.com/jaluraDEV/azahar-fuji/releases) and drag it into `/Applications`.
2. Since preview builds are ad-hoc signed, clear macOS Gatekeeper quarantine once before first launch:

```bash
xattr -cr "/Applications/Azahar Fuji.app"
```

### System Requirements

| Requirement | Specification |
| :--- | :--- |
| **Architecture** | Apple Silicon Mac (M-series, `arm64`) |
| **macOS** | macOS 15.0 (Sequoia) or newer *(Liquid Glass HUD on macOS 26+)* |
| **GPU** | Apple Silicon GPU with Metal support |
| **Memory** | 4 GB RAM or more recommended |

### User Data

Saves, NAND/SDMC titles, configs, and shader caches live at `~/Library/Application Support/Azahar/`. Existing Azahar savegames, NAND/SDMC data, and `qt-config.ini` ROM directories work seamlessly without migration.

---

<details>
<summary><strong>Under the Hood: Native Metal Engine &amp; Benchmarks</strong></summary>

- **Apple7+ Hardware Geometry (`MeshGS`):** Translates PICA geometry shaders to Metal `[[mesh]]` and two-stage `[[object]]` → `[[mesh]]` pipelines (`FixedPrimitive`, `Point`, `VariablePrimitive`), backed by a hardened PICA bytecode reachability/subroutine decompiler and non-blocking CPU fallback. Shared MSL template deduplication plus automatic GS bool-uniform specialization cut emitted MSL by **−76%** and cold compile time by **3.5×** (`1,108 ms → ~314 ms`).
- **Hardware Early-Z & Apple Silicon HSR:** Direct `MTLViewport` depth-range mapping eliminates `[[depth(any)]]` across 100% of Z-buffer draws in both specialized fragment shaders and `PicaUberFS`; native Metal `setScissorRect:` for `Scissor::Include` and `write_mask=0x7` no-op blend opaque detection restore Apple Silicon Early-Z / Hidden Surface Removal.
- **Tile-Memory Framebuffer Fetch & ROG:** Tile-memory `[[color(0)]]` blending/LogicOp emulation and Raster Order Groups (`[[raster_order_group(0)]]`) for shadow rendering, plus dynamic fragment uniforms (`MetalFSDynamicUniforms`) collapsing shader permutations.
- **0-ms Zero-Stutter Cold Start (`PicaUberVS` + `PicaUberMeshVS` + Bridge):** Prewarmed GPU bytecode interpreters (`PicaUberVS` / `PicaUberMeshVS`) + `PicaUberFS` run smoothly from frame 1 — even with Disk Shader Cache disabled — while native `[[stage_in]]` / `MeshVS` / `MeshGS` pipelines compile on `QOS_CLASS_USER_INITIATED` workers and persist in immutable `.mtlc` v10 caches (`MTL4Archive` `.mtl4archive` shards on macOS 26+, `MTLBinaryArchive` on macOS 15). Parallel 2-stage prewarm and strict Apple Silicon QoS separation (`QOS_CLASS_USER_INTERACTIVE` for EmuThread/PresentThread, `QOS_CLASS_USER_INITIATED` for P-core compile workers, plus throttled background prewarm) keep the emu thread responsive. Automatic JMPU bool-uniform specialization with a reachability/basic-block decompiler cuts vertex-shader code size by **−91%** (`HW-VS` PSO `1,396 ms → ~12 ms`), while the NoDiscard `PicaUberFS` fast path adds `Shadow2D` sampling, `active_tev_stages` early-exit, and generic Metal hardware blending in the `HW-VS` Bridge path (**95.8%** Fast-Uber coverage without `[[color(0)]]` framebuffer fetch, `0` `uber_ondemand` stalls).
- **Unified Metal 4 Fast-Path (`macOS 26+`) & Explicit Residency:** Runs render, blit, compute, and screen presentation on a single `MTL4CommandQueue` (`0` queue handoffs, `~1` command buffer/frame, 4-slot `MTL4CommandAllocator` ring, reusable `MTL4ArgumentTable`s, `4 MiB`/slot 16-byte-aligned inline uniform ring, `MTL4Compiler` + `.mtl4archive` shards) with automatic Metal 3 fallback (`AZAHAR_METAL_DISABLE_MTL4=1`). Paired with `MTLResidencySet`, `MTLHeap` texture pools, and `MTLStorageModeMemoryless` MSAA with inline resolves.
- **GPU-Compute Texture Pipeline & Native `ETC2`:** Six Metal compute kernels handle `ETC1`/`ETC1A4` decoding, `RGB565`/`RGB5A1`/`RGBA4`/`D16` unswizzling, and `D24`/`D24S8` unpacking directly on GPU (`0` CPU fallbacks in gameplay), alongside native hardware `MTLPixelFormatETC2_RGB8`.
- **Mixed-Precision FP16 (`half`) Fragment Codegen:** `PicaUberFS` and specialized fragment shaders run TEV stages and fog in native `half` precision via `[[function_constant(0)]]` (`fc_use_fp16`) while keeping position, depth, shadow, lighting, alpha-test, LogicOp, and final framebuffer-fetch blending in FP32 for exact `0`-LSB parity (`AZAHAR_METAL_DISABLE_FP16=1` toggle).
- **Zero-Stall Uniform Fast Paths:** `MeshVS`/`MeshGS` `setMeshBytes:` fast paths + `UploadUniforms` early-out, aligned `fetch_mesh_attrib`, and enlarged ring buffers eliminate ring-buffer stalls across Apple Silicon M1–M6.
- **Zero-Stall GPU Reinterpretation & Compute Downscaling:** Translates Linear ↔ `8×8` Morton-Tiled, `RGBA8` ↔ `RGB8`, `self_overlap` updates, and `D24S8` → `RGBA8` VRAM reuse on GPU alongside `ColorToBuffer` compute downscaling.
- **Display & Image Quality:** Native `MetalFX.framework` Spatial upscaling (`MTL4FXSpatialScaler` on macOS 26+ with Metal 3 fallback), up to `16×` Anisotropic Filtering, built-in Metal presentation shaders (`3DS LCD Color`, `CAS Sharpening`, `CRT Scanlines`, `Bicubic`), ProMotion 120Hz+ pacing, an opt-in **Enhanced Mode (Beta)** (`DepthEnhancer` compute pipeline with bilateral normal smoothing, half-res GTAO, rim light, depth fog, foreground outlines, soft bloom, tilt-shift/DoF, optional Kuwahara filter, vibrance/contrast grading, live A/B split, 4 presets, alpha-tested **3D Directional Shadow Map (Beta)** with zero-stall per-game projection auto-detection, canonical `k_ref=100` preset depth curves, and stale-depth 2D overlay suppression, plus opt-in **GPU Mesh-Shader Phong Subdivision (Beta)** at `2×2`/`3×3`/`4×4` with symmetry, crease, and wide-plank guards), and an opt-in **experimental** `MTLFXFrameInterpolator` mode (default Metal 3 with opt-in `MTL4FXFrameInterpolator`, real `Depth32Float` passthrough, 3D geometry motion vectors with rotating-depth replay matching and photometric consistency gating over a 4-level RGB+Luma optical-flow pyramid, neighbor-gated static UI/textbox protection, pop-in/UI static-source & coherence filtering, black-wipe/full-screen-fade/loading-icon bypass without history reset, scene-cut/duplicate detection, display-refresh-snapped pacing, and duplicate-adjusted real FPS HUD).
- **Native Apple I/O (`v0.4.0`–`v0.4.6`):** `FujiGameController` (`GameController.framework` + `CoreHaptics`, radial deadzone, SO(3) gyro mapping, DualSense/DS4 touchpad, battery polling, SDL2 fallback), `CoreAudioSink` (`kAudioUnitSubType_DefaultOutput` for automatic switching + `kAudioUnitSubType_HALOutput` for pinned devices, live CoreAudio property listeners, wait-free S16LE→AUConverter render callback, Cubeb fallback), and native **Savestate slots 1–5** (`Emulation` menu with `⌘S`/`⌘L` for slot 1 + toolbar quick-menu, plus `build_version` header compatibility and non-fatal `BuildMismatch` warnings).

#### Real-World Impact (4× Internal Resolution on Apple Silicon)

| Title | Sync Texture Downloads | Depth Readbacks | Wait Stalls |
| :--- | :--- | :--- | :--- |
| **Luigi's Mansion 2** | `20,056 → 31` (`−99.85%`) | — | `−90.6%` |
| **Kid Icarus: Uprising** | `68,877 → 1,823` (`−97.35%`) | `43,741 → 10` (`−99.98%`) | `−94.0%` (`0.15 ms/frame`) |

#### Apple Silicon Engine Peak (`v0.3.0`)

Apple M6 @ 4× (`6,826` frames, `5.93M` draws, `Metal4=true`, `fp16_shaders=1`, `MTL4Compiler`):

| Metric | Result |
| :--- | :--- |
| Queue handoffs / command buffers | `0` handoffs, `6,858` cmdbufs (`~1.00/frame`, vs. `159,502` hybrid) |
| Inline uniform overflows / `wait_stalls` | `0` overflows, `32` stalls (`103.41 ms`, vs. `13,738.70 ms` hybrid) |
| `ResidencySet` churn (adds / removes / commits) | `118 / 96 / 70` (down from `24,629 / 24,607 / 6,619`) |
| GPU time / frame | `6.71 ms` (`−7.6%` vs. `7.26 ms` Metal 3 / FP32) |
| `uber_libs_ms` / `core_prewarm_ms` | `696.38 ms` (`−11.2%`) / `843.67 ms` (`−3.6%`) |
| Stalls & validation | `sync_lib=0`, `sync_pso=0`, `uber_ondemand=0`, `gt100ms=0`, `68/68` Metal 4 tests, `137/137` `ctest` |

#### True 0-OS-Cache Cold Start (v0.2.1)

*Luigi's Mansion 2* @ 4×, 5-min cold run (`17,459` frames) with the Apple OS Metal cache (`com.apple.metal`) completely wiped:

| Metric | Result |
| :--- | :--- |
| HW-VS PSO compile | `1,396 ms → ~12 ms` |
| MeshGS compile | `1,108 ms → ~314 ms` |
| Sync / on-demand stalls | `0` (`sync_lib=0`, `sync_pso=0`, `uber_ondemand=0`) |
| Frame spikes `> 100 ms` | `0` |
| Frames `< 25 ms` | `99.59%` |

</details>

<details>
<summary><strong>Building from Source &amp; Running Tests</strong></summary>

No `Xcode.app` or Qt installation is required for standard builds.

#### Prerequisites

```bash
xcode-select --install
brew install cmake ninja openssl@3
```

#### Configure & Build (`Azahar Fuji.app`)

```bash
git clone --recursive https://github.com/jaluraDEV/azahar-fuji.git
cd azahar-fuji

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_OPENSSL=ON
cmake --build build --target bundle tests
open "./build/bundle/Azahar Fuji.app"
```

*(Optional: pass `-DENABLE_QT=ON` during configure to also build `build/bundle/Azahar Fuji Legacy.app`.)*

#### Verification & Tests

```bash
MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"
ctest --test-dir build --output-on-failure -C Release
```

</details>

---

## Credits & License

Azahar Fuji is built on the emulation core and foundational architecture created by the [**Azahar**](https://github.com/azahar-emu/azahar) and **Citra** teams and contributors — deep thanks to everyone whose work made 3DS emulation on macOS possible.

Licensed under the **GNU General Public License v3.0** (GPLv3 or later; see [LICENSE.txt](LICENSE.txt)).
