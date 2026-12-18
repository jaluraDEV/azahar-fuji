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
> - **Early Public Preview (`v0.2.1`):** Targets **Apple Silicon macOS (`arm64`)** only. Please report Azahar Fuji bugs in this repository's issue tracker rather than upstream Azahar channels.
> - **No Built-In Nintendo Keys:** `ENABLE_BUILTIN_KEYBLOB` is `OFF`. Decrypted titles work out of the box; titles requiring console keys use your own legally dumped `keys.txt` in `sysdata/`.
> - *Azahar Fuji is an independent open-source project and is not affiliated with Nintendo.*

---

## Why Azahar Fuji?

- **Built for Apple Silicon Metal:** Native Objective-C++ Metal renderer (no MoltenVK overhead), designed for smooth 60 FPS gameplay at up to 4× resolution with zero-stutter async shaders and MetalFX Spatial upscaling.
- **100% Native macOS App (No Qt):** Rewritten from scratch in SwiftUI & AppKit — instant launch, single-window gameplay, Liquid Glass HUD on macOS 26+ (material fallback on macOS 15), Retina/HiDPI & ProMotion 120Hz+ support.
- **Modern Library & Per-Game Control:** Cover Grid / List library, Game Inspector with quick Finder links (Saves, Mods, Custom Textures, Shader Cache), and 15 per-game overrides.
- **Complete 3DS Experience:** Interactive visual 3DS controller mapper (SDL2 gamepads + keyboard), native macOS sheets for Software Keyboard & Mii Selector, full 3DS system profile/clock settings, and instant English/German UI switching.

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
- **0-ms Zero-Stutter Cold Start (`PicaUberVS` + `PicaUberMeshVS` + Bridge):** Prewarmed GPU bytecode interpreters (`PicaUberVS` / `PicaUberMeshVS`) + `PicaUberFS` run smoothly from frame 1 — even with Disk Shader Cache disabled — while native `[[stage_in]]` / `MeshVS` / `MeshGS` pipelines compile on `QOS_CLASS_USER_INITIATED` workers and persist in immutable `.mtlc` v8 `MTLBinaryArchive` caches. Parallel 2-stage prewarm and strict Apple Silicon QoS separation (`QOS_CLASS_USER_INTERACTIVE` for EmuThread/PresentThread, `QOS_CLASS_USER_INITIATED` for P-core compile workers, plus throttled background prewarm) keep the emu thread responsive. Automatic JMPU bool-uniform specialization with a reachability/basic-block decompiler cuts vertex-shader code size by **−91%** (`HW-VS` PSO `1,396 ms → ~12 ms`), while the NoDiscard `PicaUberFS` fast path adds `Shadow2D` sampling, `active_tev_stages` early-exit, and generic Metal hardware blending in the `HW-VS` Bridge path (**95.8%** Fast-Uber coverage without `[[color(0)]]` framebuffer fetch, `0` `uber_ondemand` stalls).
- **Zero-Stall Uniform Fast Paths:** `MeshVS`/`MeshGS` `setMeshBytes:` fast paths + `UploadUniforms` early-out, aligned `fetch_mesh_attrib`, and enlarged ring buffers eliminate ring-buffer stalls across Apple Silicon M1–M6.
- **Zero-Stall GPU Reinterpretation & Compute Downscaling:** Translates Linear ↔ `8×8` Morton-Tiled, `RGBA8` ↔ `RGB8`, `self_overlap` updates, and `D24S8` → `RGBA8` VRAM reuse on GPU alongside `ColorToBuffer` compute downscaling.
- **Display & Image Quality:** Native `MetalFX.framework` Spatial upscaling, up to `16×` Anisotropic Filtering, built-in Metal presentation shaders (`3DS LCD Color`, `CAS Sharpening`, `CRT Scanlines`, `Bicubic`), and ProMotion 120Hz+ pacing.

#### Real-World Impact (4× Internal Resolution on Apple Silicon)

| Title | Sync Texture Downloads | Depth Readbacks | Wait Stalls |
| :--- | :--- | :--- | :--- |
| **Luigi's Mansion 2** | `20,056 → 31` (`−99.85%`) | — | `−90.6%` |
| **Kid Icarus: Uprising** | `68,877 → 1,823` (`−97.35%`) | `43,741 → 10` (`−99.98%`) | `−94.0%` (`0.15 ms/frame`) |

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
