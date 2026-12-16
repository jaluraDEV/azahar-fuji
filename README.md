<p align="center">
  <img src="dist/azahar_fuji_logo.png" alt="Azahar Fuji" width="285">
</p>

<h1 align="center">Azahar Fuji</h1>

<p align="center">
  <strong>A native macOS-first Nintendo 3DS emulator for Apple Silicon.</strong><br>
  Built on the emulation core of <strong>Azahar &amp; Citra</strong>, paired with an original <strong>SwiftUI &amp; AppKit frontend</strong> and a dedicated <strong>Objective-C++ Metal rendering backend</strong>.
</p>

---

**Azahar Fuji** builds on the outstanding HLE, ARM11, audio, and PICA200 emulation core created by the **Azahar** and **Citra** teams. Rather than treating macOS as a secondary cross-platform port, our work focuses on what wraps and presents that proven core on Apple Silicon (`arm64`): a **native macOS application (`Azahar Fuji.app`) written from the ground up in Swift, SwiftUI, AppKit, and Objective-C++**, paired with a **native Objective-C++ Metal rendering backend** engineered specifically for Apple Silicon GPUs, tile memory, MetalFX, and ProMotion displays.

> [!NOTE]
> **Project Scope & Important Notices**
> - **Apple Silicon macOS Focus:** Azahar Fuji targets **macOS on Apple Silicon (`arm64`)** with **`Azahar Fuji.app`** as the standard Qt-free macOS bundle. Upstream's classic Qt frontend remains optionally buildable as a legacy/developer fallback (`-DENABLE_QT=ON` → `Azahar Fuji Legacy.app`) for side-by-side comparisons. Android and iOS are neither built nor maintained here.
> - **Independent Issue Tracker:** Please report Azahar Fuji issues directly to this project rather than upstream Azahar channels.
> - **No Built-In Nintendo Keys:** Upstream's built-in crypto keyblob (`default_keys.h`) has been removed (`ENABLE_BUILTIN_KEYBLOB` defaults to `OFF` and cannot be enabled). Decrypted titles work out of the box; titles or system features requiring console/system keys use your own legally dumped `keys.txt` in `sysdata/`.
> - *Azahar Fuji is an independent open-source project and is not affiliated with or endorsed by Nintendo.*

---

## What Makes Azahar Fuji Different

### Native SwiftUI & AppKit macOS Frontend (`Azahar Fuji.app`)

A completely rewritten, Qt-free native macOS app driven by a lightweight Objective-C++ bridge (`FujiBridge`) directly attached to `Core::System` and `CAMetalLayer`:

- **Single-Window Native Gameplay & Liquid Glass HUD:**
  - Launches games directly inside the main window on a dedicated emulation thread with physical-pixel retina/HiDPI Metal presentation and clean synchronous teardown.
  - Features an auto-hiding floating **Liquid Glass** HUD (`.glassEffect` on macOS 26+ with `.ultraThinMaterial` fallback on macOS 14–15) displaying live FPS, emulation speed, active renderer pills, Pause/Resume (`⌘P`), Screen Layout switching, PNG Screenshot capture (`~/Pictures/Azahar Fuji/`), and Stop (`⌘.`).
- **Modern Game Library:**
  - Toggle between **List** and **Cover Grid** views with live filtering across titles, publishers, and Title IDs.
  - Extracts native SMDH icons and metadata directly without Qt dependencies, discovers installed SDMC applications (`00040000` / `00040002`), manages ROM folders cleanly, and automatically imports existing folder lists from `qt-config.ini` on first launch.
- **Game Details Inspector & Per-Game Settings:**
  - Dedicated Inspector sheet providing one-click Finder access (and on-demand directory creation) for **Save Data**, **ExtData**, **Mods**, and **Custom Textures**, plus per-title **Metal Disk Shader Cache** size inspection and cleanup.
  - Supports **15 granular per-Title-ID overrides** (Graphics API, Resolution Scale, MetalFX Upscaling, Anisotropic Filtering, Metal/Vulkan Async Shaders, Disk Shader Cache, VSync, Screen Layout, Swap Screens, New 3DS Mode, Emulated Region, Frame Limit enable & percentage, and Custom Textures).
- **Interactive 3DS Controller Configurator:**
  - Features a custom interactive **3DS console diagram** with hover highlights and click-to-rebind support for all face buttons, D-Pad, Circle Pad, shoulder triggers, and `Start`/`Select`/`Home`.
  - Supports **SDL2 GameController** plug-and-play alongside macOS keyboard bindings (`Prefer SDL2 Gamepad` switchable from Settings or the `Emulation` menu).
- **Native macOS Applet Sheets:**
  - Implements **SoftwareKeyboard** (with live input/filter validation and structured error prompts) and **MiiSelector** using native SwiftUI modal sheets rather than legacy Qt dialogs.
- **Complete 3DS System & Clock Configuration:**
  - Reads and writes persistent **3DS NAND/PTM profile data** directly via `Service::CFG` and `Service::PTM`: console nickname (UTF-16, 10 code units), birthday, **3DS System / Game Language** (all 12 3DS languages, with automatic region-override notice when `Auto` region is active), valid 187-slot **Country** picker (with region-compatibility validation), **3DS Sound Output Mode** (`Mono`, `Stereo`, `Surround` in Audio Settings), and **Play Coins** (`0–300`).
  - Configures boot-time **System Clock** (`System Clock` with signed day/hour/minute offset and live resulting 3DS clock preview, or `Fixed Time` local DatePicker from `2000-01-01` onward) safely locked during active gameplay.
- **Live UI Localization:**
  - Switch instantaneously between **System**, **English**, and **German** without restarting the app or interrupting an active session.

---

### Native Apple Silicon Metal Engine

Built directly in Objective-C++ on Apple's Metal framework — active by default on macOS, while **Vulkan (MoltenVK)** and **Software** renderers remain selectable side-by-side for testing:

- **Hardware PICA200 Geometry & Mesh Shaders (`MeshGS`):**
  - Translates programmable PICA geometry shaders into Apple7+ **`[[mesh]]`** and two-stage **`[[object]]` → `[[mesh]]`** pipelines across `FixedPrimitive`, `Point`, and `VariablePrimitive` modes (including `>32` emitted primitives per invocation and `b[15]` tracking), backed by a static PICA bytecode purity/bounds analyzer and a seamless non-blocking CPU `LoadVertices()` fallback while pipelines compile.
- **Hardware Early-Z & Apple Silicon HSR:**
  - Maps PICA depth ranges directly onto `MTLViewport` (`znear = depth_offset`, `zfar = depth_offset - depth_scale`, including Reverse-Z), eliminating `[[depth(any)]]` across 100% of Z-buffer draws in both specialized fragment shaders and `PicaUberFS` so Apple Silicon's Hidden Surface Removal (HSR) and Early-Z remain fully active.
- **Apple Silicon Tile Memory & Dynamic Fragment Uniformization:**
  - Exploits tile-memory **Framebuffer Fetch** (`[[color(0)]]`) for exact PICA blending/LogicOp emulation and **Raster Order Groups** (`[[raster_order_group(0)]]`) for shadow rendering and fragment ordering, while keeping Early-Z and zero FB-fetch overhead on standard opaque `LogicOp::Copy` draws.
  - Moves high-frequency fragment state into a 96-byte `MetalFSDynamicUniforms` buffer (`[[buffer(4)]]`), dramatically collapsing redundant shader permutations.
- **Hardware-VS / `MeshGS` → `PicaUberFS` Bridge Pipelines:**
  - Combines native GPU vertex, mesh, and `MeshGS` shaders directly with the prewarmed `PicaUberFS` while specialized fragment pipelines compile asynchronously — eliminating almost all CPU vertex fallbacks (~97–99%) during cold starts and scene transitions.
  - Paired with a hardened PICA bytecode reachability and subroutine decompiler handling backward jumps, external `CALL`/`END` targets, and decoupled GPU `b[15]` state.
- **Zero-Stall 0-ms Ubershader (`PicaUberFS`) & Pipeline Caching:**
  - Prewarms **`PicaUberFS`** ubershaders (covering all 6 TEV stages, lighting LUTs, ProcTex, **`FogMode::Gas`**, **ROG `shadow_rendering`**, and **MSAA** sample counts) alongside **`BlitHelper`** compute/render PSOs so unseen pipelines bridge in **0 ms** with zero dropped draws and zero compile stutters while specialized pipelines compile asynchronously.
  - Runs background shader/pipeline compiles on P-core **`QOS_CLASS_USER_INITIATED`** workers (dynamic concurrency `clamp(hw_cores / 2, 4, 6)`) with a negative cache against repeated failed compiles, and persists compiled pipelines in immutable, sharded **`MTLBinaryArchive`** `.mtlc` v7 archives queried with `MTLPipelineOptionFailOnBinaryArchiveMiss`.
- **Zero-Stall GPU Raw-Byte Reinterpretation & Compute Downscaling:**
  - Eliminates synchronous `Surface::Download` + `Finish()` CPU-GPU pipeline stalls in `ValidateSurface` by translating 3DS memory layouts (Linear ↔ `8×8` Morton-Tiled, `RGBA8` ↔ `RGB8`, `self_overlap` partial updates, and `D24S8` `DepthStencil` → `RGBA8` VRAM reuse) bit-identically on the GPU through prewarmed Metal compute kernels and a private scratch buffer, alongside direct GPU compute downscaling (`ColorToBuffer`) and GPU-side format reinterpretation (`Reinterpret`).
  - **Measured impact on Apple Silicon at 4× internal resolution:** reduces synchronous readbacks and wait stalls by **>99.8%** in *Luigi's Mansion 2* (`surface_downloads` `20,056 → 31`, wait stalls `−90.6%`) and by **>97%** in *Kid Icarus: Uprising* (`surface_downloads` `68,877 → 1,823`, depth readbacks `43,741 → 10` / `−99.98%`, wait stalls `−94.0%` down to `0.15 ms/frame`).
- **Low-Overhead Command Encoding:**
  - Uses lazy `MTLRenderPassDescriptor` reuse across rasterization and `BlitHelper`, **`RenderEncoderStateCache`** redundant-binding filtering, and strict `@autoreleasepool` isolation across the emulation loop.
- **Apple Silicon Display & Graphics Enhancements:**
  - **MetalFX Spatial Upscaling (`MetalFX.framework`):** Optional native Spatial upscaling whenever the display viewport exceeds internal rendering resolution (including per-game toggle).
  - **16x Anisotropic Filtering & Built-In Metal Post-Processing:** Live hardware AF (`1x`–`16x`, default `16x`) and built-in Metal presentation shaders (`3DS LCD Color`, `3DS LCD Color + CAS`, `CAS Sharpening`, `3DS LCD Grid`, `CRT Scanlines`, `Bicubic`).
  - **ProMotion 120Hz+ & Drawable Pacing:** `[cmdbuf presentDrawable:afterMinimumDuration:]` pacing on 100Hz+ ProMotion displays, 3-drawable `CAMetalLayer` headroom under VSync / async presentation, and optimized `LoadFBToScreenInfo` readback.

---

## System Requirements

```text
Architecture:        Apple Silicon Mac (M-series, arm64)
Standard App:        macOS 14.0 (Sonoma) or newer (Liquid Glass HUD enhanced on macOS 26+)
Legacy Qt Fallback:  macOS 13.4 (Ventura) or newer (optional, requires -DENABLE_QT=ON)
Graphics:            Apple Silicon GPU with Metal support
Memory:              4 GB RAM or more recommended
```

---

## Building on macOS (Apple Silicon)

Azahar Fuji builds cleanly with **Apple Command Line Tools** alone — **Xcode.app and Qt are not required** for standard builds.

### Prerequisites

- **Apple Command Line Tools** (`xcode-select --install`, AppleClang + Swift 6 `swiftc`)
- **CMake** (3.25+), **Ninja**, and **OpenSSL 3.x**:

```bash
brew install cmake ninja openssl@3
```

### Configure & Build `Azahar Fuji.app`

On macOS (`APPLE AND NOT IOS`), `ENABLE_QT=OFF`, `ENABLE_METAL=ON`, `ENABLE_MACOS_NATIVE_UI=ON`, and `ENABLE_BUILTIN_KEYBLOB=OFF` are set automatically by default. A standard build produces `build/bundle/Azahar Fuji.app` out of the box without downloading or building Qt:

```bash
git clone --recursive https://github.com/jaluraDEV/azahar-fuji.git
cd azahar-fuji

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SYSTEM_OPENSSL=ON

# Build and sign the standard native bundle (build/bundle/Azahar Fuji.app) and test suite:
cmake --build build --target bundle tests
```

Launch **Azahar Fuji**:

```bash
open "./build/bundle/Azahar Fuji.app"
```

### Optional Legacy Qt Frontend (`Azahar Fuji Legacy.app`)

For side-by-side comparisons or debugging against the classic Qt frontend, enable `-DENABLE_QT=ON` (automatically downloads Qt 6.10.3 unless `-DUSE_SYSTEM_QT=ON` is set) and build `bundle`:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SYSTEM_OPENSSL=ON \
  -DENABLE_QT=ON

cmake --build build --target bundle tests
open "./build/bundle/Azahar Fuji Legacy.app"
```

### Gatekeeper Notice for Prebuilt / Downloaded App Bundles

Downloaded releases are ad-hoc signed rather than notarized with an Apple Developer ID certificate. If macOS Quarantine flags a downloaded bundle as *"damaged and can't be opened"*, clear the quarantine extended attribute before launching:

```bash
xattr -cr "Azahar Fuji.app"
```

*(Adjust the path if moved into `/Applications` or if using `Azahar Fuji Legacy.app`.)*

---

## Verification & Tests

Run the Metal GPU & shader validation suite with Metal API Validation enabled, followed by the full CTest suite:

```bash
MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"
ctest --test-dir build --output-on-failure -C Release
```

*(Audio LLE/biquad tests that require dumped DSP firmware `dspaudio.cdc` / `dspfirm` are automatically skipped if not present.)*

---

## User Data & Compatibility

Azahar Fuji stores saves, NAND/SDMC data, configurations, and shader caches in the standard macOS location:

```text
~/Library/Application Support/Azahar/
```

Existing Azahar savegames, NAND/SDMC titles, and `qt-config.ini` ROM directories work seamlessly between builds. Native app UI preferences and per-game overrides are stored cleanly via `NSUserDefaults`, separated from `Service::CFG` NAND files.

---

## Credits & License

Azahar Fuji builds on the emulation core and foundational work of [**Azahar**](https://github.com/azahar-emu/azahar) and the **Citra Emulator Project**. Full credit for the core 3DS emulation architecture and upstream contributions belongs to the Azahar and Citra teams and contributors.

Licensed under the **GNU General Public License** (GPLv2 or any later version; see [LICENSE.txt](LICENSE.txt) and [misc/licenses/gplv2.txt](misc/licenses/gplv2.txt)).
