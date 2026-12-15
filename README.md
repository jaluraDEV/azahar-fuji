<p align="center">
  <img src="dist/azahar_fuji_logo.png" alt="Azahar Fuji" width="285">
</p>

<h1 align="center">Azahar Fuji</h1>

<p align="center">
  <strong>A native macOS-first Nintendo 3DS emulator for Apple Silicon.</strong><br>
  Built on the outstanding emulation core of <strong>Azahar &amp; Citra</strong>, paired with an original <strong>SwiftUI &amp; AppKit frontend</strong> and a dedicated <strong>Objective-C++ Metal engine</strong>.
</p>

---

**Azahar Fuji** stands on the outstanding HLE, ARM11, and PICA200 emulation foundation created by the **Azahar** and **Citra** teams — and puts extensive original engineering into transforming it into a genuinely native experience for Apple Silicon Macs (`arm64`).

Rather than shipping a thin fork or a cross-platform compromise, Azahar Fuji pairs that proven core with a **brand-new native macOS application (`Azahar Fuji Native.app`)** written from scratch in Swift, SwiftUI, AppKit, and Objective-C++, alongside a **custom Metal rendering architecture** engineered specifically for Apple Silicon GPUs, tile memory, MetalFX, and ProMotion displays — eliminating Vulkan translation overhead as the default path and multi-second shader compile stalls during gameplay.

> [!NOTE]
> **Project Scope & Important Notices**
> - **Apple Silicon macOS Focus:** Azahar Fuji targets **macOS on Apple Silicon (`arm64`)**. While Azahar's classic Qt frontend (`Azahar Fuji.app`) remains optionally buildable for side-by-side comparisons, **`Azahar Fuji Native.app`** is the primary frontend. Android and iOS are neither built nor maintained here.
> - **Independent Issue Tracker:** Please report Azahar Fuji issues directly to this project rather than upstream Azahar channels.
> - **No Built-In Nintendo Keys:** Upstream's built-in crypto keyblob (`default_keys.h`) has been removed (`ENABLE_BUILTIN_KEYBLOB` defaults to `OFF` and cannot be enabled). Decrypted titles work out of the box; titles or system features requiring console/system keys use your own legally dumped `keys.txt` in `sysdata/`.
> - *Azahar Fuji is an independent open-source project and is not affiliated with or endorsed by Nintendo.*

---

## What Makes Azahar Fuji Different

### Native SwiftUI & AppKit macOS Frontend (`Azahar Fuji Native.app`)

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
- **Apple Silicon Tile Memory & Dynamic Fragment Uniformization:**
  - Exploits tile-memory **Framebuffer Fetch** (`[[color(0)]]`) for exact PICA blending/LogicOp emulation and **Raster Order Groups** (`[[raster_order_group(0)]]`) for shadow rendering and fragment ordering, while keeping Early-Z and zero FB-fetch overhead on standard opaque `LogicOp::Copy` draws.
  - Moves high-frequency fragment state into a 96-byte `MetalFSDynamicUniforms` buffer (`[[buffer(4)]]`), dramatically collapsing redundant shader permutations.
- **Zero-Stall 0-ms Ubershader (`PicaUberFS`) & Pipeline Caching:**
  - Prewarms **`PicaUberFS`** ubershaders (covering all 6 TEV stages, lighting LUTs, ProcTex, **`FogMode::Gas`**, **ROG `shadow_rendering`**, and **MSAA** sample counts) alongside **`BlitHelper`** compute/render PSOs so unseen pipelines bridge in **0 ms** with zero dropped draws and zero compile stutters while specialized pipelines compile asynchronously.
  - Isolates background compiles on `QOS_CLASS_UTILITY` (capped at concurrency 2 to protect ARM11 P-cores) and persists compiled pipelines in immutable, sharded **`MTLBinaryArchive`** `.mtlc` v5 archives queried with `MTLPipelineOptionFailOnBinaryArchiveMiss`.
- **Apple Silicon Display & Graphics Enhancements:**
  - **MetalFX Spatial Upscaling (`MetalFX.framework`):** Optional native Spatial upscaling whenever the display viewport exceeds internal rendering resolution (including per-game toggle).
  - **16x Anisotropic Filtering & Built-In Metal Post-Processing:** Live hardware AF (`1x`–`16x`, default `16x`) and built-in Metal presentation shaders (`3DS LCD Color`, `3DS LCD Color + CAS`, `CAS Sharpening`, `3DS LCD Grid`, `CRT Scanlines`, `Bicubic`).
  - **ProMotion 120Hz+ & Drawable Pacing:** `[cmdbuf presentDrawable:afterMinimumDuration:]` pacing on 100Hz+ ProMotion displays, 3-drawable `CAMetalLayer` headroom under VSync / async presentation, and optimized `LoadFBToScreenInfo` readback.

---

## System Requirements

```text
Architecture:     Apple Silicon Mac (M-series, arm64)
Native Frontend:  macOS 14.0 (Sonoma) or newer (Liquid Glass HUD enhanced on macOS 26+)
Optional Qt App:  macOS 13.4 (Ventura) or newer
Graphics:         Apple Silicon GPU with Metal support
Memory:           4 GB RAM or more recommended
```

---

## Building on macOS (Apple Silicon)

Azahar Fuji builds cleanly with **Apple Command Line Tools** alone — **Xcode.app is not required**.

### Prerequisites

- **Apple Command Line Tools** (`xcode-select --install`, AppleClang + Swift 6 `swiftc`)
- **CMake** (3.25+), **Ninja**, and **OpenSSL 3.x**:

```bash
brew install cmake ninja openssl@3
```

### Configure & Build Native + Optional Qt Bundles

`ENABLE_METAL=ON`, `ENABLE_MACOS_NATIVE_UI=ON`, and `ENABLE_BUILTIN_KEYBLOB=OFF` are set automatically by default on macOS.

```bash
git clone --recursive https://github.com/jaluraDEV/azahar-fuji.git
cd azahar-fuji

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_METAL=ON \
  -DENABLE_MACOS_NATIVE_UI=ON \
  -DENABLE_BUILTIN_KEYBLOB=OFF \
  -DUSE_SYSTEM_OPENSSL=ON

# Build the primary native SwiftUI app (`azahar_fuji_native`),
# plus optional Qt bundle (`bundle`), metadata CLI (`citra_meta`), and test suite (`tests`):
cmake --build build --target azahar_fuji_native bundle citra_meta tests
```

Launch **Azahar Fuji Native**:

```bash
open "./build/bundle/Azahar Fuji Native.app"
```

*(Optional classic Qt frontend bundle: `open "./build/bundle/Azahar Fuji.app"`)*

### Gatekeeper Notice for Prebuilt / Downloaded App Bundles

Downloaded releases are ad-hoc signed rather than notarized with an Apple Developer ID certificate. If macOS Quarantine flags a downloaded bundle as *"damaged and can't be opened"*, clear the quarantine extended attribute before launching:

```bash
xattr -cr "Azahar Fuji Native.app"
```

*(Adjust the path if moved into `/Applications` or if using `Azahar Fuji.app`.)*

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
