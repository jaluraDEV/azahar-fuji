<p align="center">
  <img src="dist/azahar_fuji_logo.png" alt="Azahar Fuji" width="285">
</p>

<h1 align="center">Azahar Fuji</h1>

<p align="center">
  A Nintendo 3DS emulator fork of <a href="https://github.com/azahar-emu/azahar"><strong>Azahar</strong></a> focused on <strong>Apple Silicon Macs</strong> and native <strong>Metal</strong> rendering.
</p>

> [!IMPORTANT]
> **Unofficial Fork — Please Do Not Report Bugs to Upstream Azahar**
>
> **Azahar Fuji** is an unofficial, independent fork featuring an **AI-assisted native Metal backend** for **Apple Silicon Macs (`arm64`)**.
>
> - **Do not** open issues or bug reports for Azahar Fuji on the upstream [Azahar](https://github.com/azahar-emu/azahar) repository or Discord.
> - **Not built for mobile:** Mobile platforms (**Android** and **iOS**) are **not** built, tested, or supported in this fork. Legacy upstream files for other platforms remain in the tree from Azahar, but are unmaintained here.
> - **No built-in Nintendo keys:** Upstream's built-in crypto keyblob (`default_keys.h` / `ENABLE_BUILTIN_KEYBLOB`) has been completely removed. Decrypted titles work out of the box; features requiring console/system keys (such as Amiibo or console-unique/system decryption) require your own legally dumped `keys.txt` in `sysdata/`.

**Azahar Fuji** is a free and open-source high-level Nintendo 3DS emulator based on [**Azahar**](https://github.com/azahar-emu/azahar), continuing the legacy of **Citra**. This fork focuses on delivering a native Apple Silicon experience on macOS with a custom Metal renderer built directly on Objective-C++ and native Apple Silicon GPU features, while keeping Vulkan (via MoltenVK) available in Graphics Settings for 1:1 comparisons.

*Azahar Fuji is based on Azahar and Citra, and is not affiliated with or endorsed by Nintendo.*

---

## What Makes Azahar Fuji Special

### Native Apple Silicon Metal Architecture
- **Direct Objective-C++ Metal Backend (`src/video_core/renderer_metal/`):** Built directly on Apple's Metal framework without external C++ wrapper dependencies.
- **Apple Silicon GPU Hardware Features (`src/video_core/shader/generator/`):** Generates native Metal Shading Language (MSL) shaders utilizing tile-memory **Framebuffer Fetch** (`[[color(0)]]`) for PICA blending/LogicOp emulation, **Raster Order Groups** (`[[raster_order_group(0)]]`) for fragment synchronization, and Apple7+ **`[[mesh]]` shaders** (`mesh_main`).
- **Async Pipeline Compilation & v2 Disk Cache (`MTLBinaryArchive`):** Canonicalized pipeline state keys, background async `MTLLibrary`/PSO compilation, parallel cache pre-warming with non-blocking disk flushes, and per-title `.mtlc` metadata paired with native `<title_id>.metallib` (`MTLBinaryArchive`) GPU binaries to minimize shader stutter.
- **Side-by-Side API Comparison:** **Vulkan (MoltenVK)** and **Software** renderers remain selectable alongside **Metal** (`Emulation -> Configure -> Graphics`) for 1:1 comparisons.

### Exclusive Metal Graphics Enhancements (`Graphics -> Enhancements`)
- **MetalFX Spatial Upscaling (`MetalFX.framework`):** Optional Apple **MetalFX Spatial** upscaling (`Enable MetalFX Spatial Upscaling`, Metal only). Normalizes and upscales 3DS screen output on MetalFX-capable Macs whenever the display area exceeds the internal rendering resolution, falling back cleanly when downscaling or unsupported (supports per-game settings).
- **16x Anisotropic Filtering:** Hardware anisotropic filtering (`Off (1x)`, `2x`, `4x`, `8x`, `16x`, defaulting to `16x`) via the **Anisotropic Filtering** dropdown (Metal only, per-game configurable), updating sampler states dynamically mid-game without restarting.
- **Built-In Native Metal Post-Processing Shaders (`metal_present.metal`):** Dedicated Metal presentation shaders selectable directly under **Post-Processing Shader** when Metal is active (compatible with both standard presentation and MetalFX-upscaled output):
  - `3DS LCD Color (builtin)` — calibrated 3DS LCD color response
  - `3DS LCD Color + CAS (builtin)` — LCD color calibration combined with Contrast Adaptive Sharpening
  - `CAS Sharpening (builtin)` — Contrast Adaptive Sharpening
  - `3DS LCD Grid (builtin)` — subtle 3DS LCD subpixel grid simulation
  - `CRT Scanlines (builtin)` — soft CRT scanline filter
  - `Bicubic (builtin)` — smooth Catmull-Rom bicubic scaling filter

### macOS Display Tuning & Optimizations
- **ProMotion 120Hz+ Frame Pacing:** Uses `[cmdbuf presentDrawable:afterMinimumDuration:]` on 100Hz+ displays when VSync and **Enable display refresh rate detection** are active (at speed limits up to 105% and when macOS Low Power Mode is off) for smoother pacing on ProMotion displays.
- **Low-Latency Drawables:** Dynamically sets `CAMetalLayer.maximumDrawableCount` to `2` when synced for lower presentation latency, or `3` when **Enable async presentation** is enabled.
- **Optimized Framebuffer Readback/Decode:** Hoists framebuffer color-format branching out of the per-pixel conversion loop (`LoadFBToScreenInfo`) to cut CPU overhead during presentation.
- **Native macOS App Bundle & Clean Fork Separation:** Builds as `Azahar Fuji.app` for Apple Silicon (`arm64`) with Metal API Validation tests (`MTL_DEBUG_LAYER=1`), keeps `~/Library/Application Support/Azahar/` compatibility, and removes upstream's built-in crypto keyblob.

---

## System Requirements (Supported Target)

```text
Hardware:         Apple Silicon Mac (M-series, arm64)
Operating System: macOS 13.4 (Ventura) or newer
Graphics:         Apple Silicon GPU with Metal support
Memory:           4 GB RAM or more recommended
```

---

## Building from Source (macOS Apple Silicon)

### Prerequisites

- Xcode / Xcode Command Line Tools (`AppleClang 15.0+`)
- `cmake` (3.25+), `ninja`, and OpenSSL 3.x (e.g. via Homebrew: `brew install cmake ninja openssl@3`)

### Clone & Build

```bash
git clone --recursive https://github.com/jaluraDEV/azahar-fuji.git
cd azahar-fuji

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_BUILTIN_KEYBLOB=OFF \
  -DUSE_SYSTEM_OPENSSL=ON
cmake --build build --target citra_meta tests
```

- `-DENABLE_BUILTIN_KEYBLOB=OFF` is required (`default_keys.h` has been removed from this fork).
- `-DUSE_SYSTEM_OPENSSL=ON` links against OpenSSL 3.x (Apache-2.0) instead of static LibreSSL. On Apple Silicon, Homebrew's `openssl@3` is auto-detected; for distributable macOS 13.4+ builds or custom OpenSSL 3.x prefixes, pass `-DOPENSSL_ROOT_DIR=/path/to/openssl3`.

Launch the built macOS app bundle:

```bash
open "./build/bin/Release/Azahar Fuji.app"
```

### Installing Prebuilt Releases (macOS Gatekeeper Notice)

Prebuilt release archives (`Azahar Fuji.app`) are ad-hoc signed rather than notarized with an Apple Developer ID certificate. If macOS reports that the app *"is damaged and can't be opened"* or blocks it via Gatekeeper quarantine after downloading, clear the quarantine attribute in Terminal before opening:

```bash
xattr -cr "Azahar Fuji.app"
```

(If you moved it into `/Applications`, run `xattr -cr "/Applications/Azahar Fuji.app"`.)

### Running Tests

Run the Metal GPU & shader validation tests (with Metal API validation enabled) and the CTest suite:

```bash
MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"
ctest --test-dir build --output-on-failure -C Release
```

---

## User Data Location

By default on macOS, Azahar Fuji uses:

```text
~/Library/Application Support/Azahar/
```

This preserves compatibility with existing Azahar savegames, NAND/SDMC data, configuration files, and shader caches.

---

## Credits & License

Azahar Fuji is derived from [**Azahar**](https://github.com/azahar-emu/azahar) and the **Citra Emulator Project**. All credit for the upstream emulator core, UI foundation, and community work goes to the Azahar and Citra contributors.

Licensed under the **GNU General Public License** (GPLv2 / GPLv3 or any later version; see [LICENSE.txt](LICENSE.txt) and [misc/licenses/gplv2.txt](misc/licenses/gplv2.txt)).
