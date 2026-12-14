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

## Key Focus: Apple Silicon & Native Metal

- **AI-Assisted Native Metal Backend (`src/video_core/renderer_metal/`):** Direct Objective-C++ Metal implementation without external C++ wrapper dependencies.
- **Native MSL Shader Generation (`src/video_core/shader/generator/`):** Generates Metal Shading Language shaders using Apple Silicon hardware features such as `[[raster_order_group(0)]]`, Framebuffer Fetch (`[[color(0)]]`), and `[[mesh]]` shaders.
- **Side-by-Side API Comparison:** Vulkan (MoltenVK) and Software renderers remain selectable alongside Metal (`Settings -> Graphics`).
- **Native macOS App Bundle:** Builds as `Azahar Fuji.app` with Apple Silicon (`arm64`) support.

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
