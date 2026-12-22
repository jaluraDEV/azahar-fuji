# Azahar Fuji — Automated FI Test Workflow

`fi_autotest.py` launches the built `Azahar Fuji.app` directly into a ROM, loads a savestate, replays scripted inputs, captures exact interpolated midpoint (`*_mid.png`) and real current (`*_curr.png`) frames, builds contact sheets (`sheet_full.png`, `sheet_crop.png`), and summarizes the Metal/FI metrics from `~/Library/Application Support/Azahar/log/azahar_log.txt`.

> Note: The script runs with a real dedicated AppKit `NSWindow` (bypassing SwiftUI `WindowGroup` lazy startup) so MetalFX Frame Interpolation and display-link pacing match real gameplay.

## Quick Start

```zsh
# Build & sign app bundle first
cmake --build /path/to/azahar-master/build --config Release --target bundle

# Run against a ROM file + savestate slot 1
python3 /path/to/azahar-master/scripts/fi_autotest.py \
  --rom /path/to/game.cci \
  --slot 1 \
  --label default \
  --out-dir /tmp/fi_runs

# Run against an installed CIA title ID (hex) with FI motion visualization
python3 /path/to/azahar-master/scripts/fi_autotest.py \
  --rom installed:0004000000086400 \
  --script /tmp/rails_script.txt \
  --label rails_mv \
  --env AZAHAR_METAL_FI_VIZ=mv \
  --env AZAHAR_METAL_FI_DEBUG=1 \
  --out-dir /tmp/fi_runs
```

Outputs are written to `<out-dir>/<label>/`:
- `*_mid.png` / `*_curr.png` — exact BGRA8Unorm `1600×960` (or active top-screen size) frames captured straight after `ProcessNormalizedFrame()`.
- `sheet_full.png` — side-by-side contact sheet (`mid`, `curr` pairs).
- `sheet_crop.png` — zoomed contact sheet (`--crop x0,y0,x1,y1`, default `0.32,0.32,0.68,0.88`). Uses Pillow if installed, otherwise falls back to `/opt/homebrew/bin/ffmpeg`.
- `log_summary.txt` — extracted `MetalFX`, `Geometry MV`, `Metal Rasterizer`, and `Metal Scheduler` lines from `azahar_log.txt`.

## Action Script Format

One command per line:

| Command | Meaning |
| :--- | :--- |
| `wait <seconds>` | Sleep while emulation runs |
| `load <slot>` | Load savestate slot `1..5` |
| `save <slot>` | Save savestate slot `1..5` |
| `hold <key>` | Hold a keyboard input (`up`, `down`, `left`, `right`, etc.) |
| `release <key>` | Release a held key |
| `press <key> [sec]` | Press and release a key |
| `shot <name>` | Capture `<name>_curr.png` |
| `pair <name>` | Capture `<name>_mid.png` + `<name>_curr.png` |
| `burst <dt> <n> <prefix>` | Capture `n` `pair`s spaced by `dt` seconds (`<prefix>_00..`) |
| `quit` | Cleanly exit the app |

Example script:

```text
wait 1.5
load 1
wait 1.0
hold up
wait 0.4
burst 0.14 8 01_rails_up
release up
wait 0.1
quit
```

When `AZAHAR_AUTO_SCRIPT` is set, keyboard input is forced in-memory (without modifying user preferences) so a connected physical gamepad never swallows scripted inputs.

## Environment Flags

### Automation (`FujiBridge` / `AzaharFujiApp`)
- `AZAHAR_AUTO_ROM` — ROM path or `installed:<HEX_TITLE_ID>`
- `AZAHAR_AUTO_STATE` — optional savestate slot loaded automatically
- `AZAHAR_AUTO_SCRIPT` — path to action script
- `AZAHAR_AUTO_OUT_DIR` — directory for captured PNGs

### MetalFX Frame Interpolation Diagnostics
- `AZAHAR_METAL_FI_DEBUG=1` — verbose FI / Geo-MV / depth logs
- `AZAHAR_METAL_FI_NO_GEO_MV=1` — disable Geometry Motion Vectors (pure Optical Flow A/B baseline)
- `AZAHAR_METAL_FI_REAL_DEPTH=0|norm_only|1` — toggle real 3DS depth passthrough (`1` is default)
- `AZAHAR_METAL_FI_DEPTH_INVERT=1` — invert normalized depth
- `AZAHAR_METAL_FI_MTL4=1` — opt into `MTL4FXFrameInterpolator` (default uses safer Metal 3 `MTLFXFrameInterpolator`)
- `AZAHAR_METAL_FI_M3=1` — force Metal 3 `MTLFXFrameInterpolator`
- `AZAHAR_METAL_FI_ALPHA_LE=1` — use `LessEqual` instead of `Equal` depth compare for alpha-tested MV draws
- `AZAHAR_METAL_FI_VIZ=mv|depth|cut|diff|split|depth_blend|mv_src` — non-strobing diagnostic overlay

## Troubleshooting
- If an earlier run used `WindowGroup`, it could sit idle in the library screen; `AzaharFujiApp` now opens a dedicated `NSWindow` whenever `AZAHAR_AUTO_ROM` is set.
- If a run stalls, `--timeout` sends `SIGKILL` cleanly (pass a short value like `--timeout 35`).
- Check savestates under `~/Library/Application Support/Azahar/states/<TITLE_ID>.0<slot>.cst`.
- Unit tests should be run separately with `MTL_DEBUG_LAYER=1`:
  - `MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metalfx]"`
  - `AZAHAR_METAL_FI_MTL4=1 MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metalfx]"`
  - `MTL_DEBUG_LAYER=1 ./build/bin/Release/tests "[metal]"`
  - `ctest --test-dir build --output-on-failure -C Release`
