#!/usr/bin/env python3
"""Automated MetalFX Frame Interpolation runner & contact-sheet generator for Azahar Fuji.

Usage examples:
  python3 scripts/fi_autotest.py \
      --rom /path/to/game.cci --label default --slot 1 --out-dir /tmp/fi_runs

  python3 scripts/fi_autotest.py \
      --rom installed:0004000000086400 --label mv_src --slot 1 \
      --env AZAHAR_METAL_FI_VIZ=mv_src --env AZAHAR_METAL_FI_DEBUG=1 \
      --out-dir /tmp/fi_runs
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

APP_BIN = str(
    Path(__file__).resolve().parent.parent
    / "build/bundle/Azahar Fuji.app/Contents/MacOS/Azahar Fuji"
)
LOG_PATH = Path.home() / "Library/Application Support/Azahar/log/azahar_log.txt"
DEFAULT_ROM = os.environ.get("AZAHAR_AUTO_ROM", "")
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

DEFAULT_SCRIPT_TEMPLATE = """\
wait 2.5
load {slot}
wait 1.2
pair 00_idle
hold left
wait 0.35
burst 0.08 4 01_run_left
release left
wait 0.25
hold right
wait 0.35
burst 0.08 4 02_run_right
release right
wait 0.25
hold down
wait 0.35
burst 0.08 4 03_run_down
release down
wait 0.25
hold up
wait 0.35
burst 0.08 4 04_run_up
release up
wait 0.2
quit
"""


def make_sheet_pillow(images: list[Path], out_path: Path, cols: int, tile_w: int, tile_h: int,
                      crop_box: tuple[float, float, float, float] | None = None) -> bool:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    if not images:
        return False
    rows = (len(images) + cols - 1) // cols
    pad = 6
    label_h = 20
    canvas = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + label_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, img_path in enumerate(images):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + label_h + pad)
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if crop_box is not None:
                w, h = im.size
                box = (int(crop_box[0] * w), int(crop_box[1] * h),
                       int(crop_box[2] * w), int(crop_box[3] * h))
                im = im.crop(box)
            im = im.resize((tile_w, tile_h), Image.Resampling.NEAREST if crop_box else Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + label_h))
        draw.text((x + 4, y + 3), img_path.stem, fill=(230, 230, 240))

    canvas.save(out_path)
    return True


def make_sheet_ffmpeg(images: list[Path], out_path: Path, cols: int, tile_w: int, tile_h: int,
                      crop_box: tuple[float, float, float, float] | None = None) -> bool:
    if not images or not Path(FFMPEG_BIN).exists():
        return False
    rows = (len(images) + cols - 1) // cols
    with tempfile.TemporaryDirectory() as tmp:
        for idx, img_path in enumerate(images):
            link = Path(tmp) / f"f_{idx:04d}.png"
            os.symlink(img_path, link)
        vf_parts = []
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            cw = x1 - x0
            ch = y1 - y0
            vf_parts.append(f"crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{x0:.4f}:ih*{y0:.4f}")
        vf_parts.append(f"scale={tile_w}:{tile_h}:flags={'neighbor' if crop_box else 'lanczos'}")
        vf_parts.append(f"tile={cols}x{rows}:padding=6:margin=6:color=0x121216")
        cmd = [
            FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "1", "-start_number", "0",
            "-i", str(Path(tmp) / "f_%04d.png"),
            "-frames:v", "1", "-vf", ",".join(vf_parts),
            str(out_path),
        ]
        res = subprocess.run(cmd, check=False)
        return res.returncode == 0


def build_sheet(images: list[Path], out_path: Path, cols: int, tile_w: int, tile_h: int,
                crop_box: tuple[float, float, float, float] | None = None) -> bool:
    if make_sheet_pillow(images, out_path, cols, tile_w, tile_h, crop_box):
        return True
    return make_sheet_ffmpeg(images, out_path, cols, tile_w, tile_h, crop_box)


def extract_log_summary(log_file: Path) -> list[str]:
    if not log_file.exists():
        return [f"(log not found: {log_file})"]
    patterns = [
        r"MetalFX FI pacing active",
        r"MetalFX FrameInterpolator summary",
        r"Geometry MV filter stats",
        r"Geometry MV summary",
        r"Geometry MV scene_cut",
        r"Geometry MV reject",
        r"Metal Scheduler runtime metrics",
        r"Metal Rasterizer perf summary",
    ]
    rx = re.compile("|".join(patterns))
    out = []
    for line in log_file.read_text(errors="replace").splitlines():
        if rx.search(line):
            out.append(line)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Azahar Fuji FI autotest and build contact sheets.")
    parser.add_argument("--app", default=APP_BIN, help="Path to the Azahar Fuji executable.")
    parser.add_argument("--label", default="run", help="Subdirectory / report label.")
    parser.add_argument("--rom", default=DEFAULT_ROM, help="ROM path or installed:<HEX_TITLE_ID> (or $AZAHAR_AUTO_ROM).")
    parser.add_argument("--slot", type=int, default=1, help="Savestate slot for default script.")
    parser.add_argument("--script", default=None, help="Optional custom action script path.")
    parser.add_argument("--out-dir", required=True, help="Output base directory.")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env var (repeatable).")
    parser.add_argument("--timeout", type=int, default=90, help="Process timeout in seconds.")
    parser.add_argument("--crop", default="0.32,0.32,0.68,0.88",
                        help="Normalized crop box x0,y0,x1,y1 for zoomed detail sheet.")
    args = parser.parse_args()

    if not args.rom:
        print("Missing ROM: pass --rom /path/to/game.cci (or installed:<HEX_TITLE_ID>) or set AZAHAR_AUTO_ROM.",
              file=sys.stderr)
        return 2

    run_dir = Path(args.out_dir) / args.label
    run_dir.mkdir(parents=True, exist_ok=True)
    for old_png in run_dir.glob("*.png"):
        old_png.unlink()

    if args.script:
        script_path = Path(args.script)
    else:
        script_path = run_dir / "actions.txt"
        script_path.write_text(DEFAULT_SCRIPT_TEMPLATE.format(slot=args.slot))

    env = os.environ.copy()
    env["AZAHAR_AUTO_ROM"] = args.rom
    env["AZAHAR_AUTO_SCRIPT"] = str(script_path)
    env["AZAHAR_AUTO_OUT_DIR"] = str(run_dir)
    for item in args.env:
        if "=" not in item:
            print(f"Invalid --env value (expected KEY=VAL): {item}", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        env[k] = v

    print(f"[{args.label}] Running Azahar Fuji -> {run_dir}")
    proc = subprocess.Popen([args.app], env=env)
    try:
        rc = proc.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print(f"[{args.label}] Timed out after {args.timeout}s, killing PID {proc.pid}", file=sys.stderr)
        proc.kill()
        rc = proc.wait()
    print(f"[{args.label}] Exit code: {rc}")

    mid_imgs = sorted(run_dir.glob("*_mid.png"))
    curr_imgs = sorted(run_dir.glob("*_curr.png"))
    pair_imgs: list[Path] = []
    curr_map = {p.name.replace("_curr.png", ""): p for p in curr_imgs}
    for m in mid_imgs:
        key = m.name.replace("_mid.png", "")
        pair_imgs.append(m)
        if key in curr_map:
            pair_imgs.append(curr_map[key])

    single_imgs = sorted(p for p in run_dir.glob("*.png") if not p.name.startswith("sheet_"))
    sheet_input = pair_imgs if pair_imgs else single_imgs
    if sheet_input:
        full_sheet = run_dir / "sheet_full.png"
        ok_full = build_sheet(sheet_input, full_sheet, cols=4 if pair_imgs else 4,
                              tile_w=400, tile_h=240, crop_box=None)
        print(f"[{args.label}] Full sheet ({len(sheet_input)} frames): {full_sheet} (ok={ok_full})")

        crop_parts = tuple(float(v) for v in args.crop.split(","))
        crop_src = mid_imgs if mid_imgs else single_imgs
        crop_sheet = run_dir / "sheet_crop.png"
        ok_crop = build_sheet(crop_src, crop_sheet, cols=4, tile_w=360, tile_h=340,
                              crop_box=crop_parts)
        print(f"[{args.label}] Crop sheet ({len(crop_src)} frames): {crop_sheet} (ok={ok_crop})")
    else:
        print(f"[{args.label}] No PNG captures found in {run_dir}")

    summary = extract_log_summary(LOG_PATH)
    summary_path = run_dir / "log_summary.txt"
    summary_path.write_text("\n".join(summary) + "\n")
    print(f"[{args.label}] Log summary ({len(summary)} lines) -> {summary_path}")
    for line in summary[-12:]:
        print("  ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
