import argparse
import numpy as np
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use("Agg")          
import matplotlib.pyplot as plt

import imageio.v2 as imageio


def load_snapshots(path):
    snaps, meta, cur = [], [], []
    step, a = 0, 0.0
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if cur:
                    snaps.append(np.asarray(cur, dtype=np.float32))
                    meta.append((step, a))
                    cur = []
                p = line.split()
                try:
                    step, a = int(p[2]), float(p[4])
                except (IndexError, ValueError):
                    step, a = len(snaps), 0.0
            else:
                xy = line.split()
                if len(xy) >= 2:
                    cur.append((float(xy[0]), float(xy[1])))
    if cur:
        snaps.append(np.asarray(cur, dtype=np.float32))
        meta.append((step, a))
    if not snaps:
        raise SystemExit(f"No snapshots parsed from {path}")
    return snaps, meta


def render_frame(pts, L, floor_pct, contrast, grid, side_px):
    H, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=grid,
                             range=[[0, L], [0, L]])
    H = H ** contrast                                   # emphasise dense cells
    core = gaussian_filter(H, sigma=0.7)                # tight filament cores
    glow = gaussian_filter(H, sigma=3.0)                # soft bloom
    img = core + 0.5 * glow
    img = np.log1p(img)
    m = img.max()
    if m > 0:
        img /= m
    nz = img[img > 0]
    if nz.size:
        floor = np.percentile(nz, floor_pct)            # black-background floor
        img = np.clip((img - floor) / (1.0 - floor + 1e-9), 0, 1)
    img = img ** 0.8                                    # lift mid-tones

    fig = plt.figure(figsize=(side_px / 100, side_px / 100), dpi=100,
                     facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])                     # fill the figure
    ax.imshow(img, origin="lower", cmap="afmhot",
              interpolation="bilinear", vmin=0, vmax=1)
    ax.set_facecolor("black")
    ax.axis("off")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def pad_to_1080p(square_rgb):
    """Center a square RGB frame on a 1920x1080 black canvas."""
    s = square_rgb.shape[0]                             # assume square, s<=1080
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    if s > 1080:                                        # safety downscale
        square_rgb = square_rgb[:1080, :1080]
        s = 1080
    y0 = (1080 - s) // 2
    x0 = (1920 - s) // 2
    canvas[y0:y0 + s, x0:x0 + s] = square_rgb
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="output.dat")
    ap.add_argument("--out", default="cosmos.mp4")
    ap.add_argument("--box", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--floor", type=float, default=25.0,
                    help="void-suppression percentile (higher = more black)")
    ap.add_argument("--contrast", type=float, default=1.4,
                    help="density emphasis exponent")
    ap.add_argument("--grid", type=int, default=1000,
                    help="render histogram resolution")
    ap.add_argument("--side", type=int, default=1080,
                    help="square render size in px (<=1080)")
    args = ap.parse_args()

    snaps, meta = load_snapshots(args.file)
    print(f"loaded {len(snaps)} snapshots, "
          f"a={meta[0][1]:.3f}..{meta[-1][1]:.3f}, "
          f"N={len(snaps[0])}")

    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264",
                                quality=8, pixelformat="yuv420p",
                                macro_block_size=8)
    for k, pts in enumerate(snaps):
        sq = render_frame(pts, args.box, args.floor, args.contrast,
                          args.grid, args.side)
        frame = pad_to_1080p(sq)
        writer.append_data(frame)
        step, a = meta[k]
        print(f"  frame {k+1}/{len(snaps)}  a={a:.3f}  z={1/a-1:.2f}")
    writer.close()
    print(f"wrote {args.out}  (1920x1080, {args.fps} fps)")


if __name__ == "__main__":
    main()
