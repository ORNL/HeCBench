#!/usr/bin/env python3
"""Generate the synthetic test images for the sad benchmark.

Writes coins.bmp (a 630x459 scene of procedurally drawn coins) and coin.bmp
(a 116x116 crop of one coin, the search template), both as 24-bit
uncompressed BMP files that bitmap_image.hpp can read. The output is fully
determined by SEED, so rerunning the script reproduces the files exactly.

The images are made from nothing but this code, so they carry HeCBench's
BSD-3-Clause license. Only NumPy is required.

Usage: python3 make_images.py [output_dir]
"""

import struct
import sys
from pathlib import Path

import numpy as np

SEED = 2026
WIDTH, HEIGHT = 630, 459
TEMPLATE = 116
# Template crop origin (row, col); the coin drawn there is centred in the crop.
TEMPLATE_ORIGIN = (90, 360)

# (centre x, centre y, radius, metal, digit, rotation in degrees)
COINS = [
    (28, 30, 58, "silver", 2, 200),
    (176, 70, 54, "silver", 5, 0),
    (340, 42, 56, "nickel", 10, 170),
    (48, 162, 56, "nickel", 5, 85),
    (255, 194, 60, "bronze", 1, 180),
    (418, 148, 56, "silver", 20, 340),     # the template coin
    (135, 300, 57, "bronze", 1, 270),
    (386, 288, 57, "nickel", 10, 95),
    (276, 384, 59, "bronze", 2, 190),
    (14, 368, 54, "silver", 7, 10),
    (560, 420, 52, "brass", 5, 30),
    (600, 60, 46, "brass", 3, 300),
]

METALS = {
    "silver": (196, 198, 202),
    "nickel": (172, 176, 170),
    "bronze": (150, 104, 70),
    "brass": (196, 164, 92),
}

# Seven-segment layout: segment -> (u0, u1, v0, v1) in units of digit height.
SEGMENTS = {
    "a": (-0.25, 0.25, -0.50, -0.40), "b": (0.15, 0.25, -0.50, 0.00),
    "c": (0.15, 0.25, 0.00, 0.50), "d": (-0.25, 0.25, 0.40, 0.50),
    "e": (-0.25, -0.15, 0.00, 0.50), "f": (-0.25, -0.15, -0.50, 0.00),
    "g": (-0.25, 0.25, -0.05, 0.05),
}
DIGITS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}


def box_blur(img, r):
    """Separable box blur of radius r, with edge padding."""
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis)
        n = img.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        img = (hi - lo) / (2 * r + 1)
    return img


def draw_coin(scene, shadow, covered, rng, cx, cy, radius, metal, value, rot):
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy) / radius
    inside = r <= 1.0
    if not inside.any():
        return

    # Shadow cast down and to the right of the coin.
    shadow[np.hypot(dx - 5, dy - 6) <= radius] = 1.0
    covered |= inside

    t = np.deg2rad(rot)
    u = (np.cos(t) * dx + np.sin(t) * dy) / radius   # coin-local coordinates
    v = (-np.sin(t) * dx + np.cos(t) * dy) / radius
    theta = np.arctan2(v, u)

    # Relief height: raised rim, beaded ring, lettering band, digits, wear.
    h = np.zeros_like(r)
    h += np.where(r > 0.90, 1.0, 0.0)
    beads = np.cos(theta * 48) > 0.3
    h += np.where((r > 0.84) & (r < 0.88) & beads, 0.6, 0.0)
    letters = rng.random(64) > 0.35
    slot = ((theta + np.pi) / (2 * np.pi) * 64).astype(int) % 64
    h += np.where((r > 0.66) & (r < 0.78) & letters[slot]
                  & (np.cos(theta * 64 * 3) > -0.2), 0.5, 0.0)

    text = str(value)
    size = 0.62 if len(text) == 1 else 0.46
    for i, ch in enumerate(text):
        offset = (i - (len(text) - 1) / 2) * size * 0.80
        du, dv = (u - offset) / size, v / size
        for seg in DIGITS[ch]:
            u0, u1, v0, v1 = SEGMENTS[seg]
            h += np.where((du >= u0) & (du <= u1) & (dv >= v0) & (dv <= v1),
                          0.8, 0.0)

    h += 0.15 * box_blur(rng.standard_normal(r.shape), 1)
    h = box_blur(h, 1)

    # Light from the upper left on the slightly domed, embossed face.
    gy, gx = np.gradient(h)
    dome = np.clip(1.0 - r * r, 0.0, 1.0)
    shade = 0.82 + 0.10 * dome - 0.9 * (gx + gy) - 0.08 * r
    shade = np.clip(shade, 0.35, 1.25)

    base = np.array(METALS[metal], dtype=np.float64)
    tint = 1.0 + 0.04 * rng.standard_normal(3)
    coin = shade[..., None] * base * tint
    edge = np.clip((1.0 - r) * radius, 0.0, 1.0)[..., None]   # antialiased rim
    scene[:] = np.where(inside[..., None], scene * (1 - edge) + coin * edge, scene)


def make_scene():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    paper = 244 - 10 * (xx / WIDTH) - 6 * (yy / HEIGHT)
    paper = paper + 3 * box_blur(rng.standard_normal((HEIGHT, WIDTH)), 3)
    scene = np.repeat(paper[..., None], 3, axis=2) * np.array([1.0, 0.995, 0.98])

    shadow = np.zeros((HEIGHT, WIDTH))
    covered = np.zeros((HEIGHT, WIDTH), dtype=bool)
    layer = scene.copy()
    for cx, cy, radius, metal, value, rot in COINS:
        draw_coin(layer, shadow, covered, rng, cx, cy, radius, metal, value, rot)
    shadow = box_blur(shadow, 4)
    scene = scene * (1 - 0.28 * shadow[..., None])
    scene = np.where(covered[..., None], layer, scene)

    scene += 2.0 * rng.standard_normal(scene.shape)    # sensor noise
    return np.clip(np.rint(scene), 0, 255).astype(np.uint8)


def write_bmp(path, rgb):
    """Write an RGB array as a bottom-up, 24-bit uncompressed BMP."""
    height, width, _ = rgb.shape
    row = width * 3
    pad = (4 - row % 4) % 4
    data = b"".join(rgb[y, :, ::-1].tobytes() + b"\0" * pad
                    for y in range(height - 1, -1, -1))
    header = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0,
                       len(data), 2835, 2835, 0, 0)
    Path(path).write_bytes(header + info + data)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    scene = make_scene()
    r0, c0 = TEMPLATE_ORIGIN
    write_bmp(out / "coins.bmp", scene)
    write_bmp(out / "coin.bmp", scene[r0:r0 + TEMPLATE, c0:c0 + TEMPLATE])


if __name__ == "__main__":
    main()
