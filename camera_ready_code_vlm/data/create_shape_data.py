#!/usr/bin/env python3
"""Generate unverified multi-shape grid counting datasets.

This is a cleaned version of the multi-shape synthetic dataset generator used
for exploratory VLM counting experiments. It creates shape/count folders with
matching annotation CSVs and intentionally does not run model verification.
"""

import argparse
import csv
import os
import random
from typing import Callable, Dict, List, Tuple

from PIL import Image, ImageDraw


RGB = Tuple[int, int, int]
Point = Tuple[int, int]


def idx_to_rc(idx1: int, grid_size: int) -> Point:
    """Convert a 1-based patch index into a zero-based grid coordinate."""
    return divmod(idx1 - 1, grid_size)


def rc_to_center(row: int, col: int, patch_size: int) -> Point:
    return col * patch_size + patch_size // 2, row * patch_size + patch_size // 2


def manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def choose_positions(
    count: int,
    grid_size: int,
    min_manhattan: int,
    rng: random.Random,
    max_attempts: int = 5000,
) -> List[int]:
    """Pick 1-based patch indices satisfying the Manhattan-distance constraint."""
    cells = [(row, col) for row in range(grid_size) for col in range(grid_size)]
    for _ in range(max_attempts):
        rng.shuffle(cells)
        chosen: List[Point] = []
        for cell in cells:
            if all(manhattan(cell, prev) >= min_manhattan for prev in chosen):
                chosen.append(cell)
                if len(chosen) == count:
                    return [row * grid_size + col + 1 for row, col in chosen]
    raise RuntimeError(
        f"Could not place {count} objects on a {grid_size}x{grid_size} grid "
        f"with min_manhattan={min_manhattan}."
    )


def draw_circle(draw: ImageDraw.ImageDraw, center: Point, radius: int, color: RGB, width: int) -> None:
    cx, cy = center
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=color, width=width)


def draw_square(draw: ImageDraw.ImageDraw, center: Point, radius: int, color: RGB, width: int) -> None:
    cx, cy = center
    draw.rectangle([cx - radius, cy - radius, cx + radius, cy + radius], outline=color, width=width)


def draw_triangle(draw: ImageDraw.ImageDraw, center: Point, radius: int, color: RGB, width: int) -> None:
    cx, cy = center
    points = [(cx, cy - radius), (cx - radius, cy + radius), (cx + radius, cy + radius)]
    draw.line([points[0], points[1], points[2], points[0]], fill=color, width=width)


DRAWERS: Dict[str, Callable[[ImageDraw.ImageDraw, Point, int, RGB, int], None]] = {
    "circle": draw_circle,
    "square": draw_square,
    "triangle": draw_triangle,
}


def render(
    shape: str,
    patches_1b: List[int],
    grid_size: int,
    patch_size: int,
    radius: int,
    stroke_width: int,
    background: RGB,
    foreground: RGB,
) -> Image.Image:
    image = Image.new("RGB", (grid_size * patch_size, grid_size * patch_size), background)
    draw = ImageDraw.Draw(image)
    drawer = DRAWERS[shape]
    for patch in patches_1b:
        row, col = idx_to_rc(patch, grid_size)
        drawer(draw, rc_to_center(row, col, patch_size), radius, foreground, stroke_width)
    return image


def parse_rgb(value: str) -> RGB:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3 or any(part < 0 or part > 255 for part in parts):
        raise argparse.ArgumentTypeError("RGB values must be formatted as r,g,b with 0..255 values.")
    return parts[0], parts[1], parts[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a multi-shape synthetic counting dataset.")
    parser.add_argument("--out_root", default="shapes_dataset")
    parser.add_argument("--shapes", nargs="+", default=["circle", "square", "triangle"], choices=sorted(DRAWERS))
    parser.add_argument("--counts", type=int, nargs="+", default=list(range(5, 11)))
    parser.add_argument("--images_per_count", type=int, default=50)
    parser.add_argument("--grid_size", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=28)
    parser.add_argument("--radius", type=int, default=10)
    parser.add_argument("--stroke_width", type=int, default=2)
    parser.add_argument("--min_manhattan", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--background", type=parse_rgb, default=(255, 255, 255))
    parser.add_argument("--foreground", type=parse_rgb, default=(0, 0, 0))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_root, exist_ok=True)

    for shape in args.shapes:
        shape_root = os.path.join(args.out_root, shape)
        os.makedirs(shape_root, exist_ok=True)
        for count in args.counts:
            count_dir = os.path.join(shape_root, str(count))
            os.makedirs(count_dir, exist_ok=True)
            csv_path = os.path.join(count_dir, "annotations.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "shape", "count", "patch_indices", "centers_px"])
                for image_idx in range(args.images_per_count):
                    patches = choose_positions(count, args.grid_size, args.min_manhattan, rng)
                    image = render(
                        shape=shape,
                        patches_1b=patches,
                        grid_size=args.grid_size,
                        patch_size=args.patch_size,
                        radius=args.radius,
                        stroke_width=args.stroke_width,
                        background=args.background,
                        foreground=args.foreground,
                    )
                    image_name = f"img_{image_idx + 1:03d}.png"
                    image.save(os.path.join(count_dir, image_name))
                    centers = [rc_to_center(*idx_to_rc(patch, args.grid_size), args.patch_size) for patch in patches]
                    writer.writerow([image_name, shape, count, patches, centers])
            print(f"[OK] {shape} count={count}: wrote {args.images_per_count} images")

    print(f"[DONE] dataset root: {args.out_root}")


if __name__ == "__main__":
    main()
