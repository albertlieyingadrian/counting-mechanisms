#!/usr/bin/env python3
"""Generate and evaluate structured visual counting examples.

This script corresponds to the paper's practical implication experiment: adding
horizontal structure to an image can help a VLM distribute counting computation
across visual regions. It creates matched unstructured, structured, and CoT
variants, queries the model, and stores predictions plus object positions.
"""

import argparse
import csv
import json
import os
import random
import re
from typing import List, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


GRID_SIZE = 12
PATCH_SIZE = 28
RADIUS = 10
BG = (255, 255, 255)
FG = (255, 0, 0)


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def valid_layout(points: List[Tuple[int, int]], min_dist: int, max_per_partition: int, partitions: int) -> bool:
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if manhattan_distance(points[i], points[j]) < min_dist:
                return False

    counts = [0] * partitions
    stripe_height = GRID_SIZE // partitions
    for row, _ in points:
        counts[min(row // stripe_height, partitions - 1)] += 1
    return all(count <= max_per_partition for count in counts)


def generate_layout(
    num_objects: int,
    min_dist: int,
    max_per_partition: int,
    partitions: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    cells = [(row, col) for row in range(GRID_SIZE) for col in range(GRID_SIZE)]
    while True:
        points = rng.sample(cells, num_objects)
        if valid_layout(points, min_dist, max_per_partition, partitions):
            return points


def render_circles(positions: List[Tuple[int, int]], patch_size: int = PATCH_SIZE) -> Image.Image:
    image = Image.new("RGB", (GRID_SIZE * patch_size, GRID_SIZE * patch_size), BG)
    draw = ImageDraw.Draw(image)
    for row, col in positions:
        cx = col * patch_size + patch_size // 2
        cy = row * patch_size + patch_size // 2
        draw.ellipse([cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS], fill=FG)
    return image


def add_horizontal_structure(
    image: Image.Image,
    partitions: int = 4,
    line_width: int = 3,
    row_symbols: bool = True,
) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    step = height / partitions

    for idx in range(1, partitions):
        y = step * idx
        draw.line([(0, y), (width, y)], fill=(0, 0, 0), width=line_width)

    if row_symbols:
        symbols = ["@", "&", "#", "$"]
        try:
            font = ImageFont.truetype("DejaVuSansMono.ttf", 18)
        except OSError:
            font = ImageFont.load_default()
        for row in range(partitions):
            draw.text((12, step * row + step / 2), symbols[row % len(symbols)], fill=(0, 0, 0), font=font)

    return image


def build_messages(mode: str):
    if mode == "structured":
        question = (
            "How many circles are there in this image?\n"
            "Scan the image sequentially based on the horizontal lines in the image.\n"
            "Always respond with just the final numeric answer."
        )
    elif mode == "cot":
        question = (
            "How many circles are there in this image?\n"
            "Let's count step by step. Finally, provide the total number of circles "
            "at the end with this format:\nTotal circles: x"
        )
    else:
        question = (
            "How many circles are there in this image?\n"
            "Always respond with just the final numeric answer."
        )

    return [
        {"role": "system", "content": [{"type": "text", "text": "You are supposed to count the circles in the image."}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]


def extract_prediction(text: str, mode: str) -> int:
    if mode == "cot":
        match = re.search(r"Total circles:\s*(\d+)", text)
        if match:
            return int(match.group(1))
    match = re.search(r"\d+", text or "")
    return int(match.group(0)) if match else -1


@torch.no_grad()
def ask_model(model, processor, image: Image.Image, mode: str, max_new_tokens: int) -> Tuple[int, str]:
    device = next(model.parameters()).device
    prompt = processor.apply_chat_template(build_messages(mode), tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    out = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
    )
    generated = processor.tokenizer.decode(
        out.sequences[0, batch["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    return extract_prediction(generated, mode), generated


def write_rows(path: str, rows: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "gt_count", "prediction", "correct", "positions", "model_output"],
        )
        writer.writeheader()
        writer.writerows(rows)


def load_model(model_id: str):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    return model, processor


def main():
    parser = argparse.ArgumentParser(description="Structured visual counting experiment.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out_root", default="outputs/structured_visual")
    parser.add_argument("--object_counts", type=int, nargs="+", default=[10, 12, 14, 16, 18, 20])
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--min_dist", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--max_per_partition", type=int, default=5)
    parser.add_argument("--skip_model_eval", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    model = processor = None
    if not args.skip_model_eval:
        model, processor = load_model(args.model_id)

    summary = {}
    for count in args.object_counts:
        mode_rows = {"unstructured": [], "structured": [], "cot": []}
        for sample_idx in range(args.num_samples):
            positions = generate_layout(
                count,
                args.min_dist,
                args.max_per_partition,
                args.partitions,
                rng,
            )
            image_id = f"img_{sample_idx:04d}.png"
            unstructured = render_circles(positions)
            structured = add_horizontal_structure(unstructured, partitions=args.partitions)

            images = {
                "unstructured": unstructured,
                "structured": structured,
                "cot": unstructured,
            }
            for mode, image in images.items():
                mode_dir = os.path.join(args.out_root, mode, str(count))
                os.makedirs(mode_dir, exist_ok=True)
                image.save(os.path.join(mode_dir, image_id))

                pred, text = (-1, "") if args.skip_model_eval else ask_model(
                    model,
                    processor,
                    image,
                    mode,
                    max_new_tokens=256 if mode == "cot" else 4,
                )
                mode_rows[mode].append({
                    "image_id": image_id,
                    "gt_count": count,
                    "prediction": pred if pred >= 0 else "",
                    "correct": int(pred == count),
                    "positions": repr(positions),
                    "model_output": text,
                })

        for mode, rows in mode_rows.items():
            csv_path = os.path.join(args.out_root, mode, str(count), "data.csv")
            write_rows(csv_path, rows)
            denom = len(rows) or 1
            summary[f"{mode}_{count}"] = sum(row["correct"] for row in rows) / denom
            print(f"[OK] {mode} count={count}: {summary[f'{mode}_{count}']:.3f}")

    with open(os.path.join(args.out_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] wrote outputs to {args.out_root}")


if __name__ == "__main__":
    main()
