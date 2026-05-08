#!/usr/bin/env python3
"""CountScope analysis over structured visual partitions.

This script patches local visual windows into a blank target image and records
the maximum CountScope probability assigned to each row/partition count.
"""

import argparse
import ast
import csv
import json
import os
import re
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


QUESTION = "How many circles exist in the image? Answer with a single integer only."


def natkey(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def prepare_inputs(processor, image_path: str, question: str, device: str):
    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are supposed to count the circles in the image."}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def vision_tokens(processor, batch) -> List[int]:
    tokens = processor.tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())
    positions = []
    idx = 0
    while idx < len(tokens):
        if tokens[idx] == "<|vision_start|>":
            idx += 1
            while idx < len(tokens) and tokens[idx] != "<|vision_end|>":
                positions.append(idx)
                idx += 1
        idx += 1
    return positions


def infer_hw(num_tokens: int) -> Tuple[int, int]:
    best = (1, num_tokens)
    gap = num_tokens
    for h in range(1, int(num_tokens ** 0.5) + 1):
        if num_tokens % h == 0:
            w = num_tokens // h
            if abs(h - w) < gap:
                best = (h, w)
                gap = abs(h - w)
    return best


def decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0 and hasattr(module[0], "self_attn"):
            return module
    raise RuntimeError("Could not locate decoder layers.")


@torch.no_grad()
def collect_hidden_states(model, batch, positions: List[int]) -> Dict[int, Dict[int, torch.Tensor]]:
    out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    cache = {}
    for layer_idx, hidden in enumerate(out.hidden_states[1:]):
        cache[layer_idx] = {pos: hidden[0, pos].detach() for pos in positions if pos < hidden.size(1)}
    return cache


@contextmanager
def patch_layers(model, cache, patch_positions: List[int], start_layer: int, end_layer: int):
    blocks = decoder_layers(model)
    end_layer = min(end_layer, len(blocks) - 1)
    handles = []
    eps = 1e-6

    def make_hook(layer_idx: int):
        src = cache.get(layer_idx, {})

        def hook(_, inputs):
            hidden = inputs[0].clone()
            for pos in patch_positions:
                rep = src.get(pos)
                if rep is None or pos >= hidden.size(1):
                    continue
                rep = rep.to(hidden.device, hidden.dtype)
                scale = hidden[:, pos, :].norm(dim=-1, keepdim=True) / (
                    rep.norm(dim=-1, keepdim=True) + eps
                )
                hidden[:, pos, :] = rep * scale
            return (hidden,) + tuple(inputs[1:])

        return hook

    for layer_idx in range(start_layer, end_layer + 1):
        handles.append(blocks[layer_idx].register_forward_pre_hook(make_hook(layer_idx)))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def digit_ids(tokenizer) -> List[int]:
    return [tokenizer.encode(str(i), add_special_tokens=False)[-1] for i in range(10)]


def parse_positions(value: str) -> List[Tuple[int, int]]:
    parsed = ast.literal_eval(value)
    return [(int(row), int(col)) for row, col in parsed]


def row_counts(positions: List[Tuple[int, int]], partitions: int, grid_size: int) -> List[int]:
    counts = [0] * partitions
    stripe_height = grid_size // partitions
    for row, _ in positions:
        counts[min(row // stripe_height, partitions - 1)] += 1
    return counts


@torch.no_grad()
def run_image(processor, model, tokenizer, image_path, target_path, positions, args):
    source = prepare_inputs(processor, image_path, args.question, args.device)
    target = prepare_inputs(processor, target_path, args.question, args.device)
    vis = vision_tokens(processor, source)
    if not vis:
        return None

    height, width = infer_hw(len(vis))
    layer_cache = collect_hidden_states(model, source, vis)
    row_probabilities = [0.0] * args.partitions
    counts = row_counts(positions, args.partitions, args.grid_size)
    ids = digit_ids(tokenizer)
    radius = args.window_size // 2

    for row in tqdm(range(height), desc=os.path.basename(image_path), leave=False):
        for col in range(width):
            patch_positions = []
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    rr, cc = row + dr, col + dc
                    if 0 <= rr < height and 0 <= cc < width:
                        patch_positions.append(vis[rr * width + cc])

            with patch_layers(model, layer_cache, patch_positions, args.start_layer, args.end_layer):
                out = model.generate(
                    **target,
                    do_sample=False,
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            if not out.scores:
                continue
            digit_probs = torch.softmax(out.scores[0][0][ids], dim=-1)
            partition = min((row * args.grid_size // max(height, 1)) // (args.grid_size // args.partitions), args.partitions - 1)
            true_count = counts[partition]
            if 0 <= true_count < len(digit_probs):
                row_probabilities[partition] = max(row_probabilities[partition], float(digit_probs[true_count].item()))

    return {
        "image": os.path.basename(image_path),
        "rows_num_objects": counts,
        "rows_probability": row_probabilities,
        "layer_range": [args.start_layer, args.end_layer],
    }


def main():
    parser = argparse.ArgumentParser(description="CountScope partition analysis for structured visual counting.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data_root", required=True, help="Root containing count folders with images and data.csv.")
    parser.add_argument("--target_img", required=True, help="Blank target image.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--object_counts", type=int, nargs="+", default=[10, 12, 14, 16, 18, 20])
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--grid_size", type=int, default=12)
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=27)
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(args.device).eval()
    tokenizer = processor.tokenizer
    os.makedirs(args.out_dir, exist_ok=True)

    for count in args.object_counts:
        count_dir = os.path.join(args.data_root, str(count))
        csv_path = os.path.join(count_dir, "data.csv")
        if not os.path.exists(csv_path):
            print(f"[SKIP] missing {csv_path}")
            continue

        rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for item in csv.DictReader(f):
                image_path = os.path.join(count_dir, item["image_id"])
                if not os.path.exists(image_path):
                    continue
                result = run_image(
                    processor,
                    model,
                    tokenizer,
                    image_path,
                    args.target_img,
                    parse_positions(item["positions"]),
                    args,
                )
                if result is not None:
                    rows.append(result)

        out_path = os.path.join(args.out_dir, f"output_{os.path.basename(args.data_root)}_{count}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
