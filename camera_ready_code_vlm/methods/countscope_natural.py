#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CountScope Natural — Object-wise Activation Patching
====================================================
This script performs object-level activation patching for visual counting
using multimodal LLMs (e.g., Qwen2.5-VL) on natural images (like MS-COCO).
"""

import os
import csv
import ast
import argparse
from typing import List, Dict, Tuple
from contextlib import contextmanager

import torch
import torch.nn as nn
import pandas as pd
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ========================== PROMPT BUILDING ========================= #

def build_counting_prompts(object_name: str) -> Tuple[str, str]:
    """Build identical system and user prompts for both source and target images."""
    system = (
        "You are a vision-language assistant. "
        "The task is counting objects in images. "
        "Return ONLY a single digit (0-9). "
        "No words, no punctuation."
    )
    user = (
        f"How many {object_name.replace('_', ' ')} are in the image? "
        "Just answer in one digit."
    )
    return system, user


def prepare_inputs(processor, image: Image.Image, object_name: str, device: str):
    """Prepare multimodal inputs (image + text) and map them to the correct device."""
    system, user = build_counting_prompts(object_name)

    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user},
            ],
        },
    ]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    batch = processor(images=[image], text=[prompt], return_tensors="pt", padding=True)
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


# ======================= VISION TOKEN UTILS ========================= #

def find_vision_tokens(processor, batch) -> List[int]:
    """Locate vision token positions between <|vision_start|> and <|vision_end|>."""
    ids = batch["input_ids"][0].tolist()
    toks = processor.tokenizer.convert_ids_to_tokens(ids)

    vis = []
    i = 0
    while i < len(toks):
        if toks[i] == "<|vision_start|>":
            j = i + 1
            while j < len(toks) and toks[j] != "<|vision_end|>":
                vis.append(j)
                j += 1
            i = j
        i += 1
    return vis


# ======================= MODEL INTERNALS ============================ #

def get_blocks(model):
    """Safely locate the transformer layers in the model architecture."""
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model"):
            lm = m.language_model
            if hasattr(lm, "model") and hasattr(lm.model, "layers"):
                return lm.model.layers
        if hasattr(m, "layers"):
            return m.layers

    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList):
            if len(module) > 0 and hasattr(module[0], "self_attn"):
                return module

    raise RuntimeError("Cannot locate transformer blocks. Inspect model structure.")


@torch.no_grad()
def collect_src_hidden_states(model, batch, vis_positions) -> Dict[int, Dict[int, torch.Tensor]]:
    """Cache hidden states for all vision tokens at each layer during the forward pass."""
    out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states

    cache = {}
    for i in range(1, len(hs)):
        layer_cache = {}
        h = hs[i][0]  # Shape: [seq_len, hidden_dim]
        for pos in vis_positions:
            layer_cache[pos] = h[pos].detach()
        cache[i - 1] = layer_cache
    return cache


@contextmanager
def patch_layers(model, layer_cache, patch_positions, start_layer: int, end_layer: int):
    """Patch activations at the input of each transformer layer in the range $[L_s, L_e]$."""
    blocks = get_blocks(model)
    handles = []

    def make_hook(layer_idx):
        src = layer_cache[layer_idx]

        def hook(_, inputs):
            x = inputs[0].clone()
            for p in patch_positions:
                if p in src:
                    rep = src[p].to(x.device, x.dtype)
                    # Norm-preserving rescale for stability
                    scale = x[:, p].norm(dim=-1, keepdim=True) / (rep.norm(dim=-1, keepdim=True) + 1e-6)
                    x[:, p] = rep * scale
            return (x,) + inputs[1:]

        return hook

    limit = min(end_layer + 1, len(blocks))
    for li in range(start_layer, limit):
        handles.append(blocks[li].register_forward_pre_hook(make_hook(li)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ======================= PATCH MAPPING ============================== #

def patch_id_to_token_pos(patch_ids_1b: List[int], vis_positions: List[int]) -> List[int]:
    """Convert $1$-based patch IDs to $0$-based sequence token positions."""
    token_pos = []
    for pid in patch_ids_1b:
        idx = pid - 1
        if 0 <= idx < len(vis_positions):
            token_pos.append(vis_positions[idx])
    return sorted(set(token_pos))


def digit_ids(tokenizer) -> List[int]:
    """Get token IDs for digits $0-9$."""
    return [tokenizer.encode(str(i), add_special_tokens=False)[-1] for i in range(10)]


# ======================= CORE PER IMAGE ============================= #

@torch.no_grad()
def process_image(processor, model, tokenizer, img_path: str, category: str, patch_lists: List[List[int]], out_csv: str, args):
    """Patch objects one by one based on bounding boxes and save probability distributions."""

    if not os.path.exists(img_path):
        print(f"[WARN] Image not found: {img_path}")
        return

    src_img = Image.open(img_path).convert("RGB")
    tgt_img = Image.open(args.blank_img).convert("RGB").resize((args.tgt_size, args.tgt_size))

    src_batch = prepare_inputs(processor, src_img, category, args.device)
    tgt_batch = prepare_inputs(processor, tgt_img, category, args.device)

    vis_positions = find_vision_tokens(processor, src_batch)
    layer_cache = collect_src_hidden_states(model, src_batch, vis_positions)
    dig_ids = digit_ids(tokenizer)

    # Calculate mean patch ID to order objects from top-left to bottom-right
    objs = []
    for i, plist in enumerate(patch_lists):
        if len(plist) == 0:
            continue
        mean_pid = sum(plist) / len(plist)
        objs.append((mean_pid, i + 1, plist)) # (mean_pid, original_obj_id, patch_list)

    objs.sort(key=lambda x: x[0])

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["image", "obj_rank", "obj_id", "mean_patch", "pred", "prob"] + [f"p{i}" for i in range(10)]
        w.writerow(header)

        for rank, (mean_pid, obj_id, plist) in enumerate(objs, start=1):
            patch_pos = patch_id_to_token_pos(plist, vis_positions)

            # Generate with patched activations injected
            with patch_layers(model, layer_cache, patch_pos, args.start_layer, args.end_layer):
                out = model.generate(
                    **tgt_batch,
                    max_new_tokens=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            # Calculate probabilities
            logits = out.scores[0][0]
            probs = torch.softmax(logits, dim=-1)

            # Extract probabilities for digits $0-9$
            P = [float(probs[tid].item()) for tid in dig_ids]

            pred_digit = max(range(10), key=lambda x: P[x])
            max_prob = P[pred_digit]

            row_data = [
                os.path.basename(img_path),
                rank,
                obj_id,
                f"{mean_pid:.2f}",
                pred_digit,
                f"{max_prob:.6f}"
            ] + [f"{p:.6f}" for p in P]

            w.writerow(row_data)


# ======================= MAIN SCRIPT ================================ #

def main():
    parser = argparse.ArgumentParser(description="CountScope Natural Object-wise Patching")

    # Paths
    parser.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--data_root", type=str, required=True, help="Directory containing correct dataset")
    parser.add_argument("--out_root", type=str, required=True, help="Output directory for CSVs")
    parser.add_argument("--blank_img", type=str, required=True, help="Path to the blank target image")

    # Image Settings
    parser.add_argument("--tgt_size", type=int, default=448, help="Target image resize dimension")
    parser.add_argument("--patch_size", type=int, default=28, help="Vision patch pixel size")

    # Patching Hyperparameters
    parser.add_argument("--start_layer", type=int, default=0, help="Start layer for patching")
    parser.add_argument("--end_layer", type=int, default=27, help="End layer for patching")

    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32

    if not os.path.exists(args.blank_img):
        raise FileNotFoundError(f"Blank image not found at: {args.blank_img}")

    print(f"Loading Model {args.model_id} on {args.device}...")
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=dtype, trust_remote_code=True
    ).to(args.device).eval()
    tokenizer = processor.tokenizer

    # Traverse dataset folders
    count_dirs = [d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d))]

    for count_str in count_dirs:
        count_path = os.path.join(args.data_root, count_str)
        category_dirs = [d for d in os.listdir(count_path) if os.path.isdir(os.path.join(count_path, d))]

        for category in category_dirs:
            category_path = os.path.join(count_path, category)
            patch_csv_path = os.path.join(category_path, "patch.csv")

            if not os.path.exists(patch_csv_path):
                continue

            print(f"Processing: {count_str} / {category}")
            df = pd.read_csv(patch_csv_path)

            out_dir = os.path.join(args.out_root, "csv", count_str, category)

            for _, row in df.iterrows():
                img_path = row.get('image_path')
                patch_lists_str = row.get('object_patches', '[]')

                try:
                    patch_lists = ast.literal_eval(patch_lists_str)
                except Exception:
                    continue

                if not patch_lists or not img_path:
                    continue

                img_basename = os.path.splitext(os.path.basename(img_path))[0]
                out_csv = os.path.join(out_dir, f"{img_basename}_objpatch.csv")

                process_image(processor, model, tokenizer, img_path, category, patch_lists, out_csv, args)

    print("=" * 50)
    print(f"✅ All Object-level Patching completed! Results saved to: {args.out_root}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
