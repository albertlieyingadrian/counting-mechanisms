#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CountScope Offline — Layer-Window Sliding Activation Patching
--------------------------------------------------------------
This script performs offline activation patching by sliding an
activation window (e.g., $3 \times 3$) across the entire visual grid.
"""

import os
import csv
import argparse
import re
from typing import List, Tuple, Dict

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# ========================== SIMPLE KV CACHE ====================== #

class SimpleKVCache:
    """A lightweight KV cache representation to manipulate offline states."""
    def __init__(self, key: List[torch.Tensor], val: List[torch.Tensor]):
        self.key_cache = key
        self.value_cache = val

    def layers(self) -> int:
        return len(self.key_cache)

    def get_seq_length(self) -> int:
        return self.key_cache[0].shape[2]


def to_simple_cache(pkv) -> SimpleKVCache:
    """Convert HuggingFace dynamic cache to our simple format."""
    if hasattr(pkv, "to_legacy_cache"):
        legacy = pkv.to_legacy_cache()
        return SimpleKVCache([k for k, v in legacy], [v for k, v in legacy])
    if hasattr(pkv, "key_cache"):
        return SimpleKVCache(pkv.key_cache, pkv.value_cache)
    return None


def to_dynamic(sc: SimpleKVCache):
    """Convert SimpleKVCache back to HuggingFace DynamicCache."""
    from transformers.cache_utils import DynamicCache
    legacy = [(sc.key_cache[i], sc.value_cache[i]) for i in range(sc.layers())]
    return DynamicCache.from_legacy_cache(legacy)


@torch.no_grad()
def sanitize(sc: SimpleKVCache):
    """Ensure all layers in the cache have the exact same sequence length."""
    for i in range(sc.layers()):
        K, V = sc.key_cache[i], sc.value_cache[i]
        S = min(K.shape[2], V.shape[2])
        sc.key_cache[i] = K[:, :, :S, :]
        sc.value_cache[i] = V[:, :, :S, :]

# ========================== MODEL HELPERS ======================== #

def build_batch(proc, img_path: str, text: str, device: str):
    """Build multimodal input batch (image + text)."""
    img = Image.open(img_path).convert("RGB")
    msg = [
        {"role": "system", "content": "You are a precise vision assistant. Count accurately."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    ]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    txt += "Answer:"

    batch = proc(text=[txt], images=[img], padding=True, return_tensors="pt")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch


@torch.no_grad()
def prefill(model, batch):
    """Run the prefill stage and return the KV cache."""
    out = model(**batch, use_cache=True, return_dict=True)
    return to_simple_cache(out.past_key_values)


@torch.no_grad()
def step(model, ids, cache, device):
    """Perform a single decoding step."""
    cur = cache.get_seq_length()
    attn = torch.ones((1, cur + 1), dtype=torch.long, device=device)
    pos = torch.arange(cur, cur + 1, device=device)
    out = model(
        input_ids=ids,
        attention_mask=attn,
        past_key_values=cache,
        cache_position=pos,
        use_cache=True,
        return_dict=True
    )
    return out.logits[:, -1, :], out.past_key_values


@torch.no_grad()
def decode_next2(model, cache, last_token: int, device: str):
    """Generate two next tokens and return their logits."""
    ids = []
    logits = []
    x = torch.tensor([[last_token]], dtype=torch.long, device=device)
    for _ in range(2):
        lo, cache = step(model, x, cache, device)
        logits.append(lo.detach().float().cpu()[0])
        nxt = torch.argmax(lo, dim=-1).item()
        ids.append(nxt)
        x = torch.tensor([[nxt]], device=device)
    return ids, logits

# ========================== UTILITIES ============================ #

def digit_ids(tok) -> List[int]:
    """Return token IDs for digits 0-9."""
    return [tok.encode(str(i), add_special_tokens=False)[-1] for i in range(10)]

def parse_digit(tok, tid: int) -> int:
    """Extract integer digit from token ID."""
    try:
        s = tok.decode([tid])
    except Exception:
        s = tok.convert_ids_to_tokens([tid])[0]
    m = re.search(r"(\d)", s)
    return int(m.group(1)) if m else -1

def get_vision_indices(proc, batch) -> List[int]:
    """Find token indices that belong to the vision section."""
    toks = proc.tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())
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

def infer_hw(n: int) -> Tuple[int, int]:
    """Infer $H \times W$ from the number of vision tokens."""
    best = (1, n)
    gap = n
    for h in range(1, int(n**0.5) + 1):
        if n % h == 0:
            w = n // h
            if abs(h - w) < gap:
                best = (h, w)
                gap = abs(h - w)
    return best

@torch.no_grad()
def splice_window(dst: SimpleKVCache, src: SimpleKVCache, idxs: torch.Tensor, Ls: int, Le: int):
    """Replace target KV entries with source KV entries in the specified layer range $[L_s, L_e]$."""
    Lmax = min(dst.layers(), src.layers())
    if Ls >= Lmax:
        return
    Le = min(Le, Lmax - 1)

    for li in range(Ls, Le + 1):
        Kd, Vd = dst.key_cache[li], dst.value_cache[li]
        Ks, Vs = src.key_cache[li], src.value_cache[li]

        S = min(Kd.shape[2], Ks.shape[2])
        safe_idxs = idxs.clamp(0, S - 1)

        Kd[:, :, safe_idxs, :] = Ks[:, :, safe_idxs, :].to(Kd.dtype)
        Vd[:, :, safe_idxs, :] = Vs[:, :, safe_idxs, :].to(Vd.dtype)

# ========================== VISUALIZATION ======================== #

def draw_window_box(img_path: str, r: int, c: int, H: int, W: int, idx: int, out_dir: str, args):
    """Draw a red window box centered on $(r, c)$ based on window configuration."""
    os.makedirs(out_dir, exist_ok=True)
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    rad = args.win_size // 2
    x0 = (c - rad) * args.patch_size
    y0 = (r - rad) * args.patch_size
    x1 = (c + rad + 1) * args.patch_size
    y1 = (r + rad + 1) * args.patch_size

    draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
    img.save(os.path.join(out_dir, f"win_{idx:03d}.png"))

# ========================== MAIN IMAGE =========================== #

def run_image(proc, model, tok, img_path: str, tgt_path: str, outdir: str, layer_ranges: List[Tuple[int, int]], args):
    """Slide an activation patch window across the entire image grid."""
    print(f"[IMG] Processing: {os.path.basename(img_path)}")

    Bsrc = build_batch(proc, img_path, args.question, args.device)
    Btgt = build_batch(proc, tgt_path, args.question, args.device)

    Csrc = prefill(model, Bsrc)
    Ctgt = prefill(model, Btgt)
    sanitize(Csrc)
    sanitize(Ctgt)

    vis = get_vision_indices(proc, Bsrc)
    if not vis:
        print("   [WARN] No vision tokens found; skipping.")
        return

    H, W = infer_hw(len(vis))
    print(f"   [GRID] $H={H}$, $W={W}$")

    last_token = int(Btgt["input_ids"][0, -1])
    dids = digit_ids(tok)

    base = os.path.splitext(os.path.basename(img_path))[0]
    fout = os.path.join(outdir, f"{base}.csv")
    viz_dir = os.path.join(outdir, "viz", base)
    os.makedirs(outdir, exist_ok=True)

    rad = args.win_size // 2

    with open(fout, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["start_layer", "end_layer", "win_id", "r", "c",
                     "pred_digit", "pred_prob"] + [f"P{i}" for i in range(10)])

        win_id = 0
        # Iterate over all valid centers (excluding boundaries where window doesn't fit)
        for r_center in range(rad, H - rad):
            for c_center in range(rad, W - rad):
                win_id += 1
                draw_window_box(img_path, r_center, c_center, H, W, win_id, viz_dir, args)

                # Collect vision indices for the current window
                idxs = []
                for dr in range(-rad, rad + 1):
                    for dc in range(-rad, rad + 1):
                        rr, cc = r_center + dr, c_center + dc
                        if 0 <= rr < H and 0 <= cc < W:
                            k = rr * W + cc
                            if k < len(vis):
                                idxs.append(vis[k])

                idx_tensor = torch.tensor(idxs, device=args.device)

                # Evaluate for all defined layer ranges
                for (Ls, Le) in layer_ranges:
                    Cp = SimpleKVCache(
                        [k.clone() for k in Ctgt.key_cache],
                        [v.clone() for v in Ctgt.value_cache]
                    )

                    splice_window(Cp, Csrc, idx_tensor, Ls, Le)
                    dyn_cache = to_dynamic(Cp)

                    ids, logits = decode_next2(model, dyn_cache, last_token, args.device)
                    if len(logits) < 2:
                        continue

                    p = torch.softmax(logits[1], dim=-1)
                    dg = parse_digit(tok, ids[1])

                    P = [float(p[d].item()) for d in dids]
                    pd = P[dg] if 0 <= dg <= 9 else 0.0

                    wr.writerow([Ls, Le, win_id, r_center, c_center, dg, f"{pd:.6f}"] + [f"{x:.6f}" for x in P])

    print(f"   [OK] Saved: {fout}, {win_id} windows processed.")

# ========================== DRIVER =============================== #

def build_ranges(mode: str, max_layer: int) -> List[Tuple[int, int]]:
    """Generate the tuples for $[L_s, L_e]$ based on the selected mode."""
    if mode == "cumulative":
        return [(0, e) for e in range(max_layer + 1)]
    elif mode == "slide3":
        return [(s, s + 2) for s in range(max_layer - 1) if s + 2 <= max_layer]
    else:
        raise ValueError("Mode must be 'cumulative' or 'slide3'")


def main():
    parser = argparse.ArgumentParser(description="CountScope Offline Sliding Activation Patching")

    # Paths
    parser.add_argument("--data_root", type=str, required=True, help="Directory containing class folders of images.")
    parser.add_argument("--out_root", type=str, required=True, help="Output directory for CSVs and visualizations.")
    parser.add_argument("--tgt_img", type=str, required=True, help="Path to the blank target image.")

    # Model Config
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="HuggingFace model ID or local path.")
    parser.add_argument("--question", type=str, default="How many circles exist in the image? Answer with a single integer only.", help="Prompt question.")

    # Experiment Config
    parser.add_argument("--mode", choices=["cumulative", "slide3"], required=True, help="Layer patching mode.")
    parser.add_argument("--max_layer", type=int, default=27, help="Maximum layer index for the model.")
    parser.add_argument("--max_per_class", type=int, default=0, help="Max images to process per class folder (0 = all).")

    # Window Config
    parser.add_argument("--patch_size", type=int, default=28, help="Pixel size of each patch for visualization.")
    parser.add_argument("--win_size", type=int, default=3, help="Size of the sliding window (e.g., 3 for $3 \\times 3$). Must be odd.")

    args = parser.parse_args()

    # Device Setup
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32

    print(f"[LOAD] Loading model {args.model_id} on {args.device}...")
    proc = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, dtype=dtype, trust_remote_code=True
    ).to(args.device).eval()

    tok = proc.tokenizer
    ranges = build_ranges(args.mode, args.max_layer)
    print(f"[RANGES] {len(ranges)} ranges configured. Mode = {args.mode}")

    # Process Data Directories
    for folder in sorted(os.listdir(args.data_root)):
        class_dir = os.path.join(args.data_root, folder)
        if not os.path.isdir(class_dir):
            continue

        print(f"\n📂 Class Folder: {folder}")
        for sub, _, files in os.walk(class_dir):
            imgs = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if not imgs:
                continue

            imgs = sorted(imgs)
            if args.max_per_class > 0:
                imgs = imgs[:args.max_per_class]

            rel = os.path.relpath(sub, args.data_root)
            out_dir = os.path.join(args.out_root, rel)
            os.makedirs(out_dir, exist_ok=True)

            for fn in imgs:
                img_path = os.path.join(sub, fn)
                run_image(proc, model, tok, img_path, args.tgt_img, out_dir, ranges, args)

    print("\n✅ Done — Sliding offline patching with visualization complete ✅")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
