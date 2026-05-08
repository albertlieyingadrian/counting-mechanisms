"""
CountScope Online — Activation Patching for Visual Counting
-----------------------------------------------------------
"""

import os
import csv
import re
import argparse
from typing import List, Dict, Tuple
from contextlib import contextmanager

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# Determine optimal device and dtype
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# ========================= Helper Functions ========================= #

def natkey(s):
    """Natural sort key for ordering filenames (e.g., img_2 before img_10)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def load_patch_list(csv_path: str) -> Dict[str, List[int]]:
    """
    Load patch list CSV and build a dictionary {image_name: [patch_indices]}.
    Automatically detects the column name for patch indices.
    """
    patch_map = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = [h.strip().lower() for h in reader.fieldnames]

        # Detect patch column automatically
        patch_col = None
        for key in ["patch_list", "patch_positions", "patches"]:
            if key in headers:
                patch_col = key
                break

        if patch_col is None:
            raise KeyError(
                f"Cannot find patch column in CSV: {csv_path}\n"
                f"Expected one of ['patch_list', 'patch_positions', 'patches']\n"
                f"Found headers: {headers}"
            )

        for row in reader:
            # Normalize header names (case-insensitive)
            row = {k.strip().lower(): v for k, v in row.items()}
            img_name = row.get("image_name") or row.get("filename")
            patch_str = row[patch_col].strip("[] ")

            # Convert to 0-based indexing
            patches_1b = [int(x.strip()) for x in patch_str.split(",") if x.strip().isdigit()]
            patches_0b = sorted([p - 1 for p in patches_1b])

            if img_name:
                patch_map[img_name] = patches_0b

    print(f"[INFO] Loaded {len(patch_map)} patch entries from {os.path.basename(csv_path)}")
    return patch_map


# ========================= Token Utilities ========================== #

def prepare_inputs(processor, question, img_path, device):
    """Prepare the multimodal input (image + text) for the model."""
    img = Image.open(img_path).convert("RGB")
    messages = [
        {"role": "system",
         "content": "You are a precise vision assistant. The task is counting. "
                    "Return ONLY a single integer (ASCII digits). No words or punctuation."},
        {"role": "user",
         "content": [{"type": "image"}, {"type": "text", "text": question}]}
    ]
    txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(images=[img], text=[txt], return_tensors="pt", padding=True)

    # Move tensors to the target device
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch


def find_vision_tokens(processor, batch) -> List[int]:
    """Locate positions of vision tokens between <|vision_start|> and <|vision_end|>."""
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


def infer_grid(n_tokens: int) -> Tuple[int, int]:
    """Infer grid dimensions ($H \times W$) from token count."""
    if n_tokens <= 0:
        return (0, 0)
    best = (1, n_tokens)
    gap = n_tokens
    for h in range(1, int(n_tokens ** 0.5) + 1):
        if n_tokens % h == 0:
            w = n_tokens // h
            g = abs(h - w)
            if g < gap:
                best = (h, w)
                gap = g
    return best


# ========================== Model Utilities ========================= #

def get_blocks(model):
    """Locate the main transformer layer stack of the model."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) >= 20:
            if hasattr(module[0], "self_attn"):
                return module
    raise RuntimeError("Could not locate decoder blocks.")

@torch.no_grad()
def collect_src_H(model, batch, vis) -> Dict[int, Dict[int, torch.Tensor]]:
    """Collect hidden states for all vision tokens at each layer input."""
    out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states
    result = {}
    for i in range(1, len(hs)):
        layer_dict = {}
        h = hs[i][0]
        for pos in vis:
            if pos < h.size(0):
                layer_dict[pos] = h[pos].detach()
        result[i - 1] = layer_dict
    return result

@contextmanager
def patch_layers(model, layerH, patch_positions, Ls, Le):
    """Inject cached activations into the model at specific layers [Ls, Le]."""
    blocks = get_blocks(model)
    Le = min(Le, len(blocks) - 1)
    handles = []

    def make_hook(li):
        src = layerH.get(li, {})
        def hook(_, inputs):
            x = inputs[0].clone()
            for pos in patch_positions:
                rep = src.get(pos, None)
                if rep is None or pos >= x.size(1):
                    continue
                rep = rep.to(x.device, x.dtype)
                orig = x[:, pos, :]

                # Rescale to match original norm
                scale = orig.norm(dim=-1, keepdim=True) / (rep.norm(dim=-1, keepdim=True) + 1e-6)
                x[:, pos, :] = rep * scale
            return (x,) + inputs[1:]
        return hook

    for li in range(Ls, Le + 1):
        handles.append(blocks[li].register_forward_pre_hook(make_hook(li)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ========================= Digit Utilities =========================== #

def digit_ids(tok) -> List[int]:
    """Return token IDs for digits 0–9."""
    return [tok.encode(str(i), add_special_tokens=False)[-1] for i in range(10)]

def decode_digit(tok, tid: int) -> int:
    """Convert token ID back to integer digit."""
    try:
        s = tok.decode([tid], skip_special_tokens=True)
    except Exception:
        return -1
    m = re.search(r"(\d)", s)
    return int(m.group(1)) if m else -1

def save_patch_visualization(img_path: str, r_start: int, c_start: int, out_path: str, args):
    """Draw a window rectangle on the source image to visualize the patched area."""
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    x0 = c_start * args.patch_size
    y0 = r_start * args.patch_size
    x1 = x0 + args.win_w * args.patch_size
    y1 = y0 + args.win_h * args.patch_size
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline="red", width=3)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, "PNG")


# ========================== Core Function =========================== #

@torch.no_grad()
def run_one(processor, model, tok, src_img, img_name, obj_centers_0b, out_dir, vis_dir, args):
    """Perform activation patching on specific windows and save per-object results."""
    srcB = prepare_inputs(processor, args.question, src_img, DEVICE)
    tgtB = prepare_inputs(processor, args.question, args.tgt_img, DEVICE)

    vis = find_vision_tokens(processor, srcB)
    if not vis:
        print(f"[WARN] No vision tokens found for {img_name}")
        return

    H, W = infer_grid(len(vis))
    if H != args.grid_size or W != args.grid_size:
        print(f"[WARN] Vision grid mismatch (${H} \times {W}$), expected ${args.grid_size} \times {args.grid_size}$")
        return

    layerH = collect_src_H(model, srcB, vis)
    blocks = get_blocks(model)
    Le = min(args.layer_end, len(blocks) - 1)

    base = os.path.splitext(img_name)[0]
    csv_out = os.path.join(out_dir, f"{base}_obj_patch_L{args.layer_start}-L{Le}.csv")
    dig_ids = digit_ids(tok)

    print(f"   Patching {img_name} -> {csv_out}")

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_name", "obj_id", "center_patch", "r", "c",
                    "pred_digit", "pred_prob"] + [f"P{i}" for i in range(10)])

        for obj_id, center_idx in enumerate(obj_centers_0b, start=1):
            r_center = center_idx // args.grid_size
            c_center = center_idx % args.grid_size
            r_start, c_start = r_center - (args.win_h // 2), c_center - (args.win_w // 2)

            # Boundary check
            if r_start < 0 or c_start < 0 or r_start + args.win_h > args.grid_size or c_start + args.win_w > args.grid_size:
                print(f"   [SKIP] Object {obj_id}: window near edge")
                continue

            # Collect window patch positions
            patch_positions = [
                vis[(r_start + dr) * W + (c_start + dc)]
                for dr in range(args.win_h) for dc in range(args.win_w)
                if (r_start + dr) * W + (c_start + dc) < len(vis)
            ]

            expected_tokens = args.win_h * args.win_w
            if len(patch_positions) != expected_tokens:
                print(f"   [WARN] Object {obj_id}: expected {expected_tokens} tokens, got {len(patch_positions)}")
                continue

            # Visualize the patch window
            vis_patch_path = os.path.join(vis_dir, f"{base}_obj{obj_id:02d}_patch.png")
            save_patch_visualization(src_img, r_start, c_start, vis_patch_path, args)

            # Apply patching intervention
            with patch_layers(model, layerH, patch_positions, args.layer_start, Le):
                out = model.generate(
                    **tgtB,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True
                )

            # Extract probabilities
            P = [0.0] * 10
            pred = -1
            prob = 0.0
            if out.scores:
                step0 = torch.softmax(out.scores[0], dim=-1)[0]
                for i in range(10):
                    P[i] = float(step0[dig_ids[i]].item())
                tid = int(out.sequences[0, -1].item())
                pred = decode_digit(tok, tid)
                if 0 <= pred <= 9:
                    prob = P[pred]

            w.writerow([base, obj_id, center_idx + 1, r_center, c_center,
                        pred, f"{prob:.6f}"] + [f"{x:.6f}" for x in P])


# =============================== Main =============================== #

def main():
    parser = argparse.ArgumentParser(description="CountScope Online Activation Patching")

    # Data Paths
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file with patch list.")
    parser.add_argument("--data_root", type=str, required=True, help="Directory containing source images.")
    parser.add_argument("--out_root", type=str, required=True, help="Output directory for CSVs and visualizations.")
    parser.add_argument("--tgt_img", type=str, default="blank_336.png", help="Path to the blank target image.")

    # Model Config
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="HuggingFace model ID or local path.")
    parser.add_argument("--question", type=str, default="How many circles exist in the image? Answer with a single integer only.", help="Prompt question.")
    parser.add_argument("--max_new_tokens", type=int, default=1, help="Max tokens to generate.")

    # Grid & Patching Config
    parser.add_argument("--grid_size", type=int, default=12, help="Expected vision grid size (H=W).")
    parser.add_argument("--patch_size", type=int, default=28, help="Pixel size of each patch (for visualization).")
    parser.add_argument("--win_h", type=int, default=3, help="Height of the patching window in patches.")
    parser.add_argument("--win_w", type=int, default=3, help="Width of the patching window in patches.")

    # Intervention Layers
    parser.add_argument("--layer_start", type=int, default=0, help="Starting layer index for patching ($L_s$).")
    parser.add_argument("--layer_end", type=int, default=27, help="Ending layer index for patching ($L_e$).")

    args = parser.parse_args()

    print(f"[INFO] Loading model: {args.model_id} on {DEVICE}")
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, dtype=DTYPE, device_map=None, trust_remote_code=True
    ).to(DEVICE).eval()
    tok = processor.tokenizer

    patch_map = load_patch_list(args.csv_path)

    out_dir = os.path.join(args.out_root, "csv")
    vis_dir = os.path.join(args.out_root, "vis_patches")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    img_files = [f for f in os.listdir(args.data_root) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    img_files = [f for f in img_files if f.startswith("img_")]
    img_files = sorted(img_files, key=natkey)

    for img_fn in img_files:
        src_img = os.path.join(args.data_root, img_fn)
        if img_fn not in patch_map:
            print(f"   [SKIP] {img_fn} -> no patch list entry")
            continue
        print(f" -> Processing {img_fn}")
        run_one(processor, model, tok, src_img, img_fn, patch_map[img_fn], out_dir, vis_dir, args)

    print("\n✅ Done!")
    print(f"CSV outputs saved to: {out_dir}")
    print(f"Patch visualizations saved to: {vis_dir}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
