#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CountScope: Activation Transfer & Probability Evaluation
--------------------------------------------------------
This script performs activation patching by transferring hidden states from a
source image to a target image to evaluate the model's causal interpretability.

Calculates:
- p_clean: Probability of the digit before patching.
- p_corrupted: Probability of the digit after patching.
- score: (p_cor_est - p_clean_est) + (p_clean_tgt - p_cor_tgt)
"""

import os
import csv
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from typing import Dict, List, Tuple
from contextlib import contextmanager
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# ============================ CONSTANTS ============================

PAD_TOKEN = "<|image_pad|>"

QUESTION_TEMPLATES = {
    "circle":   "How many circles exist in the image? Answer with a single integer only.",
    "square":   "How many squares exist in the image? Answer with a single integer only.",
    "triangle": "How many triangles exist in the image? Answer with a single integer only.",
    "pentagon": "How many pentagons exist in the image? Answer with a single integer only.",
    "hexagon":  "How many hexagons exist in the image? Answer with a single integer only.",
}

# ============================ UTILS & MODEL ============================

def find_decoder_blocks(model):
    """Locate the decoder layers within the transformer architecture."""
    for _, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) > 0 and hasattr(m[0], "self_attn"):
            return m
    raise RuntimeError("Could not find decoder blocks in the model.")

@contextmanager
def patch_hidden_states(model, mapping: Dict[int, Dict[int, torch.Tensor]]):
    """
    Hook-based activation patching.
    Injects source vectors into the target model's forward pass.
    """
    blocks = find_decoder_blocks(model)
    handles = []

    def create_hook(layer_vecs):
        def hook(_, inputs):
            # inputs[0] is the hidden_states tensor: (batch, seq_len, hidden_dim)
            x = inputs[0].clone()
            for pos, rep in layer_vecs.items():
                if pos < x.size(1):
                    rep = rep.to(x.device, dtype=x.dtype)
                    # Norm-preserving rescale to maintain numerical stability
                    scale = x[:, pos, :].norm(dim=-1, keepdim=True) / (rep.norm(dim=-1, keepdim=True) + 1e-6)
                    x[:, pos, :] = rep * scale
            return (x,) + tuple(inputs[1:])
        return hook

    for layer_idx, vecs in mapping.items():
        handles.append(blocks[layer_idx].register_forward_pre_hook(create_hook(vecs)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()

def find_pad_positions(processor, batch) -> List[int]:
    """Identify indices of image pad tokens in the sequence."""
    tokens = processor.tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())
    return [i for i, t in enumerate(tokens) if t == PAD_TOKEN]

def group_patch_tokens(pads: List[int], num_objects: int) -> List[List[int]]:
    """Divide padding tokens into chunks corresponding to visual objects."""
    if not pads or num_objects <= 0:
        return [[] for _ in range(num_objects)]
    per_chunk = len(pads) // num_objects
    groups = []
    for i in range(num_objects):
        start = i * per_chunk
        end = (i + 1) * per_chunk if i < num_objects - 1 else len(pads)
        groups.append(pads[start:end])
    return groups

# ============================ PROMPT ENGINE ============================

def build_batch(processor, img_path, question, mode, device):
    """Construct the multimodal input batch based on the selected prompt mode."""
    img = Image.open(img_path).convert("RGB")

    if mode == "system":
        msgs = [
            {"role": "system", "content": "You are a precise vision assistant. The task is counting. Return ONLY a single integer."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        ]
    elif mode == "system_all":
        msgs = [
            {"role": "system", "content": f"You are a precise vision assistant. Counting task: {question} Return ONLY a single integer."},
            {"role": "user", "content": [{"type": "image"}]}
        ]
    else:  # "user" mode
        msgs = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
        ]

    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[img], padding=True, return_tensors="pt")

    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

# ============================ PROBABILITY CALCULATION ============================

def decode_number(out, tokenizer, start_idx):
    """Extract digits from the generated token sequence."""
    seq = out.sequences[0][start_idx:]
    text = tokenizer.decode(seq, skip_special_tokens=True)
    return "".join(c for c in text if c.isdigit())

def get_prob_of_number(target_num, out, tokenizer):
    """Calculate the probability of a specific number being generated."""
    if target_num is None or not hasattr(out, 'scores') or not out.scores:
        return 0.0

    s_num = str(target_num)
    # Check both "N" and " N" to handle various tokenizations
    candidates = [
        tokenizer.encode(s_num, add_special_tokens=False),
        tokenizer.encode(" " + s_num, add_special_tokens=False)
    ]

    max_prob = 0.0
    for cand in candidates:
        if not cand or len(cand) > len(out.scores):
            continue

        prob = 1.0
        for i, tid in enumerate(cand):
            step_logits = out.scores[i][0]
            step_probs = F.softmax(step_logits, dim=-1)
            prob *= step_probs[tid].item()

        max_prob = max(max_prob, prob)
    return max_prob

# ============================ MAIN EXECUTION ============================

def main():
    parser = argparse.ArgumentParser(description="CountScope Activation Transfer")
    # Path Arguments
    parser.add_argument("--root", required=True, help="Data directory containing images and annotations.csv")
    parser.add_argument("--model_id", required=True, help="HuggingFace model ID")
    parser.add_argument("--out_dir", default=None, help="Directory to save results")

    # Logic Arguments
    parser.add_argument("--shape", required=True, choices=list(QUESTION_TEMPLATES.keys()))
    parser.add_argument("--prompt_mode", default="system", choices=["system", "user", "system_all"])
    parser.add_argument("--mapping_mode", required=True, choices=["last2last", "last2first"])
    parser.add_argument("--k", type=int, default=1, help="Number of objects to patch")

    # Hyperparameters
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=27)
    parser.add_argument("--max_new_tokens", type=int, default=3)
    parser.add_argument("--do_sample", action="store_true", help="Use sampling instead of greedy decoding")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = args.out_dir or args.root
    os.makedirs(out_path, exist_ok=True)

    # 1. Load Model
    print(f"[1/4] Loading model: {args.model_id}")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer = processor.tokenizer
    question = QUESTION_TEMPLATES[args.shape]

    # 2. Load Data
    csv_input = os.path.join(args.root, "annotations.csv")
    with open(csv_input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    csv_output = os.path.join(out_path, f"transfer_{args.shape}_{args.mapping_mode}_k{args.k}.csv")

    # 3. Process Pairs
    print(f"[2/4] Starting transfer experiment. Saving to: {csv_output}")
    with open(csv_output, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "src_cnt", "tgt_cnt", "k", "mode", "estimate", "gen_num",
            "p_clean_est", "p_cor_est", "p_clean_tgt", "p_cor_tgt", "score"
        ])

        for srow in rows:
            s_cnt = int(srow["object_count"])
            # Each object is assumed to consist of 2 visual 'chunks' in this 1D mapping
            s_total_chunks = s_cnt * 2
            need_chunks = args.k * 2

            if s_total_chunks < need_chunks: continue

            # Extract Source Activations
            sb = build_batch(processor, os.path.join(args.root, srow["path"]), question, args.prompt_mode, device)
            pads = find_pad_positions(processor, sb)
            s_groups = group_patch_tokens(pads, s_total_chunks)
            s_tokens = [t for g in s_groups[-need_chunks:] for t in g]

            with torch.no_grad():
                out_src = model(**sb, output_hidden_states=True, return_dict=True)

            # Cache source vectors for the specific layer range
            h_states = out_src.hidden_states
            blocks = find_decoder_blocks(model)
            offset = len(h_states) - len(blocks)

            src_cache = {
                li: {pos: h_states[li+offset][0, pos].detach().cpu() for pos in s_tokens}
                for li in range(args.start_layer, args.end_layer + 1)
            }

            for trow in rows:
                if trow["path"] == srow["path"]: continue
                t_cnt = int(trow["object_count"])
                t_total_chunks = t_cnt * 2
                if t_total_chunks < need_chunks: continue

                # Determine the 'expected' patched answer
                if args.mapping_mode == "last2last":
                    estimate = max(s_cnt, t_cnt - args.k)
                else: # last2first
                    estimate = s_cnt + t_cnt - args.k

                if estimate >= 10: continue

                tb = build_batch(processor, os.path.join(args.root, trow["path"]), question, args.prompt_mode, device)
                t_pads = find_pad_positions(processor, tb)
                t_groups = group_patch_tokens(t_pads, t_total_chunks)

                t_tokens = [t for g in t_groups[-need_chunks:] for t in g] if args.mapping_mode == "last2last" \
                           else [t for g in t_groups[:need_chunks] for t in g]

                # Run CLEAN target
                with torch.no_grad():
                    clean_out = model.generate(**tb, max_new_tokens=args.max_new_tokens, output_scores=True, return_dict_in_generate=True, do_sample=args.do_sample)

                p_clean_est = get_prob_of_number(estimate, clean_out, tokenizer)
                p_clean_tgt = get_prob_of_number(t_cnt, clean_out, tokenizer)

                # Run PATCHED target
                mapping = {
                    li: {tp: src_cache[li][sp] for sp, tp in zip(s_tokens, t_tokens)}
                    for li in src_cache
                }

                with torch.no_grad():
                    with patch_hidden_states(model, mapping):
                        cor_out = model.generate(**tb, max_new_tokens=args.max_new_tokens, output_scores=True, return_dict_in_generate=True, do_sample=args.do_sample)

                gen_num = decode_number(cor_out, tokenizer, tb["input_ids"].shape[1])
                p_cor_est = get_prob_of_number(estimate, cor_out, tokenizer)
                p_cor_tgt = get_prob_of_number(t_cnt, cor_out, tokenizer)

                # Final Score Calculation
                score = (p_cor_est - p_clean_est) + (p_clean_tgt - p_cor_tgt)

                writer.writerow([
                    s_cnt, t_cnt, args.k, args.mapping_mode, estimate, gen_num,
                    f"{p_clean_est:.6f}", f"{p_cor_est:.6f}", f"{p_clean_tgt:.6f}", f"{p_cor_tgt:.6f}", f"{score:.6f}"
                ])

    print(f"✅ Experiment finished. Results saved to {csv_output}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
