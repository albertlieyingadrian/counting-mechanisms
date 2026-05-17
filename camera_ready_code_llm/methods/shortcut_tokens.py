#!/usr/bin/env python3
"""Test separator-token shortcut effects in text counting prompts.

For each prompt, the script copies the first separator token representation to
later separator positions and measures how much the gold-count probability
changes. It supports monotypic lists and sampled polytypic fruit lists.
"""

import argparse
import csv
import itertools
import os
import random
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


Span = Tuple[int, int]


def parse_csv_list(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "transformer") and hasattr(model.transformer, "layers"):
        return model.transformer.layers
    raise RuntimeError("Could not locate transformer decoder layers.")


def spans_to_token_indices(offset_mapping, spans: List[Span]) -> List[int]:
    indices = []
    for idx, (tok_start, tok_end) in enumerate(offset_mapping):
        if tok_start == tok_end == 0:
            continue
        if any(max(tok_start, start) < min(tok_end, end) for start, end in spans):
            indices.append(idx)
    return indices


def build_monotypic_prompt(item: str, count: int) -> Tuple[str, List[Span]]:
    prefix = f"Question: How many {item}s are there in the following sentence?"
    suffix = "\nAnswer with just a number only. "
    parts = [" "]
    comma_spans = []
    cursor = 1
    for idx in range(count):
        parts.append(item)
        cursor += len(item)
        if idx != count - 1:
            parts.append(", ")
            comma_spans.append((cursor, cursor + 1))
            cursor += 2
    prompt = prefix + "".join(parts) + suffix
    return prompt, [(start + len(prefix), end + len(prefix)) for start, end in comma_spans]


def list_to_sentence(items: List[str]) -> str:
    if len(items) == 1:
        return " " + items[0]
    return " " + ", ".join(items[:-1]) + " and " + items[-1]


def build_polytypic_prompt(items: List[str]) -> Tuple[str, List[Span]]:
    sentence = list_to_sentence(items)
    prompt = (
        "Question: How many fruits are there in the following sentence?\n"
        f"{sentence}\n"
        "Answer with just a number only. "
    )
    sentence_start = prompt.index(sentence)
    separator_spans = []
    for idx, char in enumerate(sentence):
        if char == ",":
            separator_spans.append((sentence_start + idx, sentence_start + idx + 1))
    return prompt, separator_spans


@torch.no_grad()
def forward_hidden_states(model, input_ids, attention_mask):
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    return out.hidden_states


@contextmanager
def patch_layers_until(model, layer_to_pos2vec: Dict[int, Dict[int, torch.Tensor]], end_layer: int):
    handles = []
    blocks = decoder_layers(model)
    eps = 1e-6

    def make_hook(mapping: Dict[int, torch.Tensor]):
        def hook(_, inputs):
            hidden = inputs[0].clone()
            for pos, rep in mapping.items():
                if pos >= hidden.size(1):
                    continue
                rep = rep.to(hidden.device, hidden.dtype)
                scale = hidden[:, pos, :].norm(dim=-1, keepdim=True) / (
                    rep.norm(dim=-1, keepdim=True) + eps
                )
                hidden[:, pos, :] = rep * scale
            return (hidden,) + tuple(inputs[1:])
        return hook

    for layer_idx in range(min(end_layer, len(blocks) - 1) + 1):
        mapping = layer_to_pos2vec.get(layer_idx)
        if mapping:
            handles.append(blocks[layer_idx].register_forward_pre_hook(make_hook(mapping)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def prepare_patch_map(hidden_states, src_positions: List[int], tgt_positions: List[int], end_layer: int):
    if len(src_positions) != len(tgt_positions):
        raise ValueError(f"Patch arity mismatch: {src_positions=} {tgt_positions=}")
    mapping: Dict[int, Dict[int, torch.Tensor]] = {}
    for layer_idx in range(min(end_layer, len(hidden_states) - 1) + 1):
        mapping[layer_idx] = {
            tgt_pos: hidden_states[layer_idx][0, src_pos, :].detach()
            for src_pos, tgt_pos in zip(src_positions, tgt_positions)
        }
    return mapping


@torch.no_grad()
def prob_of_answer(model, tokenizer, prompt: str, number: int, device: torch.device) -> float:
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    candidate_ids = tokenizer(str(number), add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
    logprob = 0.0
    seq = input_ids.clone()
    for token_id in candidate_ids:
        out = model(input_ids=seq, attention_mask=torch.ones_like(seq), return_dict=True)
        probs = F.softmax(out.logits[:, -1, :], dim=-1)
        logprob += torch.log(probs[0, token_id].clamp(min=1e-12)).item()
        seq = torch.cat([seq, torch.tensor([[token_id]], device=device)], dim=-1)
    return float(torch.exp(torch.tensor(logprob)).item())


@torch.no_grad()
def generate_one_token(model, tokenizer, prompt: str, device: torch.device) -> str:
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), return_dict=True)
    token_id = torch.argmax(out.logits[:, -1, :], dim=-1)
    return tokenizer.decode(token_id.tolist()).strip()


def token_indices_for_spans(tokenizer, prompt: str, spans: List[Span]) -> List[int]:
    offsets = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return spans_to_token_indices(offsets, spans)


def sampled_polytypic_lists(items: List[str], count: int, sample_size: int, rng: random.Random) -> List[List[str]]:
    all_lists = list(itertools.permutations(items, count))
    if len(all_lists) <= sample_size:
        return [list(row) for row in all_lists]
    return [list(row) for row in rng.sample(all_lists, sample_size)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run separator shortcut patching tests.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out_csv", default="outputs/text_countscope/shortcut_tokens.csv")
    parser.add_argument("--mode", choices=["monotypic", "polytypic"], default="monotypic")
    parser.add_argument("--items", default="apple,orange,pear,peach,mango,fig,plum,coconut,cherry")
    parser.add_argument("--min_len", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=9)
    parser.add_argument("--sample_size", type=int, default=30)
    parser.add_argument("--end_layer", type=int, default=27)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    device = next(model.parameters()).device
    rng = random.Random(args.seed)
    items = parse_csv_list(args.items)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["mode", "prompt", "length", "gt_prob_clean", "gt_prob_patched", "gt_prob_diff", "generated_text"],
        )
        writer.writeheader()
        for length in range(args.min_len, args.max_len + 1):
            if args.mode == "monotypic":
                prompt_rows = [build_monotypic_prompt(item, length) for item in items]
            else:
                prompt_rows = [
                    build_polytypic_prompt(row)
                    for row in sampled_polytypic_lists(items, length, args.sample_size, rng)
                ]

            for prompt, separator_spans in prompt_rows:
                separator_positions = token_indices_for_spans(tokenizer, prompt, separator_spans)
                if len(separator_positions) < 2:
                    continue
                source_positions = [separator_positions[0]] * (len(separator_positions) - 1)
                target_positions = separator_positions[1:]

                enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                hidden_states = forward_hidden_states(model, input_ids, attention_mask)
                layer_to_pos2vec = prepare_patch_map(hidden_states, source_positions, target_positions, args.end_layer)

                clean = prob_of_answer(model, tokenizer, prompt, length, device)
                with patch_layers_until(model, layer_to_pos2vec, args.end_layer):
                    patched = prob_of_answer(model, tokenizer, prompt, length, device)
                with patch_layers_until(model, layer_to_pos2vec, args.end_layer):
                    generated_text = generate_one_token(model, tokenizer, prompt, device)

                row = {
                    "mode": args.mode,
                    "prompt": prompt,
                    "length": length,
                    "gt_prob_clean": clean,
                    "gt_prob_patched": patched,
                    "gt_prob_diff": clean - patched,
                    "generated_text": generated_text,
                }
                writer.writerow(row)
                print(f"[OK] len={length} diff={row['gt_prob_diff']:.6f}")

    print(f"[DONE] wrote {args.out_csv}")


if __name__ == "__main__":
    main()
