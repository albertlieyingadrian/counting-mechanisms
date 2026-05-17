#!/usr/bin/env python3
"""Run last-region activation transfer sweeps for text counting.

This cleans the original last-to-last and last-to-first intervention scripts
into one configurable CLI. It patches hidden states from the final `k` source
list region into either the final or first `k` target region and records the
probability shift toward the count predicted by the corresponding hypothesis.
"""

import argparse
import csv
import itertools
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


Span = Tuple[int, int]


def parse_csv_list(value: str, item_type=str):
    return [item_type(part.strip()) for part in value.split(",") if part.strip()]


def decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "transformer") and hasattr(model.transformer, "layers"):
        return model.transformer.layers
    raise RuntimeError("Could not locate transformer decoder layers.")


def k_from_intervention(name: str) -> int:
    match = re.fullmatch(r"(?:last|first)(\d+)", name)
    if not match:
        raise ValueError(f"Intervention must look like last1/last2/last3, got {name}.")
    return int(match.group(1))


def estimate_last_to_last(target_len: int, source_len: int, k: int) -> int:
    return max(target_len - k, source_len)


def estimate_last_to_first(target_len: int, source_len: int, k: int) -> int:
    return target_len + source_len - k


def build_list_string(item: str, count: int) -> Tuple[str, List[Span], List[Span]]:
    parts = [" "]
    item_spans: List[Span] = []
    comma_spans: List[Span] = []
    cursor = 1
    for idx in range(count):
        start = cursor
        parts.append(item)
        cursor += len(item)
        item_spans.append((start, cursor))
        if idx != count - 1:
            parts.append(", ")
            comma_spans.append((cursor, cursor + 1))
            cursor += 2
    return "".join(parts), item_spans, comma_spans


def make_prompt(item: str, count: int, template: str) -> Tuple[str, List[Span], List[Span]]:
    list_text, item_spans, comma_spans = build_list_string(item, count)
    if template == "question_first":
        prefix = f"Question: How many {item}s are there in the following sentence?"
        suffix = "\nAnswer with just a number only. "
        prompt = prefix + list_text + suffix
        list_start = len(prefix)
    elif template == "question_last":
        mid = f"\nQuestion: How many {item}s are there in the above sentence?"
        suffix = "\nAnswer with just a number only. "
        prompt = list_text + mid + suffix
        list_start = 0
    else:
        raise ValueError(f"Unknown template: {template}")

    abs_items = [(start + list_start, end + list_start) for start, end in item_spans]
    abs_commas = [(start + list_start, end + list_start) for start, end in comma_spans]
    return prompt, abs_items, abs_commas


def spans_to_token_indices(offset_mapping, spans: List[Span]) -> List[int]:
    indices = []
    for idx, (tok_start, tok_end) in enumerate(offset_mapping):
        if tok_start == tok_end == 0:
            continue
        if any(max(tok_start, start) < min(tok_end, end) for start, end in spans):
            indices.append(idx)
    return indices


def select_region_indices(
    tokenizer,
    text: str,
    item_spans: List[Span],
    comma_spans: List[Span],
    k: int,
    side: str,
    patch_type: str,
) -> List[int]:
    k = min(k, len(item_spans))
    if side == "last":
        selected_items = item_spans[-k:]
        first_selected = len(item_spans) - k
        selected_commas = [
            span for idx, span in enumerate(comma_spans)
            if first_selected <= idx < len(item_spans) - 1
        ]
    elif side == "first":
        selected_items = item_spans[:k]
        selected_commas = comma_spans[: max(0, k - 1)]
    else:
        raise ValueError(f"Unknown side: {side}")

    if patch_type == "elements":
        spans = selected_items
    elif patch_type == "separators":
        spans = selected_commas
    elif patch_type == "both":
        spans = selected_items + selected_commas
    else:
        raise ValueError(f"Unknown patch_type: {patch_type}")

    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return spans_to_token_indices(offsets, spans)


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
def patch_hidden_layers(model, layer_to_pos2vec: Dict[int, Dict[int, torch.Tensor]]):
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

    for layer_idx, mapping in layer_to_pos2vec.items():
        if mapping and 0 <= layer_idx < len(blocks):
            handles.append(blocks[layer_idx].register_forward_pre_hook(make_hook(mapping)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def prepare_patch_map(
    hidden_states,
    src_positions: List[int],
    tgt_positions: List[int],
    start_layer: int,
    end_layer: int,
) -> Dict[int, Dict[int, torch.Tensor]]:
    if len(src_positions) != len(tgt_positions):
        raise ValueError(f"Patch arity mismatch: {src_positions=} {tgt_positions=}")
    end_layer = min(end_layer, len(hidden_states) - 1)
    mapping: Dict[int, Dict[int, torch.Tensor]] = {}
    for layer_idx in range(start_layer, end_layer + 1):
        mapping[layer_idx] = {
            tgt_pos: hidden_states[layer_idx][0, src_pos, :].detach()
            for src_pos, tgt_pos in zip(src_positions, tgt_positions)
        }
    return mapping


@torch.no_grad()
def generate_text(model, tokenizer, input_ids, attention_mask, max_new_tokens: int, eos_token_id: int) -> str:
    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_token_id,
        use_cache=False,
    )
    return tokenizer.decode(generated[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


def answer_token_ids(tokenizer, number: int) -> List[int]:
    ids = set()
    for text in (str(number), " " + str(number)):
        candidate = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        if len(candidate) == 1:
            ids.add(int(candidate[0].item()))
    return sorted(ids)


@torch.no_grad()
def prob_of_answer(model, tokenizer, prompt: str, number: int, device: torch.device) -> float:
    candidates = answer_token_ids(tokenizer, number)
    if not candidates:
        return 0.0
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    probs = F.softmax(out.logits[0, -1, :], dim=-1)
    return float(probs[candidates].sum().item())


@dataclass
class TrialRecord:
    item: str
    src_len: int
    tgt_len: int
    intervention: str
    template: str
    patch_type: str
    transfer_mode: str
    original_output: str
    patched_output: str
    source_prompt: str
    target_prompt: str
    estimated_count: int
    p_clean_est: float
    p_patched_est: float
    p_clean_tgt: float
    p_patched_tgt: float
    score: float


def run_trial(model, tokenizer, args, item: str, src_len: int, tgt_len: int, intervention: str, template: str, patch_type: str):
    source_prompt, src_item_spans, src_comma_spans = make_prompt(item, src_len, template)
    target_prompt, tgt_item_spans, tgt_comma_spans = make_prompt(item, tgt_len, template)
    k = k_from_intervention(intervention)

    src_positions = select_region_indices(
        tokenizer, source_prompt, src_item_spans, src_comma_spans, k, "last", patch_type
    )
    target_side = "first" if args.transfer_mode == "last_to_first" else "last"
    tgt_positions = select_region_indices(
        tokenizer, target_prompt, tgt_item_spans, tgt_comma_spans, k, target_side, patch_type
    )
    if not src_positions or len(src_positions) != len(tgt_positions):
        return None

    device = next(model.parameters()).device
    src_enc = tokenizer(source_prompt, return_tensors="pt", add_special_tokens=False)
    src_ids = src_enc["input_ids"].to(device)
    src_attn = src_enc["attention_mask"].to(device)
    tgt_enc = tokenizer(target_prompt, return_tensors="pt", add_special_tokens=False)
    tgt_ids = tgt_enc["input_ids"].to(device)
    tgt_attn = tgt_enc["attention_mask"].to(device)

    hidden_states = forward_hidden_states(model, src_ids, src_attn)
    layer_to_pos2vec = prepare_patch_map(hidden_states, src_positions, tgt_positions, args.start_layer, args.end_layer)
    eos_token_id = tokenizer.eos_token_id or tokenizer.convert_tokens_to_ids("<|endoftext|>")

    original = generate_text(model, tokenizer, tgt_ids, tgt_attn, args.max_new_tokens, eos_token_id)
    with patch_hidden_layers(model, layer_to_pos2vec):
        patched = generate_text(model, tokenizer, tgt_ids, tgt_attn, args.max_new_tokens, eos_token_id)

    if not original.isdigit():
        return None
    clean_target = int(original)
    if args.transfer_mode == "last_to_first":
        estimated = estimate_last_to_first(clean_target, src_len, k)
    else:
        estimated = estimate_last_to_last(clean_target, src_len, k)
    if estimated < 0 or estimated > args.max_answer:
        return None

    p_clean_est = prob_of_answer(model, tokenizer, target_prompt, estimated, device)
    p_clean_tgt = prob_of_answer(model, tokenizer, target_prompt, clean_target, device)
    with patch_hidden_layers(model, layer_to_pos2vec):
        p_patched_est = prob_of_answer(model, tokenizer, target_prompt, estimated, device)
    with patch_hidden_layers(model, layer_to_pos2vec):
        p_patched_tgt = prob_of_answer(model, tokenizer, target_prompt, clean_target, device)

    score = (p_patched_est - p_clean_est) + (p_clean_tgt - p_patched_tgt)
    return TrialRecord(
        item=item,
        src_len=src_len,
        tgt_len=tgt_len,
        intervention=intervention,
        template=template,
        patch_type=patch_type,
        transfer_mode=args.transfer_mode,
        original_output=original,
        patched_output=patched,
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        estimated_count=estimated,
        p_clean_est=p_clean_est,
        p_patched_est=p_patched_est,
        p_clean_tgt=p_clean_tgt,
        p_patched_tgt=p_patched_tgt,
        score=score,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Text counting last-region transfer sweep.")
    parser.add_argument("--model", required=True, help="Causal LM model id/path.")
    parser.add_argument("--out_csv", default="outputs/text_countscope/last_region_transfer.csv")
    parser.add_argument("--items", default="apple,orange,pear,peach,mango,fig,plum,coconut,cherry")
    parser.add_argument("--src_lens", default="3,4,5,7,8,9")
    parser.add_argument("--tgt_lens", default="3,4,5,7,8,9")
    parser.add_argument("--interventions", default="last1,last2,last3")
    parser.add_argument("--templates", default="question_first,question_last")
    parser.add_argument("--patch_types", default="both,separators,elements")
    parser.add_argument("--transfer_mode", choices=["last_to_last", "last_to_first"], default="last_to_first")
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=27)
    parser.add_argument("--max_new_tokens", type=int, default=1)
    parser.add_argument("--max_answer", type=int, default=99)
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
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.eos_token_id is not None:
        model.config.pad_token_id = tokenizer.eos_token_id

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    items = parse_csv_list(args.items)
    src_lens = parse_csv_list(args.src_lens, int)
    tgt_lens = parse_csv_list(args.tgt_lens, int)
    interventions = parse_csv_list(args.interventions)
    templates = parse_csv_list(args.templates)
    patch_types = parse_csv_list(args.patch_types)

    fieldnames = list(TrialRecord.__dataclass_fields__)
    written = 0
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        combos = itertools.product(items, src_lens, tgt_lens, interventions, templates, patch_types)
        for item, src_len, tgt_len, intervention, template, patch_type in combos:
            if src_len == tgt_len:
                continue
            record = run_trial(model, tokenizer, args, item, src_len, tgt_len, intervention, template, patch_type)
            if record is None:
                continue
            writer.writerow(asdict(record))
            written += 1
            print(
                f"[OK] {item} src={src_len} tgt={tgt_len} {intervention} "
                f"{template} {patch_type} score={record.score:.6f}"
            )
    print(f"[DONE] wrote {written} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
