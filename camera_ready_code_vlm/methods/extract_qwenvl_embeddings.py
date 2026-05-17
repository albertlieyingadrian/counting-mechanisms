#!/usr/bin/env python3
"""Extract generated-token hidden states for correctly counted VLM images.

The script scans a shape/count image tree, queries Qwen2.5-VL, and mirrors only
true-positive examples into an output tree. Each saved example contains
prediction metadata and a compact `embeddings.pt` bundle with generated-token
hidden states shaped `[generated_tokens, layers, hidden_size]`.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration


INT_RE = re.compile(r"-?\d+")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def first_int(text: str) -> Optional[int]:
    match = INT_RE.search(text or "")
    return int(match.group()) if match else None


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def stack_hidden_states(hidden_states_tuple) -> torch.Tensor:
    """Convert HF generation hidden states to `[T, L, H]`."""
    steps = []
    for step_hidden_states in hidden_states_tuple:
        per_layer = []
        for layer_hidden in step_hidden_states:
            tensor = layer_hidden
            if tensor.ndim == 3:
                tensor = tensor[:, 0, :]
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            per_layer.append(tensor.squeeze(0))
        steps.append(torch.stack(per_layer, dim=0))
    return torch.stack(steps, dim=0)


def save_bundle(
    out_dir: Path,
    meta: Dict,
    token_ids: List[int],
    tokens: List[str],
    hidden_states_tlh: torch.Tensor,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prediction.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(
        {
            "tokens": tokens,
            "token_ids": token_ids,
            "hidden_states_TLH": hidden_states_tlh.half().cpu(),
            "shape": list(hidden_states_tlh.shape),
            "layers_note": "dimension 1 indexes layers, including embedding layer as returned by HF",
        },
        out_dir / "embeddings.pt",
    )


def iter_image_paths(data_root: Path, shapes: List[str]):
    for shape in shapes:
        shape_dir = data_root / shape
        if not shape_dir.is_dir():
            continue
        for count_dir in sorted((p for p in shape_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
            try:
                count = int(count_dir.name)
            except ValueError:
                continue
            for image_path in sorted(p for p in count_dir.iterdir() if p.is_file() and is_image(p)):
                yield shape, count, image_path


def build_messages(image_path: Path, shape: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {
                    "type": "text",
                    "text": f"How many {shape}s are there in the image?\nAnswer with just a number only.",
                },
            ],
        }
    ]


@torch.no_grad()
def run(args) -> None:
    data_root = Path(args.data_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    shapes = [s.strip().lower() for s in args.shapes.split(",") if s.strip()]
    if not shapes:
        shapes = sorted(p.name for p in data_root.iterdir() if p.is_dir())

    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    ).eval()
    device = next(model.parameters()).device

    seen = 0
    saved = 0
    for shape, count, image_path in iter_image_paths(data_root, shapes):
        seen += 1
        messages = build_messages(image_path, shape)
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_hidden_states=True,
            output_scores=False,
        )
        prompt_len = inputs.input_ids.shape[1]
        gen_ids = generated.sequences[0, prompt_len:]
        gen_text = processor.batch_decode(
            gen_ids.unsqueeze(0),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        pred = first_int(gen_text)
        if pred == count:
            hidden_states_tlh = stack_hidden_states(generated.hidden_states)
            tokens = tokenizer.convert_ids_to_tokens(gen_ids.tolist())
            leaf = out_root / shape / str(count) / image_path.stem
            save_bundle(
                leaf,
                {
                    "model_name": args.model_name,
                    "image_path": str(image_path),
                    "shape": shape,
                    "gt_count": count,
                    "pred_text": gen_text,
                    "pred_int": pred,
                    "num_generated_tokens": int(gen_ids.numel()),
                },
                token_ids=gen_ids.tolist(),
                tokens=tokens,
                hidden_states_tlh=hidden_states_tlh,
            )
            saved += 1
        if seen % args.log_every == 0:
            print(f"[progress] seen={seen} true_positives_saved={saved}")

    print(f"[DONE] seen={seen} true_positives_saved={saved} out_root={out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hidden states from correctly counted Qwen-VL examples.")
    parser.add_argument("--data_root", required=True, help="Dataset root with shape/count/image files.")
    parser.add_argument("--out_root", required=True, help="Output root for true-positive bundles.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--shapes", default="", help="Comma-separated subset, e.g. circle,square,triangle.")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
