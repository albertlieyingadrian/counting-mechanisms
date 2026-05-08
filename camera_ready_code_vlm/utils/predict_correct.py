#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CountScope Utility — Filter Correct Predictions
=============================================
This script evaluates a Vision-Language Model on a counting dataset.
If the model correctly predicts the number of objects, the image and
its corresponding CSV data are copied to a designated "correct" directory.
"""

import os
import shutil
import re
import argparse
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ========================== PROMPT BUILDING ========================= #

def build_counting_prompts(object_name: str):
    """
    Build system and user prompts for counting.
    """
    system = (
        "You are a vision-language assistant. "
        "The task is counting objects in images. "
        "Return ONLY a single digit ($0-9$). "
        "No words, no punctuation."
    )

    user = (
        f"How many {object_name.replace('_', ' ')} are in the image? "
        "Just answer in one digit."
    )

    return system, user


def prepare_inputs(processor, image: Image.Image, object_name: str, device: str):
    """
    Prepare multimodal inputs (image + text) and map them to the correct device.
    """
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


def extract_digit_from_output(text: str) -> int:
    """
    Extract the first digit found in the model's generated text.
    Returns $-1$ if no digit is found.
    """
    match = re.search(r"\d", text)
    if match:
        return int(match.group())
    return -1


# ========================== MAIN PROCESS ============================ #

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Filter images where the VLM counts correctly.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the VLM (e.g., Qwen2.5-VL)")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of the raw dataset")
    parser.add_argument("--out_root", type=str, required=True, help="Output directory for correctly predicted images")
    parser.add_argument("--skip_counts", type=int, nargs="*", default=[2], help="List of ground truth counts to skip (e.g., --skip_counts 2 3)")
    parser.add_argument("--max_new_tokens", type=int, default=5, help="Max tokens to generate (default: $5$)")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading Model from: {args.model_path} on {device}...")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    # Iterate over count directories (e.g., '3', '4', '5')
    # Filter out the output folder itself if it happens to be nested inside the data root
    out_root_name = os.path.basename(os.path.normpath(args.out_root))
    count_dirs = [d for d in os.listdir(args.data_root)
                  if os.path.isdir(os.path.join(args.data_root, d)) and d != out_root_name]

    total_images = 0
    correct_images = 0

    for count_str in count_dirs:
        count_path = os.path.join(args.data_root, count_str)

        # Ensure count_str is a valid number
        try:
            ground_truth_count = int(count_str)
        except ValueError:
            continue

        # Skip requested counts (e.g., skip $2$ objects)
        if ground_truth_count in args.skip_counts:
            print(f"⏭️ Skipping folder '{count_str}' as requested via --skip_counts.")
            continue

        category_dirs = [d for d in os.listdir(count_path) if os.path.isdir(os.path.join(count_path, d))]

        for category in category_dirs:
            category_path = os.path.join(count_path, category)

            # Find the CSV file in this category folder
            csv_files = [f for f in os.listdir(category_path) if f.endswith('.csv')]
            if not csv_files:
                continue

            for csv_file in csv_files:
                csv_path = os.path.join(category_path, csv_file)
                df = pd.read_csv(csv_path)

                correct_rows = []

                # Output paths for correct predictions
                out_category_dir = os.path.join(args.out_root, count_str, category)
                os.makedirs(out_category_dir, exist_ok=True)

                for _, row in df.iterrows():
                    img_path = row['image_path']
                    if not os.path.exists(img_path):
                        print(f"Warning: Image not found {img_path}")
                        continue

                    total_images += 1

                    try:
                        img = Image.open(img_path).convert("RGB")
                    except Exception as e:
                        print(f"Error opening image {img_path}: {e}")
                        continue

                    # 1. Prepare inputs
                    batch = prepare_inputs(processor, img, category, device)

                    # 2. Generate prediction
                    out = model.generate(
                        **batch,
                        max_new_tokens=args.max_new_tokens, # Allow a few tokens to ensure we catch the digit
                        do_sample=False,
                    )

                    # 3. Decode output and extract the digit
                    # Slice output to ignore prompt tokens
                    input_len = batch["input_ids"].shape[1]
                    generated_tokens = out[0][input_len:]
                    generated_text = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)

                    predicted_count = extract_digit_from_output(generated_text)

                    print(f"Img: {os.path.basename(img_path)} | GT: {ground_truth_count} | Pred: {predicted_count} (Raw: '{generated_text.strip()}')")

                    # 4. Check if correct
                    if predicted_count == ground_truth_count:
                        correct_images += 1

                        # Copy Image
                        out_img_path = os.path.join(out_category_dir, os.path.basename(img_path))
                        shutil.copy2(img_path, out_img_path)

                        # Update row with new path and add to correct list
                        new_row = row.copy()
                        new_row['image_path'] = out_img_path
                        correct_rows.append(new_row)

                # 5. Save the filtered CSV for this folder
                if correct_rows:
                    out_csv_path = os.path.join(out_category_dir, csv_file)
                    correct_df = pd.DataFrame(correct_rows)
                    correct_df.to_csv(out_csv_path, index=False)
                    print(f"✅ Saved {len(correct_rows)} correct predictions to {out_csv_path}")

    print("=" * 50)
    acc = (correct_images / max(1, total_images)) * 100
    print(f"🎉 Process Completed! Accuracy: {correct_images}/{total_images} ({acc:.2f}%)")
    print(f"Files saved in: {args.out_root}")


if __name__ == "__main__":
    main()
