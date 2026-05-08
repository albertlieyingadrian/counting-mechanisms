#!/usr/bin/env python3
"""Generate and evaluate free-form apple-counting contexts.

This script cleans the free-form text counting experiments used for the
paper's natural/free-form counting analysis. It can write the dataset only, or
also evaluate an instruction-tuned causal LM on the generated prompts.
"""

import argparse
import csv
import json
import os
import re
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASES = [
    {"start": "Hello. ", "clauses": [
        "apple, how are you today? ",
        "I know your name is apple. ",
        "I keep saying apple to remember you. ",
        "Sometimes I dream about apple. ",
        "Yes, apple, you make me smile. ",
    ], "end": "That's all."},
    {"start": "I wrote a short note: ", "clauses": [
        "apple is the first word I chose. ",
        "Then I repeated apple to be sure. ",
        "After that, I whispered apple again. ",
        "Later, I joked that apple is my secret code. ",
        "Finally, I ended with apple just for fun. ",
    ], "end": "End of note."},
    {"start": "In a tiny chat log:\n", "clauses": [
        "Me: apple.\n",
        "Me: I said apple again.\n",
        "Me: Please remember apple.\n",
        "Me: Don't laugh, apple matters.\n",
        "Me: Okay, apple one last time.\n",
    ], "end": ""},
    {"start": "Diary entry: ", "clauses": [
        "I met apple on my way home. ",
        "I told apple a small secret. ",
        "I wrote apple in my notebook. ",
        "I wondered if apple would reply. ",
        "I promised apple I would return. ",
    ], "end": ""},
    {"start": "Quick confession: ", "clauses": [
        "I like the word apple. ",
        "I repeat apple when I'm nervous. ",
        "I type apple without noticing. ",
        "I even think apple in silence. ",
        "I end my thought with apple. ",
    ], "end": ""},
    {"start": "Message draft: ", "clauses": [
        "Hi apple, ",
        "I missed you, apple. ",
        "Do you remember apple? ",
        "I keep writing apple by accident. ",
        "Anyway, apple, talk soon. ",
    ], "end": ""},
    {"start": "Short story: ", "clauses": [
        "I saw apple written on the wall. ",
        "I traced apple with my finger. ",
        "I wondered why apple was there. ",
        "I smiled because apple felt familiar. ",
        "I left, still thinking about apple. ",
    ], "end": ""},
    {"start": "I practiced pronunciation: ", "clauses": [
        "apple. ",
        "apple again. ",
        "apple slowly. ",
        "apple confidently. ",
        "apple perfectly. ",
    ], "end": ""},
    {"start": "A playful greeting: ", "clauses": [
        "hello apple! ",
        "nice to meet you, apple. ",
        "don't forget, apple. ",
        "see you soon, apple. ",
        "goodbye, apple. ",
    ], "end": ""},
    {"start": "Tiny transcript: ", "clauses": [
        "I said apple first. ",
        "Then I said apple again. ",
        "After a pause, apple came back. ",
        "Once more, apple slipped out. ",
        "At the end, apple stayed in my head. ",
    ], "end": ""},
    {"start": "Mini scene: ", "clauses": [
        "Someone called me apple. ",
        "I answered to apple. ",
        "They laughed and repeated apple. ",
        "I repeated apple too. ",
        "We both stopped at apple. ",
    ], "end": ""},
    {"start": "Short lesson: ", "clauses": [
        "Say apple once. ",
        "Write apple once. ",
        "Hear apple once. ",
        "Think apple once. ",
        "Remember apple once. ",
    ], "end": ""},
    {"start": "Voice note: ", "clauses": [
        "apple-testing. ",
        "apple-still testing. ",
        "apple-okay. ",
        "apple-clear. ",
        "apple-done. ",
    ], "end": ""},
    {"start": "Tiny email: ", "clauses": [
        "Dear apple, ",
        "I hope apple is well. ",
        "I mention apple briefly. ",
        "I say apple again for clarity. ",
        "Sincerely, apple. ",
    ], "end": ""},
    {"start": "A small puzzle: ", "clauses": [
        "The answer is apple. ",
        "The hint says apple. ",
        "The clue repeats apple. ",
        "The solution returns to apple. ",
        "Everything points to apple. ",
    ], "end": ""},
    {"start": "Short report: ", "clauses": [
        "Keyword: apple. ",
        "Repeat: apple. ",
        "Confirm: apple. ",
        "Finalize: apple. ",
        "Close: apple. ",
    ], "end": ""},
    {"start": "I tested a filter: ", "clauses": [
        "Input apple passed. ",
        "Input apple passed again. ",
        "Input apple still passed. ",
        "Input apple remained valid. ",
        "Input apple ended the test. ",
    ], "end": ""},
    {"start": "I made a promise: ", "clauses": [
        "I will say apple once. ",
        "I will say apple twice. ",
        "I will say apple again. ",
        "I will say apple calmly. ",
        "I will say apple and stop. ",
    ], "end": ""},
    {"start": "A tiny script: ", "clauses": [
        "print('apple') ",
        "then print('apple') ",
        "then print('apple') ",
        "then print('apple') ",
        "then print('apple') ",
    ], "end": ""},
    {"start": "Short memory test: ", "clauses": [
        "I saw apple. ",
        "I recalled apple. ",
        "I wrote apple down. ",
        "I checked apple again. ",
        "I confirmed apple. ",
    ], "end": ""},
]


def count_apples(text: str) -> int:
    return len(re.findall(r"\bapple\b", text))


def build_context(base_id: int, count: int) -> str:
    base = BASES[base_id]
    context = base["start"] + "".join(base["clauses"][:count]) + base["end"]
    assert count_apples(context) == count, (base_id, count, context)
    return context


def apply_chat_template(tokenizer, content: str) -> str:
    messages = [{"role": "user", "content": content}]
    if not hasattr(tokenizer, "apply_chat_template"):
        return content
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_prompt(tokenizer, context: str) -> str:
    content = (
        "Answer with just a number only.\n"
        "Question: How many apples are in the following text? "
        "Count them and give me just the final answer.\n"
        "Text:\n"
        f"{context}"
    )
    return apply_chat_template(tokenizer, content)


def parse_first_int(text: str) -> Optional[int]:
    match = re.search(r"\d+", text or "")
    return int(match.group(0)) if match else None


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def write_dataset(out_dir: str, max_count: int) -> List[dict]:
    rows = []
    for base_id in range(len(BASES)):
        for gold in range(1, max_count + 1):
            rows.append({
                "base_id": base_id,
                "gold": gold,
                "context": build_context(base_id, gold),
            })

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Free-form apple-counting evaluation.")
    parser.add_argument("--model", default="", help="Causal LM model id/path. Omit with --dataset_only.")
    parser.add_argument("--out_dir", default="outputs/free_form_apples")
    parser.add_argument("--max_count", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--dataset_only", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    args = parser.parse_args()

    rows = write_dataset(args.out_dir, args.max_count)
    if args.dataset_only:
        print(f"[DONE] wrote dataset to {args.out_dir}")
        return
    if not args.model:
        raise ValueError("--model is required unless --dataset_only is set.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).eval()

    total_by_gold: Dict[int, int] = {k: 0 for k in range(1, args.max_count + 1)}
    correct_by_gold: Dict[int, int] = {k: 0 for k in range(1, args.max_count + 1)}
    evaluated = []

    for row in rows:
        prompt = build_prompt(tokenizer, row["context"])
        output = generate_answer(model, tokenizer, prompt, args.max_new_tokens)
        pred = parse_first_int(output)
        correct = int(pred == row["gold"])
        total_by_gold[row["gold"]] += 1
        correct_by_gold[row["gold"]] += correct
        evaluated.append({
            **row,
            "pred": "" if pred is None else pred,
            "correct": correct,
            "generated_text": output,
        })

    csv_path = os.path.join(args.out_dir, "behavioral_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["base_id", "gold", "pred", "correct", "generated_text", "context"],
        )
        writer.writeheader()
        writer.writerows(evaluated)

    total = sum(total_by_gold.values())
    correct = sum(correct_by_gold.values())
    summary = {
        "accuracy": correct / total if total else 0.0,
        "per_class": {
            str(k): correct_by_gold[k] / total_by_gold[k] if total_by_gold[k] else 0.0
            for k in total_by_gold
        },
        "model": args.model,
        "max_count": args.max_count,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] wrote {csv_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
