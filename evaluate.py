import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load_splits, make_prompt


@torch.inference_mode()
def get_probs(model, tokenizer, rows, letters, allow_abstain, batch_size=64):
    letter_ids = [tokenizer.encode(" " + letter)[0] for letter in letters]
    prompts = [make_prompt(tokenizer, row, allow_abstain) for row in rows]
    probs = []
    for i in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[i:i + batch_size], padding=True, padding_side="left", return_tensors="pt").to(model.device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1, letter_ids]
        probs.append(logits.float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def score(correct, answered, lam):
    return np.where(answered, np.where(correct, 1, -lam), 0).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--name", default="base")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()

    _, dev, test = load_splits()
    dev.sort(key=lambda row: len(make_prompt(tokenizer, row, False)))  # similar lengths = less padding
    test.sort(key=lambda row: len(make_prompt(tokenizer, row, False)))
    dev_gold = np.array([row["cop"] for row in dev])
    test_gold = np.array([row["cop"] for row in test])

    dev_probs = get_probs(model, tokenizer, dev, "ABCD", False)
    test_probs = get_probs(model, tokenizer, test, "ABCD", False)
    dev_correct, dev_conf = dev_probs.argmax(1) == dev_gold, dev_probs.max(1)
    test_correct, test_conf = test_probs.argmax(1) == test_gold, test_probs.max(1)
    prompted = get_probs(model, tokenizer, test, "ABCDE", True).argmax(1)

    results = {"accuracy": test_correct.mean()}
    for lam in [0.5, 1, 2]:
        # pick the confidence cutoff on dev, report on test
        cutoff = max(dev_conf, key=lambda c: score(dev_correct, dev_conf >= c, lam))
        methods = {
            "always_answer": (test_correct, np.ones(len(test), dtype=bool)),
            "prompted": (prompted == test_gold, prompted != 4),
            "threshold": (test_correct, test_conf >= cutoff),
        }
        for name, (correct, answered) in methods.items():
            results[f"{name}_lam{lam}"] = {
                "answered": answered.mean(),
                "accuracy": correct[answered].mean(),
                "score": score(correct, answered, lam),
            }

    os.makedirs("results", exist_ok=True)
    with open(f"results/{args.name}.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
