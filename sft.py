from transformers import AutoTokenizer, AutoModelForCausalLM
from data import load_splits, make_prompt
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model  

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
train, dev, test = load_splits()


def make_example(row):
    prompt = make_prompt(tokenizer, row, False)
    ans = " " + "ABCD"[row["cop"]] + "<|im_end|>"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    ans_ids = tokenizer.encode(ans, add_special_tokens=False)
    input_ids = prompt_ids + ans_ids
    labels = len(prompt_ids) * [-100] + ans_ids

    return {"input_ids": input_ids, "labels": labels}


def collate(examples):
    max_len = max(len(e["input_ids"]) for e in examples)
    input_ids = []
    labels = []
    attention_mask = []
    for e in examples:
        n = max_len - len(e["input_ids"])
        input_ids.append(e["input_ids"] + n * [tokenizer.pad_token_id])
        labels.append(e["labels"] + n * [-100])
        attention_mask.append([1] * len(e["input_ids"]) + [0] * n)
    input_ids, labels, attention_mask = torch.tensor(input_ids), torch.tensor(labels), torch.tensor(attention_mask)

    return {"input_ids":input_ids, "labels":labels, "attention_mask":attention_mask}


def sft_loss(logits, labels):
    logits = logits[:, :-1, :]
    labels = labels[:, 1:].flatten()
    logits = logits.reshape(-1, logits.shape[-1])
    loss = F.cross_entropy(logits.float(), labels, ignore_index=-100)

    return loss


model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.bfloat16).to("cuda")
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))

examples = [make_example(row) for row in train[:20000]]
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

for i in range(0, len(examples), 8):
    batch = collate(examples[i:i+8])
    batch = {k: v.to("cuda") for k, v in batch.items()}
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    loss = sft_loss(logits, batch["labels"])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if i % (50 * 8) == 0:
        print(loss.item())

model = model.merge_and_unload()
model.save_pretrained("checkpoints/sft")
tokenizer.save_pretrained("checkpoints/sft")
