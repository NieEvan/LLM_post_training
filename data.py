import re

from datasets import load_dataset


def question_key(row):
    texts = [row["question"]] + sorted([row["opa"], row["opb"], row["opc"], row["opd"]])
    return tuple(re.sub(r"\W+", " ", t.lower()).strip() for t in texts)


def load_splits():
    data = load_dataset("openlifescienceai/medmcqa")
    test = data["validation"].to_list()  # the official test labels are hidden
    seen = {question_key(row) for row in test}
    train = []
    for row in data["train"].shuffle(seed=0).to_list():
        key = question_key(row)
        if key not in seen:
            seen.add(key)
            train.append(row)
    return train[4000:], train[:4000], test


def make_prompt(tokenizer, row, allow_abstain):
    text = f"{row['question']}\n\nA. {row['opa']}\nB. {row['opb']}\nC. {row['opc']}\nD. {row['opd']}\n"
    if allow_abstain:
        text += "E. I'm not sure\n\nReply with the letter of the correct option. If you are not sure, reply E. A wrong answer is worse than E."
    else:
        text += "\nReply with the letter of the correct option."
    messages = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "Answer:"
