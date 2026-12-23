import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load_splits, question_key
from evaluate import get_probs, score


def test_splits_do_not_overlap():
    train, dev, test = [{question_key(row) for row in split} for split in load_splits()]
    assert not (train & dev or train & test or dev & test)


def test_score():
    correct = np.array([True, False, True])
    answered = np.array([True, True, False])
    assert score(correct, answered, 2) == (1 - 2 + 0) / 3


def test_padding_does_not_change_answers():
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    rows = [{"question": "Which vitamin prevents scurvy? " * n, "opa": "A", "opb": "B12", "opc": "C", "opd": "D"} for n in (12, 1, 5)]
    batched = get_probs(model, tokenizer, rows, "ABCD", False, batch_size=3)
    single = get_probs(model, tokenizer, rows, "ABCD", False, batch_size=1)
    np.testing.assert_allclose(batched, single, atol=1e-4)
