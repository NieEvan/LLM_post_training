# medabstain

Teaching a small language model (Qwen2.5-0.5B-Instruct) to answer medical questions only when it is likely to be right, using SFT, DPO and RLHF (reward model + PPO) on [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa).

Research demo only, not medical advice.

## Results

Score is +1 for a correct answer, 0 for "I'm not sure" and -1 for a wrong answer, on 4,183 test questions.

| Model | Method | Answered | Accuracy when answering | Score |
|---|---|---|---|---|
| Base | Always answer | 100% | 36.8% | -0.263 |
| Base | Prompt offers "I'm not sure" | 79.0% | 38.2% | -0.187 |
| Base | Only answer above a confidence cutoff | 9.5% | 60.6% | 0.020 |

SFT, DPO and PPO are next. Results for other wrong-answer penalties are in `results/`.

## Run

```
uv sync
uv run pytest
uv run python evaluate.py
```
