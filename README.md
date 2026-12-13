# Does LoRA rank matter? GSM8K fine-tuning of Qwen3.5-9B

A small experiment on how much **LoRA rank** and **training-set size** matter when fine-tuning a
9B-parameter language model on grade-school math (GSM8K). Training and sampling run on
[Tinker](https://thinkingmachines.ai/tinker/), so nothing heavy runs locally.

An earlier experiment on a much smaller model (Qwen2.5-0.5B, 1,500 training problems, LoRA on
`q_proj`/`v_proj`) found that rank 4 and rank 32 learned the same thing. The training curves were
identical and the test accuracies were within noise. The suggested reason was that the data, not the
adapter size, was the limit. This project asks whether that still holds for a 16× larger model with
5× more data.

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen3.5-9B` (via Tinker) |
| Data | GSM8K: 7,473 training problems, 1,319 test problems |
| Training format | `Question: <q>\nAnswer: <GSM8K solution ending in #### <n>>`, loss on the answer tokens only |
| LoRA | Tinker default placement (attention + MLP + unembedding), ranks 4 / 32 / 128 |
| Optimizer | Adam, lr 3e-4 for every rank, 5% warmup then linear decay, grad clip 1.0, batch 64, 2 epochs, seed 0 |
| Evaluation | greedy decoding; answer = number after `####` (fallbacks: "answer is", then the last number) |

## Results

| Run | Train examples | Test accuracy (± 1 SE) | Format rate |
|---|---|---|---|
| Zero-shot (raw Q/A prompt) | 0 | 0.126 ± 0.009 | 0.005 |
| Zero-shot (chat prompt) | 0 | **0.944 ± 0.006** | 0.987 |
| LoRA r=4, 1.5k | 1,500 | 0.846 ± 0.010 | 0.975 |
| LoRA r=32, 1.5k | 1,500 | 0.854 ± 0.010 | 0.976 |
| LoRA r=4, 7.5k | 7,473 | 0.858 ± 0.010 | 0.976 |
| LoRA r=32, 7.5k | 7,473 | 0.853 ± 0.010 | 0.980 |
| LoRA r=128, 7.5k | 7,473 | 0.863 ± 0.009 | 0.976 |

![accuracy](figures/accuracy.png)
![training loss](figures/train_loss.png)

## Findings

1. **Rank still does not matter.** Ranks 4, 32 and 128 score 0.858, 0.853 and 0.863, all within about
   1 standard error. Their training-loss curves lie exactly on top of each other. A rank-4 adapter
   already has enough capacity for what this data teaches, which matches the earlier small-model result.
2. **More data helps only a little.** Going from 1.5k to 7.5k training problems adds about 0.5–1 point
   (0.846 → 0.858 at r=4), which is under 1 SE.
3. **The biggest effect is the prompt format, not the training.** With the same raw `Question/Answer`
   prompt as the fine-tuned models, the base model scores only 0.126. It does reason correctly, but it
   answers in chat style (Markdown, a leading blank line, long explanations), so the GSM8K-style
   scoring fails. Fine-tuning fixes the format (format rate 0.005 → ~0.98).
4. **But a properly prompted base model beats every fine-tuned one.** Asked through its own chat
   template with a one-line format instruction, the untrained model scores **0.944**, about 8–10 points
   above any LoRA run. Fine-tuning on GSM8K's short reference solutions taught the model to imitate
   that terse style, and so to reason in fewer, shorter steps than it does on its own. For an
   instruction-tuned model, supervised fine-tuning on short human-written solutions mostly teaches
   *format*. Here it cost accuracy.

Takeaway: for a modern instruction-tuned model, check what good prompting gives before fine-tuning.
The low-rank picture (rank barely matters) held up at 16× the model size and 5× the data.

## Caveats

- One seed per configuration. Differences under ~2 SE (about 2 points) should be treated as noise.
- The chat baseline uses a different prompt and a longer generation limit (1,024 vs 256 tokens), so it
  is a fair test of the *model*, not an equal-settings comparison of *methods*.
- Learning rate is fixed at 3e-4 for all ranks (Tinker's guidance is that the best LoRA learning rate
  does not depend on rank). It was not tuned.
- An obvious next experiment: fine-tune in the chat format on solutions that the model generated
  itself (rejection sampling), which should keep its own reasoning style.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export TINKER_API_KEY=...          # from the Tinker console; never commit it
./run_all.sh                        # zero-shot + 5 LoRA runs, in parallel
.venv/bin/python zeroshot_chat.py   # chat-prompt baseline
.venv/bin/python plots.py           # results/table.md and figures/
```

Approximate Tinker cost for everything above: about $16 (training at $1.463 per million tokens,
sampling at $0.807 per million tokens, as listed when this was run).

## Files

- `common.py`: data loading, prompt format, answer extraction, batched evaluation
- `run.py`: one LoRA training run plus test evaluation (or zero-shot with `--rank 0`)
- `zeroshot_chat.py`: chat-template zero-shot baseline
- `run_all.sh`: launches every run
- `plots.py`: results table and figures
- `results/*.json`: per-run metrics and loss curves; `results/*_samples.json`: the first 50 test outputs of each run
