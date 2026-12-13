"""Make the results table and figures from results/*.json."""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

R = {p.stem: json.loads(p.read_text()) for p in Path("results").glob("*.json") if not p.stem.endswith("_samples")}
Path("figures").mkdir(exist_ok=True)

order = ["zeroshot", "zeroshot_chat", "r4_1500", "r32_1500", "r4_full", "r32_full", "r128_full"]
label = {"zeroshot": "Zero-shot (raw Q/A prompt)", "zeroshot_chat": "Zero-shot (chat prompt)", "r4_1500": "LoRA r=4, 1.5k", "r32_1500": "LoRA r=32, 1.5k",
         "r4_full": "LoRA r=4, 7.5k", "r32_full": "LoRA r=32, 7.5k", "r128_full": "LoRA r=128, 7.5k"}
runs = [k for k in order if k in R]

lines = ["| Run | Train examples | Test accuracy (± 1 SE) | Format rate |", "|---|---|---|---|"]
for k in runs:
    r = R[k]
    se = math.sqrt(r["test_acc"] * (1 - r["test_acc"]) / r["n_test"])
    lines.append(f"| {label[k]} | {r.get('n_train', 0):,} | {r['test_acc']:.3f} ± {se:.3f} | {r['format_rate']:.3f} |")
Path("results/table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Figure 1: test accuracy per run
fig, ax = plt.subplots(figsize=(8, 4))
accs = [R[k]["test_acc"] for k in runs]
errs = [math.sqrt(a * (1 - a) / R[k]["n_test"]) for a, k in zip(accs, runs)]
colors = ["#9e9e9e" if k.startswith("zeroshot") else ("#8fb3d9" if "1500" in k else "#2c6fbb") for k in runs]
ax.bar([label[k] for k in runs], accs, yerr=errs, color=colors, capsize=4)
for i, a in enumerate(accs):
    ax.text(i, a + 0.012, f"{a:.3f}", ha="center", fontsize=9)
ax.set_ylabel("GSM8K test accuracy")
ax.set_ylim(0, 1)
ax.set_title("Qwen3.5-9B on GSM8K (1,319 test problems)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("figures/accuracy.png", dpi=160)

# Figure 2: training loss curves
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, group, title in [(axes[0], ["r4_full", "r32_full", "r128_full"], "7.5k training problems"),
                         (axes[1], ["r4_1500", "r32_1500"], "1.5k training problems")]:
    for k in group:
        if k not in R:
            continue
        L = R[k]["loss"]
        xs = [p["epoch"] for p in L]
        ys = [p["loss"] for p in L]
        w = 5
        sm = [sum(ys[max(0, i - w + 1):i + 1]) / len(ys[max(0, i - w + 1):i + 1]) for i in range(len(ys))]
        ax.plot(xs, sm, label=label[k])
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.legend()
axes[0].set_ylabel("training loss (5-step moving average)")
plt.tight_layout()
plt.savefig("figures/train_loss.png", dpi=160)
print("saved figures/accuracy.png, figures/train_loss.png")
