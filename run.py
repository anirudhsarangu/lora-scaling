"""Train one LoRA run on GSM8K with Tinker and evaluate it on the GSM8K test set.

    python run.py --name zeroshot --rank 0            # evaluate the base model only
    python run.py --name r32_full --rank 32           # all 7,473 training problems
    python run.py --name r4_1500 --rank 4 --n_train 1500
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import tinker
from tinker import types

from common import BASE_MODEL, evaluate, load_gsm8k, make_datum

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--n_train", type=int, default=None)
ap.add_argument("--n_test", type=int, default=None)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--max_steps", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out_dir = Path("results")
out_dir.mkdir(exist_ok=True)
train, test = load_gsm8k()
if args.n_test:
    test = test[: args.n_test]
service = tinker.ServiceClient()


def lr_at(step, total):
    warm = max(1, int(0.05 * total))
    if step < warm:
        return args.lr * (step + 1) / warm
    return args.lr * max(0.0, (total - step) / (total - warm))


def batch_loss(fb, batch):
    num = den = 0.0
    for out, d in zip(fb.loss_fn_outputs, batch):
        lp = out["logprobs"]
        lp = lp.tolist() if hasattr(lp, "tolist") else lp.data
        w = d.loss_fn_inputs["weights"]
        w = w.tolist() if hasattr(w, "tolist") else (w.data if hasattr(w, "data") else w)
        num += -sum(a * b for a, b in zip(lp, w))
        den += sum(w)
    return num / den


log = {"name": args.name, "base_model": BASE_MODEL, "rank": args.rank, "args": vars(args), "loss": []}
t0 = time.time()

if args.rank == 0:
    sampler = service.create_sampling_client(base_model=BASE_MODEL)
    tok = sampler.get_tokenizer()
else:
    tc = service.create_lora_training_client(base_model=BASE_MODEL, rank=args.rank, seed=args.seed)
    tok = tc.get_tokenizer()
    rng = random.Random(args.seed)
    data = train[:]
    rng.shuffle(data)
    if args.n_train:
        data = data[: args.n_train]
    log["n_train"] = len(data)
    datums = [make_datum(tok, ex) for ex in data]
    steps_per_epoch = len(datums) // args.batch
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for i in range(steps_per_epoch):
            if step >= total:
                break
            batch = [datums[j] for j in order[i * args.batch:(i + 1) * args.batch]]
            fb_f = tc.forward_backward(batch, "cross_entropy")
            opt_f = tc.optim_step(types.AdamParams(learning_rate=lr_at(step, total), grad_clip_norm=1.0))
            loss = batch_loss(fb_f.result(), batch)
            opt_f.result()
            log["loss"].append({"step": step, "epoch": epoch + i / steps_per_epoch, "loss": loss})
            if step % 10 == 0 or step == total - 1:
                print(f"[{args.name}] step {step + 1}/{total} loss {loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
            step += 1
    saved = tc.save_weights_for_sampler(name=args.name, ttl_seconds=14 * 24 * 3600).result()
    log["sampler_path"] = saved.path
    sampler = service.create_sampling_client(model_path=saved.path)

print(f"[{args.name}] evaluating on {len(test)} test problems...", flush=True)
acc, fmt, rows = asyncio.run(evaluate(sampler, tok, test))
log.update(test_acc=acc, format_rate=fmt, n_test=len(test), seconds=time.time() - t0)
print(f"[{args.name}] accuracy {acc:.3f}  format {fmt:.3f}  ({time.time() - t0:.0f}s)", flush=True)
(out_dir / f"{args.name}.json").write_text(json.dumps(log, indent=1))
(out_dir / f"{args.name}_samples.json").write_text(json.dumps(rows[:50], indent=1))
