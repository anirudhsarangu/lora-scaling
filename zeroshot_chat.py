"""Fair zero-shot baseline: ask the base model through its own chat template, with an
instruction about the answer format and a longer token limit.

    python zeroshot_chat.py
"""
import asyncio
import json
import re
import time
from pathlib import Path

import tinker
from tinker import types

from common import BASE_MODEL, extract, gold_answer, load_gsm8k, to_num

INSTR = "Solve the problem step by step. End your reply with a final line of the form '#### <number>'."


def chat_prompt(tok, q):
    msgs = [{"role": "user", "content": f"{q}\n\n{INSTR}"}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def extract_chat(text):
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if "####" not in text and m:
        return to_num(re.sub(r"[^\d.\-]", "", m.group(1)) or "x")
    return extract(text)


async def main(sampler, tok):
    t0 = time.time()
    _, test = load_gsm8k()
    params = types.SamplingParams(max_tokens=1024, temperature=0.0)
    sem = asyncio.Semaphore(64)

    async def one(ex):
        ids = tok.encode(chat_prompt(tok, ex["question"]), add_special_tokens=False)
        async with sem:
            res = await sampler.sample_async(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                                             sampling_params=params)
        return tok.decode(res.sequences[0].tokens, skip_special_tokens=True)

    outs = await asyncio.gather(*[one(ex) for ex in test])
    rows = []
    for ex, raw in zip(test, outs):
        pred, gold = extract_chat(raw), gold_answer(ex)
        rows.append({"raw": raw, "pred": pred, "gold": gold,
                     "correct": pred is not None and abs(pred - gold) < 1e-6, "has_format": "####" in raw})
    acc = sum(r["correct"] for r in rows) / len(rows)
    fmt = sum(r["has_format"] for r in rows) / len(rows)
    print(f"[zeroshot_chat] accuracy {acc:.3f}  format {fmt:.3f}  ({time.time() - t0:.0f}s)")
    log = {"name": "zeroshot_chat", "base_model": BASE_MODEL, "rank": 0, "test_acc": acc, "format_rate": fmt,
           "n_test": len(test), "prompt": "chat template + instruction", "max_tokens": 1024, "loss": []}
    Path("results/zeroshot_chat.json").write_text(json.dumps(log, indent=1))
    Path("results/zeroshot_chat_samples.json").write_text(json.dumps(rows[:50], indent=1))


sampler = tinker.ServiceClient().create_sampling_client(base_model=BASE_MODEL)
tok = sampler.get_tokenizer()
asyncio.run(main(sampler, tok))
