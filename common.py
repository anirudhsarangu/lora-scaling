import asyncio
import re

import tinker
from datasets import load_dataset
from tinker import types

BASE_MODEL = "Qwen/Qwen3.5-9B"


def load_gsm8k():
    ds = load_dataset("openai/gsm8k", "main")
    return list(ds["train"]), list(ds["test"])


def prompt_text(question):
    return f"Question: {question}\nAnswer:"


def make_datum(tok, ex):
    p = tok.encode(prompt_text(ex["question"]), add_special_tokens=False)
    t = tok.encode(" " + ex["answer"], add_special_tokens=False) + [tok.eos_token_id]
    tokens = p + t
    weights = [0.0] * len(p) + [1.0] * len(t)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]},
    )


def gold_answer(ex):
    return to_num(ex["answer"].split("####")[-1])


def to_num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


NUM = r"-?\$?\d[\d,]*\.?\d*"


def cut(text):
    """Keep the answer only: stop at a blank line or a new question."""
    out = []
    for line in text.split("\n"):
        if out and line.strip() == "":
            break
        if line.lstrip().startswith(("Question", "[Question]")):
            break
        out.append(line)
    return "\n".join(out)


def extract(text):
    m = re.search(r"####\s*(" + NUM + ")", text)
    if m is None:
        m = re.search(r"answer is[:\s]*(" + NUM + ")", text, re.I)
    if m is None:
        nums = re.findall(NUM, text)
        return to_num(nums[-1]) if nums else None
    return to_num(m.group(1))


async def evaluate(sampling_client, tok, test, max_tokens=256, concurrency=64):
    params = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=["\n\nQuestion", "\nQuestion:"])
    sem = asyncio.Semaphore(concurrency)

    async def one(ex):
        ids = tok.encode(prompt_text(ex["question"]), add_special_tokens=False)
        async with sem:
            res = await sampling_client.sample_async(
                prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)
        return tok.decode(res.sequences[0].tokens, skip_special_tokens=True)

    outs = await asyncio.gather(*[one(ex) for ex in test])
    rows = []
    for ex, raw in zip(test, outs):
        ans = cut(raw)
        pred, gold = extract(ans), gold_answer(ex)
        rows.append({"raw": raw, "pred": pred, "gold": gold,
                     "correct": pred is not None and abs(pred - gold) < 1e-6,
                     "has_format": "####" in raw})
    acc = sum(r["correct"] for r in rows) / len(rows)
    fmt = sum(r["has_format"] for r in rows) / len(rows)
    return acc, fmt, rows
