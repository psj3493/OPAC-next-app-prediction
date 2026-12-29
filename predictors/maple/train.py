"""Fine-tuning of T5 for MAPLE with the settings of the authors' script (AdamW 5e-5, linear decay, 3 epochs).

    python predictors/maple/train.py --texts work/LSApp/maple --stage 1 --start t5-small            --out m1
    python predictors/maple/train.py --texts work/LSApp/maple --stage 2 --start m1                  --out m2"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup

BATCH = {1: 64, 2: 16}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--texts", required=True)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--start", required=True, help="t5-small, or the folder of the stage-1 model")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--limit", type=int, help="number of training texts (trial run)")
    a = p.parse_args()
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(a.start)
    model = T5ForConditionalGeneration.from_pretrained(a.start).to(device).train()

    def read(part, limit):
        d = pd.read_csv(Path(a.texts) / f"stage{a.stage}_{part}.csv")
        return d.sample(limit, random_state=0) if limit and len(d) > limit else d

    def batch(d):
        x = tokenizer(["summarize: " + t for t in d.text], max_length=1024, truncation=True, padding=True,
                      return_tensors="pt").to(device)
        y = tokenizer(text_target=list(d.answer), max_length=128, truncation=True, padding=True,
                      return_tensors="pt").input_ids.to(device)
        return dict(input_ids=x.input_ids, attention_mask=x.attention_mask,
                    labels=y.masked_fill(y == tokenizer.pad_token_id, -100))

    train, valid, size = read("train", a.limit), read("valid", 5000 if not a.limit else a.limit), BATCH[a.stage]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, a.epochs * math.ceil(len(train) / size))
    half = torch.autocast(device, torch.bfloat16, enabled=device == "cuda")
    for epoch in range(1, a.epochs + 1):
        order = np.random.permutation(len(train))
        for s in range(0, len(train), size):
            with half:
                loss = model(**batch(train.iloc[order[s:s + size]])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        model.eval()
        with torch.no_grad(), half:
            losses = [model(**batch(valid.iloc[s:s + 64])).loss.item() for s in range(0, len(valid), 64)]
        model.train()
        print(f"epoch {epoch} loss on A {np.mean(losses):.4f}", flush=True)
    model.save_pretrained(a.out)
    tokenizer.save_pretrained(a.out)


if __name__ == "__main__":
    main()
