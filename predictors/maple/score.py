"""Probabilities of MAPLE for the next app.

    python predictors/maple/score.py --data LSApp --trained m2

Every app the user has used before the scored part is scored by the log-likelihood of "this user will use App <id>";
softmax over them. All other apps share the probability 0.0001. The current app is left out."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from common import arguments, load_data, save_results, test_stages       # noqa: E402
from opac.metrics import score                                          # noqa: E402

OTHERS = 1e-4
QUERIES, PAIRS = 64, 256


@torch.no_grad()
def log_likelihood(model, encoded, state, query, answers):
    out = []
    for q, y in zip(query.split(PAIRS), answers.split(PAIRS)):
        logits = model(encoder_outputs=(state[q],), attention_mask=encoded.attention_mask[q], labels=y).logits.float()
        out.append((logits.log_softmax(-1).gather(-1, y.clamp(min=0)[..., None])[..., 0] * (y != -100)).sum(1))
    return torch.cat(out)


def main():
    a = arguments(__doc__, model=False, trained=dict(required=True), limit=dict(type=int), seed=dict(type=int, default=1))
    data = load_data(a)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(a.trained)
    model = T5ForConditionalGeneration.from_pretrained(a.trained).to(device).eval()
    answers = tokenizer(text_target=[f"this user will use App {j + 1}" for j in range(data.n_apps)], padding=True,
                        return_tensors="pt").input_ids.to(device)
    answers = answers.masked_fill(answers == tokenizer.pad_token_id, -100)
    results, users = {}, {}
    for stage in test_stages(data):
        items = json.loads((a.folder / "maple" / f"test_{stage}.json").read_text())
        rows, out = data.rows(stage), []
        if a.limit:
            rows = rows[:a.limit]
        for s in range(0, len(rows), QUERIES):
            r = rows[s:s + QUERIES]
            x = tokenizer(["summarize: " + t for t in items["texts"][s:s + len(r)]], max_length=1024, truncation=True,
                          padding=True, return_tensors="pt").to(device)
            candidates = [items["candidates"][str(u)] for u in data.user[r]]
            query = np.repeat(np.arange(len(r)), list(map(len, candidates)))
            app = np.concatenate(candidates).astype(int)
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                state = model.encoder(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
                ll = log_likelihood(model, x, state, torch.as_tensor(query, device=device),
                                    answers[torch.as_tensor(app, device=device)])
            z = np.full((len(r), data.n_apps), -np.inf)
            z[query, app] = ll.double().cpu().numpy()
            inside = np.isfinite(z)
            p = np.exp(z - z.max(1, keepdims=True))
            p *= (1 - OTHERS) / p.sum(1, keepdims=True)
            p += ~inside * OTHERS / np.maximum((~inside).sum(1, keepdims=True), 1)
            p[np.arange(len(r)), data.current[r]] = 0
            out.append(score(p / p.sum(1, keepdims=True), data.next_app[r]))
        results[f"MAPLE|{stage}"], users[stage] = np.vstack(out), data.user[rows]
    save_results(a, "predictors", f"MAPLE_{a.seed}", results, users)


if __name__ == "__main__":
    main()
