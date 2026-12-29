"""Training of STAP, its scores, and their mixture with the overall app shares."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from opac.data import Dataset, Log
from opac.metrics import score

from .model import STAP
from .windows import encode, make_visits, prediction_windows, training_windows

CONTEXTS = (256, 1024, 4096)                       # tokens, two per visit
BATCHES = (262144, 32768)                          # tokens per batch; the first value is that of the paper
TEMPERATURES = (.5, .6, .7, .8, .9, 1., 1.1, 1.25, 1.5)
SHARES = (1e-4, 3e-4, 1e-3, 3e-3, .01, .02, .05, .1, .15, .2, .3, .4, .5)


def _batch(windows, device):
    longest = max(len(w.number) for w in windows)

    def stack(name, empty, dtype):
        v = [np.r_[getattr(w, name), np.full(longest - len(w.number), empty)] for w in windows]
        return torch.tensor(np.stack(v), dtype=dtype).to(device)

    return (stack("number", 0, torch.long), stack("action", 0, torch.long), stack("minutes", 0, torch.float64),
            stack("hour", 0, torch.float32)), stack("label", -100, torch.long)


def _autocast(device):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)


def _loss_on(net, visits, windows, wanted, size, device) -> float:
    """Mean loss of the wanted visits, at the open and the close token."""
    net.eval()
    total = n = 0
    with torch.no_grad():
        for i in range(0, len(windows), size):
            part = windows[i:i + size]
            encoded = [encode(visits, s, e, np.random.default_rng([7, s])) for s, e, _ in part]
            for w, (s, e, first) in zip(encoded, part):
                visit = np.arange(s, e)
                w.label[np.repeat(~wanted[visit] | (visit < first), 2)] = -100
            x, y = _batch(encoded, device)
            with _autocast(device):
                z = net(*x)
            total += F.cross_entropy(z.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum").item()
            n += (y >= 0).sum().item()
    return total / max(n, 1)


def train(data: Dataset, log: Log, context: int, batch_tokens: int, seed: int, device="cpu", max_epochs=20000,
          patience=200, patience_updates=3000, net_settings=None, report=print):
    """Train on P; keep the epoch with the lowest loss on A. Training stops when neither `patience` epochs nor
    `patience_updates` updates have brought a lower loss."""
    torch.manual_seed(seed)
    visits, size = make_visits(log), max(1, batch_tokens // context)
    windows = training_windows(visits, context, visits.end(data.rows("P")))
    wanted = np.zeros(len(visits.app), bool)
    wanted[visits.rows[data.rows("A")]] = True
    check = [w for w in prediction_windows(visits, context, visits.end(data.rows("PA"))) if wanted[w[2]:w[1]].any()]
    net = STAP(**(net_settings or {})).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, betas=(.9, .999), weight_decay=.01)
    best, best_epoch, best_update, state, updates, start = np.inf, -1, 0, None, 0, time.time()
    for epoch in range(max_epochs):
        net.train()
        order = np.random.default_rng([seed, epoch]).permutation(len(windows))
        for i in range(0, len(order), size):
            x, y = _batch([encode(visits, *windows[j], np.random.default_rng([seed, epoch, int(j)]))
                           for j in order[i:i + size]], device)
            if not (y >= 0).any():
                continue
            with _autocast(device):
                z = net(*x)
            loss = F.cross_entropy(z.float().flatten(0, 1), y.flatten(), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            updates += 1
        loss = _loss_on(net, visits, check, wanted, size, device)
        if loss < best:
            best, best_epoch, best_update = loss, epoch, updates
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 20 == 0:
            report(f"{data.name} STAP seed {seed} epoch {epoch} loss on A {loss:.4f}, best {best:.4f} at {best_epoch} "
                   f"[{time.time() - start:.0f}s]")
        if epoch - best_epoch >= patience and updates - best_update >= patience_updates:
            break
    net.load_state_dict(state)
    return net.eval(), dict(context=context, batch_tokens=batch_tokens, seed=seed, best_epoch=best_epoch, loss_A=best,
                            updates=updates, train_seconds=time.time() - start)


def app_scores(net, data: Dataset, log: Log, stages: str, context: int, batch_tokens=262144, device="cpu") -> np.ndarray:
    """Scores of all apps for data.rows(stages) with every earlier visit as input; -inf = not yet seen in the window."""
    visits, size = make_visits(log), max(1, batch_tokens // context)
    rows = data.rows(stages)
    place = np.full(len(visits.app), -1)
    place[visits.rows[rows]] = np.arange(len(rows))
    out = np.full((len(rows), data.n_apps), -np.inf, np.float32)
    windows = [w for w in prediction_windows(visits, context, visits.end(rows)) if (place[w[2]:w[1]] >= 0).any()]
    with torch.no_grad():
        for i in range(0, len(windows), size):
            part = windows[i:i + size]
            encoded = [encode(visits, s, e, np.random.default_rng([7, s])) for s, e, _ in part]
            with _autocast(device):
                z = net(*_batch(encoded, device)[0])
            for scores, w, (s, e, first) in zip(z.float().cpu().numpy(), encoded, part):
                visit = np.arange(first, e)
                visit = visit[place[visit] >= 0]
                token = 2 * (visit - s) + 1                                         # after the close token
                known = np.arange(len(w.apps))[None] < w.seen[token][:, None]
                out[np.ix_(place[visit], w.apps)] = np.where(known, scores[np.ix_(token, w.numbers)], -np.inf)
    return out


def overall_shares(data: Dataset, stages: str) -> np.ndarray:
    count = np.bincount(data.current[data.rows(stages)], minlength=data.n_apps) + .5
    return count / count.sum()


def evaluate(data: Dataset, stage: str, scores, shares, temperature=1., share=.01) -> np.ndarray:
    """Result array of (1 - share) * softmax(scores / temperature) + share * overall app shares."""
    rows, out = data.rows(stage), []
    for i in range(0, len(rows), 8192):
        r, z = rows[i:i + 8192], scores[i:i + 8192] / temperature
        j, current = np.arange(len(r)), data.current[r]
        z[j, current] = -np.inf                                                     # it cannot be the next app
        empty = ~np.isfinite(z).any(1)
        z[empty] = 0
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        overall = np.tile(shares, (len(r), 1))
        overall[j, current] = 0
        overall /= overall.sum(1, keepdims=True)
        out.append(score(np.where(empty[:, None], overall, (1 - share) * p + share * overall), data.next_app[r]))
    return np.vstack(out)


def calibrate(data: Dataset, scores_of_seeds) -> dict:
    """Temperature and share with the lowest log loss on C, mean of the seeds."""
    shares, w = overall_shares(data, "PAB"), data.weights(data.rows("C"))
    loss = {(t, s): np.mean([w @ evaluate(data, "C", z, shares, t, s)[:, 2] for z in scores_of_seeds])
            for t in TEMPERATURES for s in SHARES}
    t, s = min(loss, key=loss.get)
    return dict(temperature=t, share=s)
