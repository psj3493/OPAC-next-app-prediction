"""Fine-tuning per user: every user gets a copy of the backbone that is trained on the user's own records."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from opac import backbones, training
from opac.data import STAGES, Dataset
from opac.metrics import score

REPLAY = 64                 # an update is one Adam step on the latest 64 records
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
SCHEDULES = ((1, 0), (0, 1), (1, 1), (3, 10))      # passes before the scored stage, records between two updates


def trainable(net, which: str) -> list:
    """which "all": every layer; "last": the output layer and, if there are any, the user embeddings."""
    if which == "all":
        return list(net.parameters())
    return list(net.last.parameters()) + (list(net.user.parameters()) if hasattr(net, "user") else [])


def finetune(data: Dataset, folder, which: str, lr: float, before: int, every: int, stages="D", seed=1,
             device="cpu", users=None):
    """Every record is predicted first and learned afterwards. With stages="DE" both parts are run through in one go.

    Returns the result array for data.rows(stages) and the costs."""
    base, _ = training.load(data, folder, device)
    tensors = training.Tensors(data, device)
    rows = data.rows(stages)
    out = np.full((len(rows), 4), np.nan)
    seconds = dict(before=0., updates=0.)
    updates = 0

    def step(net, optimizer, r):
        net.train()
        x, sec, user, y = tensors.batch(torch.as_tensor(r))
        loss = F.cross_entropy(backbones.scores(net, x, sec, user)[0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        net.eval()

    first = STAGES.index(stages[0])
    for u, user_rows in data.user_slices().items():
        if users is not None and u not in users:
            continue
        past = user_rows[data.stage[user_rows] < first]
        now = np.flatnonzero(data.user[rows] == u)
        net = copy.deepcopy(base)
        for p in net.parameters():
            p.requires_grad_(False)
        parameters = trainable(net, which)
        for p in parameters:
            p.requires_grad_(True)
        optimizer = torch.optim.Adam(parameters, lr=lr)
        start = time.time()
        rng = np.random.default_rng(seed)
        for _ in range(before if len(past) else 0):
            for part in np.array_split(rng.permutation(len(past)), max(1, len(past) // 32)):
                step(net, optimizer, past[part])
        seconds["before"] += time.time() - start

        recent = list(past[-(REPLAY - 1):])
        for n, i in enumerate(now, 1):
            x, sec, user, y = tensors.batch(torch.as_tensor(rows[i:i + 1]))
            with torch.no_grad():
                p = backbones.scores(net, x, sec, user)[0].double().softmax(1).cpu().numpy()
            out[i] = score(p, y.cpu().numpy())[0]
            recent = (recent + [rows[i]])[-REPLAY:]
            if every and n % every == 0:
                start = time.time()
                step(net, optimizer, np.array(recent))
                seconds["updates"] += time.time() - start
                updates += 1
    return out, dict(seconds=seconds, updates=updates,
                     ms_per_update=1000 * seconds["updates"] / max(updates, 1))
