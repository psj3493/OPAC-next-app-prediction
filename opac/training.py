"""Training of the backbones: Adam, cross-entropy, early stopping on stage A."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import backbones
from .data import Dataset, user_weights


class Tensors:
    """The samples of a data set as tensors; index with an array of rows."""

    def __init__(self, data: Dataset, device="cpu"):
        self.device = torch.device(device)
        self.x = torch.from_numpy(data.inputs.astype(np.int64))
        self.sec = torch.from_numpy(data.seconds.astype(np.int64))
        self.user = torch.from_numpy(data.user.astype(np.int64))
        self.y = torch.from_numpy(data.next_app.astype(np.int64))

    def batch(self, rows):
        return [v[rows].to(self.device) for v in (self.x, self.sec, self.user, self.y)]


def device_name(name="auto") -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def loss_per_row(net, tensors: Tensors, rows, size=4096) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = []
        for r in torch.as_tensor(rows).split(size):
            x, sec, user, y = tensors.batch(r)
            out.append(F.cross_entropy(backbones.scores(net, x, sec, user)[0].float(), y, reduction="none").cpu())
    return torch.cat(out).numpy()


def run_epoch(net, tensors, rows, optimizer) -> None:
    net.train()
    rows = torch.as_tensor(rows)
    for r in rows[torch.randperm(len(rows))].split(net.batch):
        x, sec, user, y = tensors.batch(r)
        loss = F.cross_entropy(backbones.scores(net, x, sec, user)[0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(data: Dataset, model: str, settings: dict, seed: int, device="cpu", lr=1e-3, max_epochs=100,
          patience=5, keep_users=None, log=print):
    """Train on P, stop when the loss on A has not improved for `patience` epochs, keep the best epoch.

    keep_users: boolean array; users marked False take no part (experiment with unseen users)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = backbones.make(model, data.n_apps, data.n_users, **settings).to(device)
    tensors = Tensors(data, device)
    P, A, B = (data.rows(s) for s in "PAB")
    if keep_users is not None:
        P, A, B = (r[keep_users[data.user[r]]] for r in (P, A, B))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    best, state, start = (np.inf, 0), None, time.time()
    for epoch in range(1, max_epochs + 1):
        run_epoch(net, tensors, P, optimizer)
        loss = float(loss_per_row(net, tensors, A).astype(float).mean())
        log(f"{data.name} {model} seed {seed} epoch {epoch} loss on A {loss:.4f} [{time.time() - start:.0f}s]")
        if loss < best[0]:
            best, state = (loss, epoch), {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best[1] >= patience:
            break
    net.load_state_dict(state)
    if keep_users is not None and hasattr(net, "user"):              # a new user starts with the average user
        seen = torch.as_tensor(keep_users)
        with torch.no_grad():
            net.user.weight[~seen] = net.user.weight[seen].mean(0)
    info = dict(dataset=data.name, model=model, settings=settings, seed=seed, lr=lr, best_epoch=best[1], loss_A=best[0],
                loss_B=float(user_weights(data.user[B]) @ loss_per_row(net, tensors, B)),
                parameters=sum(p.numel() for p in net.parameters()), train_seconds=time.time() - start)
    return net, info


def save(net, info: dict, data: Dataset, folder, device="cpu") -> None:
    """Write the model, the hidden states of all rows and the output layer, as BackboneOutput expects them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors, out = Tensors(data, device), []
    net.eval()
    with torch.no_grad():
        for r in torch.arange(len(data.user)).split(4096):
            x, sec, user, _ = tensors.batch(r)
            out.append(net.hidden(x, sec, user).float().cpu().numpy())
    np.save(folder / "hidden.npy", np.vstack(out))
    np.savez(folder / "head.npz", W=net.last.weight.detach().cpu().numpy(), b=net.last.bias.detach().cpu().numpy())
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, folder / "model.pt")
    (folder / "info.json").write_text(json.dumps(info, indent=1))


def load(data: Dataset, folder, device="cpu"):
    folder = Path(folder)
    info = json.loads((folder / "info.json").read_text())
    net = backbones.make(info["model"], data.n_apps, data.n_users, **info["settings"])
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval(), info
