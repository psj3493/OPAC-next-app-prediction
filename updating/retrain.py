"""Retraining of the shared model on everything before the scored stage."""
import time

import numpy as np
import torch

from opac import backbones, training
from opac.data import STAGES, Dataset
from opac.metrics import score


def retrain(data: Dataset, folder, before="D", kind="scratch", seed=1, device="cpu"):
    """folder: the trained backbone. kind "scratch": trained again from random values on all stages before `before`,
    for as many epochs as the first training had chosen. kind "warm": the backbone is trained for one more epoch on
    the stages after P with a tenth of the learning rate."""
    net, info = training.load(data, folder, device)
    earlier = STAGES[:STAGES.index(before)]
    torch.manual_seed(seed)
    if kind == "scratch":
        net = backbones.make(info["model"], data.n_apps, data.n_users, **info["settings"]).to(device)
        rows, epochs, lr = data.rows(earlier), info["best_epoch"], info["lr"]
    else:
        rows, epochs, lr = data.rows(earlier[1:]), 1, info["lr"] / 10
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    tensors, start = training.Tensors(data, device), time.time()
    for _ in range(epochs):
        training.run_epoch(net, tensors, rows, optimizer)
    return net.eval(), dict(kind=kind, before=before, epochs=epochs, samples=len(rows), seconds=time.time() - start)


def evaluate(net, data: Dataset, stage, device="cpu") -> np.ndarray:
    tensors, out = training.Tensors(data, device), []
    with torch.no_grad():
        for r in torch.as_tensor(data.rows(stage)).split(2048):
            x, sec, user, y = tensors.batch(r)
            out.append(score(backbones.scores(net, x, sec, user)[0].double().softmax(1).cpu().numpy(), y.cpu().numpy()))
    return np.vstack(out)
