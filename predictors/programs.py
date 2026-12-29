"""Compile and run the C++ programs of APPM, HiNextApp and SeqMF."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from opac.data import Dataset

HERE = Path(__file__).resolve().parent
FIELDS = {
    "APPM": ("max_context", "top_k", "accuracy_level", "half_life", "smoothing", "escape"),
    "HiNextApp": ("mode", "train_days", "day_decay", "smoothing", "exponent", "escape"),
    "SeqMF": ("dim", "regularization", "unused_weight", "count_exponent", "lr", "iterations", "history", "recent",
              "temperature", "escape"),
}


def compile_program(name: str) -> Path:
    source, program = HERE / f"{name.lower()}.cpp", HERE / "bin" / name.lower()
    newest = max(source.stat().st_mtime, (HERE / "common.hpp").stat().st_mtime)
    if not program.exists() or program.stat().st_mtime < newest:
        program.parent.mkdir(exist_ok=True)
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-o", program, source], check=True)
    return program


def write_input(data: Dataset, path) -> None:
    day, hour = data.time // 86400, data.time // 3600 % 24
    weekend = np.isin(day % 7, (2, 3))                      # day 0 of the epoch was a Thursday
    rows = np.column_stack([data.user, data.next_app, data.stage, day - day.min(), hour + 24 * weekend,
                            data.inputs[:, :5, 0].astype(int) - 1]).astype(np.int32)
    with open(path, "wb") as f:
        np.array([len(rows), data.n_apps], np.int32).tofile(f)
        rows.tofile(f)


def run(name: str, input_file, output_file, settings: dict, train_until: int = 4, seed: int = 1) -> np.ndarray:
    """Result array for every row of the data set; rows that are not scored are zero."""
    extra = [train_until, seed] if name == "SeqMF" else []
    command = [compile_program(name), input_file, output_file, *extra, *(settings[k] for k in FIELDS[name])]
    subprocess.run([str(c) for c in command], check=True)
    return np.fromfile(output_file).reshape(-1, 4)
