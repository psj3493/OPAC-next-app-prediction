"""Step 2: train a backbone on P (stopped on A) and store its output for all samples.

    python experiments/train.py --data LSApp --model GRU --seed 1
    python experiments/train.py --data LSApp --model GRU --grid      # size and input length by the loss on B, seed 1"""
from itertools import product

from common import arguments, backbone_folder, load_data
from opac import training

GRID = {"GRU": (32, 64, 128), "LSTM": (32, 64, 128), "Transformer": (1, 2, 4), "Mamba": (1, 2, 4),
        "AppUsage2Vec": (32, 64, 128), "AttenTransformer": (32, 64, 128)}
LENGTHS = {"AppUsage2Vec": (5, 10, 20), "AttenTransformer": (5, 10, 20)}

if __name__ == "__main__":
    a = arguments(__doc__, grid=dict(action="store_true"), max_epochs=dict(type=int, default=100))
    data = load_data(a)
    chosen = a.config["backbones"][a.model]
    if a.grid:
        tried = []
        for length, size in product(LENGTHS.get(a.model, (5, 10, 20)), GRID[a.model]):
            s = {**chosen, "length": length, "size": size}
            tried.append((training.train(data, a.model, s, 1, a.device, max_epochs=a.max_epochs)[1]["loss_B"], s))
            print(tried[-1], flush=True)
        print("best", min(tried, key=lambda t: t[0]))
    else:
        net, info = training.train(data, a.model, chosen, a.seed, a.device, max_epochs=a.max_epochs)
        training.save(net, info, data, backbone_folder(a), a.device)
        print(info)
