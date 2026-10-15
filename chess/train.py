"""
One self-play training iteration: continue training the network on the replay
buffer (mixed with human-game positions) and save it as a candidate.

    python train.py          # -> output_chess/models/candidate.pt

As in AlphaGo Zero, the training network runs continuously: each iteration
resumes from TRAINING_STATE (weights + optimizer), falling back to the best
model on the first run. gate.py then plays the candidate against the best
model and promotes it to {n+1}_best_model.pt only if it wins the match.
Gating decides which network generates self-play; a rejected candidate is
not discarded, so improvements keep accumulating until one passes.
"""
import os
import time
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config as cfg
from model import NeuralNetwork
from dataset import TrainingDataset, ChessDataset
from pretrain_supervised import GpuUnpacker, load_shards

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

CANDIDATE_PATH = os.path.join(cfg.SAVE_MODEL_PATH, "candidate.pt")
TRAINING_STATE = os.path.join(cfg.SAVE_MODEL_PATH, "training_state.pt")


def _strip_orig_mod(state_dict):
    new_state = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            new_state[key[len("_orig_mod."):]] = value
        else:
            new_state[key] = value
    return new_state


def find_best_model():
    """Return (path, generation) of the highest-numbered {n}_best_model.pt."""
    best = None
    for f in glob(os.path.join(cfg.SAVE_MODEL_PATH, "*_best_model.pt")):
        prefix = os.path.basename(f).split("_")[0]
        if prefix.lstrip("-").isdigit() and (best is None or int(prefix) > best[1]):
            best = (f, int(prefix))
    return best if best else (None, -1)


def supervised_mix(generation):
    """Share of each batch drawn from human games at this generation."""
    frac = 1.0 - generation / max(1, cfg.SUPERVISED_MIX_GENERATIONS)
    return max(0.0, cfg.SUPERVISED_MIX_START * frac)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


class Trainer:
    def __init__(self):
        os.makedirs(cfg.SAVE_MODEL_PATH, exist_ok=True)
        os.makedirs(cfg.LOGDIR, exist_ok=True)
        self.best_path, self.generation = find_best_model()
        if self.best_path is None:
            raise SystemExit(f"No *_best_model.pt in {cfg.SAVE_MODEL_PATH}; "
                             "run pretrain_supervised.py first")
        self.optimizer_state = None
        if os.path.exists(TRAINING_STATE):
            state = torch.load(TRAINING_STATE, map_location=device)
            self.model = NeuralNetwork.from_state_dict(_strip_orig_mod(state["model"])).to(device)
            self.optimizer_state = state["optimizer"]
            print(f"Resuming training network ({TRAINING_STATE}); "
                  f"best is generation {self.generation}")
        else:
            state = torch.load(self.best_path, map_location=device)
            self.model = NeuralNetwork.from_state_dict(_strip_orig_mod(state)).to(device)
            print(f"Starting training network from generation {self.generation}: "
                  f"{self.best_path}")

    def load_selfplay(self):
        ds = TrainingDataset()
        ds.load(os.path.join(cfg.SAVE_PICKLES, cfg.DATASET_PATH))
        return ChessDataset(ds.training_dataset)

    def train(self):
        mix = supervised_mix(self.generation)
        sup_bs = int(round(cfg.BATCH_SIZE * mix))
        sp_bs = cfg.BATCH_SIZE - sup_bs

        selfplay = self.load_selfplay()
        print(f"Replay buffer: {len(selfplay):,} positions | batch {cfg.BATCH_SIZE} = "
              f"{sp_bs} self-play + {sup_bs} human ({mix:.0%})")
        sp_batches = cycle(DataLoader(
            selfplay, batch_size=sp_bs, shuffle=True, drop_last=True,
            num_workers=8, pin_memory=(device == "cuda"), persistent_workers=True,
        ))

        sup = None
        if sup_bs > 0:
            sup = load_shards(cfg.SUPERVISED_DATA, "train", cfg.SUPERVISED_MAX_POSITIONS)
            if sup is None:
                raise SystemExit(f"Supervised mix {mix:.0%} needs shards in {cfg.SUPERVISED_DATA}")
            unpack = GpuUnpacker(device)
            rng = np.random.default_rng()

        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=cfg.LEARNING_RATE, momentum=cfg.MOMENTUM,
            nesterov=True, weight_decay=cfg.WEIGHT_DECAY,
        )
        if self.optimizer_state is not None:
            optimizer.load_state_dict(self.optimizer_state)
            for g in optimizer.param_groups:
                g["lr"] = cfg.LEARNING_RATE
        use_amp = device == "cuda"
        self.model.train()

        history = []
        run = np.zeros(4)
        t0 = time.time()
        for step in range(1, cfg.TRAIN_STEPS + 1):
            X, v, p = next(sp_batches)
            X = X.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            p = p.to(device, non_blocking=True)
            if sup is not None:
                idx = np.sort(rng.choice(len(sup["move"]), sup_bs, replace=False))
                sx, smove, sv = unpack(sup, idx)
                X = torch.cat([X, sx])
                v = torch.cat([v, sv])
                p = torch.cat([p, F.one_hot(smove, cfg.ACTION_SIZE).float()])

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                yv, yp = self.model(X)
            log_probs = F.log_softmax(yp.float(), dim=1)
            ploss = -(p * log_probs).sum(dim=1).mean()
            vloss = F.mse_loss(yv.float(), v)
            loss = cfg.POLICY_LOSS_WEIGHT * ploss + cfg.VALUE_LOSS_WEIGHT * vloss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            run += [loss.item(), ploss.item(), vloss.item(), 1]
            if step % 50 == 0 or step == cfg.TRAIN_STEPS:
                n = run[3]
                print(f"step {step:>5}/{cfg.TRAIN_STEPS} | loss {run[0] / n:.4f} "
                      f"policy {run[1] / n:.4f} value {run[2] / n:.4f} | "
                      f"{n * cfg.BATCH_SIZE / (time.time() - t0):,.0f} pos/s", flush=True)
                history.append([step, run[0] / n, run[1] / n, run[2] / n])
                run[:] = 0
                t0 = time.time()

        # Atomic saves so a failed write can't leave a truncated file.
        for path, obj in ((TRAINING_STATE, {"model": self.model.state_dict(),
                                            "optimizer": optimizer.state_dict()}),
                          (CANDIDATE_PATH, self.model.state_dict())):
            tmppath = path + ".tmp"
            torch.save(obj, tmppath)
            os.replace(tmppath, path)
        print(f"Saved candidate: {CANDIDATE_PATH}")

        logpath = os.path.join(cfg.LOGDIR, f"train_gen{self.generation}_{int(time.time())}.csv")
        pd.DataFrame(history, columns=["Step", "Loss", "Policy_Loss", "Value_Loss"]).to_csv(
            logpath, index=None)


if __name__ == "__main__":
    Trainer().train()
