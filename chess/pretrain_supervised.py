"""
Supervised bootstrap: train the AlphaZero network on human/engine games before
self-play, so self-play starts from a competent player instead of random noise.

    python prepare_pgn_data.py <pgn files> --out output_chess/supervised
    python pretrain_supervised.py --data output_chess/supervised --steps 300000

Policy head learns the move actually played (cross-entropy); value head learns
the game result (MSE). The final weights are written as the next
{n}_best_model.pt in SAVE_MODEL_PATH, so `./train.sh` continues from them with
self-play.

Ctrl-C saves a checkpoint; resume with --resume.
"""
import argparse
import csv
import glob
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import Config as cfg
from model import NeuralNetwork

NUM_BINARY_PLANES = 18
_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(_HERE, "output_chess", "pretrain_state.pt")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_shards(data_dir, prefix, max_positions=0):
    files = sorted(glob.glob(os.path.join(data_dir, f"{prefix}_*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    if not files:
        return None
    # Size first, then fill one preallocated array per field: concatenating
    # would briefly need twice the dataset's memory.
    sizes = []
    for f in files:
        with np.load(f) as z:
            sizes.append(len(z["move"]))
    total = sum(sizes)
    if max_positions:
        total = min(total, max_positions)

    data = {
        "packed": np.empty((total, 144), dtype=np.uint8),
        "halfmove": np.empty(total, dtype=np.uint8),
        "move": np.empty(total, dtype=np.int16),
        "value": np.empty(total, dtype=np.int8),
    }
    off = 0
    used = 0
    for f, n in zip(files, sizes):
        if off >= total:
            break
        take = min(n, total - off)
        with np.load(f) as z:
            for k in data:
                data[k][off:off + take] = z[k][:take]
        off += take
        used += 1
    print(f"Loaded {total:,} {prefix} positions from {used} shard(s)")
    return data


class GpuUnpacker:
    """Unpacks np.packbits planes on the training device (avoids CPU workers)."""

    def __init__(self, device):
        self.device = device
        self.shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
        # Async copies are only safe on CUDA: on MPS the temporary source
        # arrays below can be freed before the copy lands, corrupting batches.
        self.non_blocking = device == "cuda"

    def __call__(self, data, idx):
        nb = self.non_blocking
        packed = torch.from_numpy(data["packed"][idx]).to(self.device, non_blocking=nb)
        halfmove = torch.from_numpy(data["halfmove"][idx]).to(self.device, non_blocking=nb)
        move = torch.from_numpy(data["move"][idx].astype(np.int64)).to(self.device, non_blocking=nb)
        value = torch.from_numpy(data["value"][idx].astype(np.float32)).to(self.device, non_blocking=nb)

        bits = (packed.unsqueeze(-1) >> self.shifts) & 1
        b = packed.shape[0]
        planes = torch.empty((b, cfg.NUM_INPUT_PLANES, 8, 8), dtype=torch.float32, device=self.device)
        planes[:, :NUM_BINARY_PLANES] = bits.view(b, NUM_BINARY_PLANES, 8, 8).float()
        planes[:, NUM_BINARY_PLANES] = (halfmove.float() / 100.0).view(b, 1, 1)
        return planes, move, value.unsqueeze(1)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, data, unpack, batch_size, device):
    model.eval()
    n = len(data["move"])
    tot_ploss = tot_vloss = tot_correct = 0.0
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(n, start + batch_size))
        x, move, value = unpack(data, idx)
        v, logits = model(x)
        tot_ploss += F.cross_entropy(logits.float(), move, reduction="sum").item()
        tot_vloss += F.mse_loss(v.float(), value, reduction="sum").item()
        tot_correct += (logits.argmax(1) == move).sum().item()
    model.train()
    return tot_ploss / n, tot_vloss / n, tot_correct / n


def next_model_number():
    nums = []
    for f in glob.glob(os.path.join(cfg.SAVE_MODEL_PATH, "*_best_model.pt")):
        prefix = os.path.basename(f).split("_")[0]
        if prefix.lstrip("-").isdigit():
            nums.append(int(prefix))
    return max(nums) + 1 if nums else 0


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="output_chess/supervised")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.5,
                        help="value loss weight; <1 limits overfitting to game results, "
                             "which are highly correlated within a game")
    parser.add_argument("--max-positions", type=int, default=0, help="cap train set size (0 = all)")
    parser.add_argument("--max-val", type=int, default=200_000)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--blocks", type=int, default=cfg.NUM_RES_BLOCKS,
                        help="residual blocks for a new network")
    parser.add_argument("--channels", type=int, default=cfg.NUM_CHANNELS,
                        help="channels for a new network")
    parser.add_argument("--init", help="start from an existing state_dict checkpoint")
    parser.add_argument("--resume", action="store_true",
                        help=f"resume model+optimizer+step from {os.path.relpath(STATE_PATH, _HERE)}")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model (CUDA)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    print(f"Using {device} device")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train = load_shards(args.data, "train", args.max_positions)
    if train is None:
        raise SystemExit(f"No train_*.npz shards in {args.data}; run prepare_pgn_data.py first")
    val = load_shards(args.data, "val", args.max_val)

    state = None
    if args.resume:
        state = torch.load(STATE_PATH, map_location=device)
        model = NeuralNetwork.from_state_dict(state["model"])
    elif args.init:
        model = NeuralNetwork.from_state_dict(torch.load(args.init, map_location=device))
        print(f"Initialized weights from {args.init}")
    else:
        model = NeuralNetwork(args.blocks, args.channels)
    model = model.to(device)
    print(f"Network: {len(model.res_blocks)} blocks x {model.conv_in.out_channels} channels "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                nesterov=True, weight_decay=args.weight_decay)
    step = 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"Resumed from {STATE_PATH} at step {step}")

    train_model = torch.compile(model) if (args.compile and device == "cuda") else model

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    unpack = GpuUnpacker(device)
    n_train = len(train["move"])
    perm = rng.permutation(n_train)
    cursor = (step * args.batch_size) % n_train

    os.makedirs(cfg.LOGDIR, exist_ok=True)
    log_path = os.path.join(cfg.LOGDIR, "pretrain_history.csv")
    new_log = not os.path.exists(log_path) or not args.resume
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "lr", "train_policy_loss", "train_value_loss", "train_acc",
                      "val_policy_loss", "val_value_loss", "val_acc", "positions_per_s"])

    def save_state():
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "step": step}, STATE_PATH)

    print(f"Training {args.steps:,} steps x {args.batch_size} "
          f"(~{args.steps * args.batch_size / n_train:.2f} epochs over {n_train:,} positions)")
    run_p = run_v = run_acc = 0.0
    run_n = 0
    t0 = time.time()
    try:
        while step < args.steps:
            if cursor + args.batch_size > n_train:
                perm = rng.permutation(n_train)
                cursor = 0
            idx = np.sort(perm[cursor:cursor + args.batch_size])
            cursor += args.batch_size

            lr = lr_at(step, args)
            for g in optimizer.param_groups:
                g["lr"] = lr

            x, move, value = unpack(train, idx)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                v, logits = train_model(x)
                ploss = F.cross_entropy(logits.float(), move)
                vloss = F.mse_loss(v.float(), value)
                loss = ploss + args.value_weight * vloss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1

            run_p += ploss.item()
            run_v += vloss.item()
            run_acc += (logits.argmax(1) == move).float().mean().item()
            run_n += 1

            do_eval = val is not None and (step % args.eval_every == 0 or step == args.steps)
            if step % args.log_every == 0 or do_eval:
                elapsed = time.time() - t0
                pps = run_n * args.batch_size / max(elapsed, 1e-9)
                row = [step, f"{lr:.5f}", f"{run_p / run_n:.4f}", f"{run_v / run_n:.4f}",
                       f"{run_acc / run_n:.4f}", "", "", "", f"{pps:.0f}"]
                msg = (f"step {step:>7,} | lr {lr:.4f} | policy {run_p / run_n:.3f} "
                       f"value {run_v / run_n:.3f} acc {run_acc / run_n:.3f} | {pps:,.0f} pos/s")
                if do_eval:
                    vp, vv, va = evaluate(model, val, unpack, 4096, device)
                    row[5:8] = [f"{vp:.4f}", f"{vv:.4f}", f"{va:.4f}"]
                    msg += f"\n  val: policy {vp:.3f} value {vv:.3f} acc {va:.3f}"
                    save_state()
                print(msg, flush=True)
                log.writerow(row)
                log_file.flush()
                run_p = run_v = run_acc = 0.0
                run_n = 0
                t0 = time.time()
    except KeyboardInterrupt:
        print(f"\nInterrupted at step {step}; saving checkpoint (resume with --resume)")
        save_state()

    log_file.close()
    os.makedirs(cfg.SAVE_MODEL_PATH, exist_ok=True)
    out_path = os.path.join(cfg.SAVE_MODEL_PATH, cfg.BEST_MODEL.format(next_model_number()))
    atomic_save(model.state_dict(), out_path)
    print(f"Saved weights to {out_path}")
    print("Next: ./train.sh continues from this checkpoint with self-play.")


if __name__ == "__main__":
    main()
