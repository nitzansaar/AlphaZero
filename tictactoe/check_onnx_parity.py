#!/usr/bin/env python3
"""
check_onnx_parity.py — Check an exported ONNX model against its PyTorch source.

  1. Raw network outputs (value, policy logits) on positions from games played
     by sampling the network's own policy, so they look like real play.
  2. Bud's move (search_move, as the web app plays it) with both backends at
     --sims simulations.
  3. opening_book.json entries recomputed with the ONNX backend, since the book
     was built with PyTorch.
  4. Per-move time for both backends at --sims, each move with a fresh cache.

Usage:
    python check_onnx_parity.py [--pt <state_dict.pt>] [--onnx deploy_model.onnx]
        [--positions 300] [--move-positions 50] [--sims 1600] [--book-entries 10]
"""
import argparse
import os
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# The web app module loads its model at import; make that the cheap ONNX one.
os.environ.setdefault("TICTACTOE_MODEL", os.path.join(_HERE, "deploy_model.onnx"))

from config import Config as cfg  # noqa: E402
from export_onnx import latest_model  # noqa: E402
from game import TicTacToe, board_to_canonical_3d  # noqa: E402
from mcts import MonteCarloTreeSearch  # noqa: E402
from play_human_vs_bot_flask import (  # noqa: E402
    OPENING_BOOK, CachedEvaluator, load_network, search_move)


def sampled_positions(get_vp, n, seed=0):
    """(state, player) pairs from games where each move is sampled from the policy."""
    rng = np.random.default_rng(seed)
    game = TicTacToe()
    out = []
    while len(out) < n:
        state, player = np.zeros(cfg.ACTION_SIZE), 1
        for _ in range(int(rng.integers(1, 50))):
            _, policy = get_vp(state, player)
            p = policy * game.get_valid_moves(state)
            action = int(rng.choice(cfg.ACTION_SIZE, p=p / p.sum()))
            state = state.copy()
            state[action] = player
            if game.five_through(state * player, action) or not (state == 0).any():
                break
            player = -player
            if rng.random() < 0.15:
                out.append((state.copy(), player))
                if len(out) >= n:
                    break
    return out


def new_mcts(network):
    return MonteCarloTreeSearch(TicTacToe(), CachedEvaluator(network.get_vp, 100_000))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", default=None, help="state_dict .pt (default: highest *_best_model.pt)")
    ap.add_argument("--onnx", default=os.environ["TICTACTOE_MODEL"])
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--move-positions", type=int, default=50)
    ap.add_argument("--sims", type=int, default=1600)
    ap.add_argument("--book-entries", type=int, default=10)
    args = ap.parse_args()

    import torch
    torch_net = load_network(args.pt or latest_model())
    onnx_net = load_network(args.onnx)

    positions = sampled_positions(onnx_net.get_vp, args.positions)
    x = np.stack([board_to_canonical_3d(s, p) for s, p in positions])
    with torch.no_grad():
        tv, tp = (t.numpy() for t in torch_net.model(torch.from_numpy(x)))
    ov, op = onnx_net.session.run(None, {onnx_net.input_name: x})
    print(f"[outputs] {len(positions)} positions: max |value diff| {np.abs(tv - ov).max():.2e}, "
          f"max |logit diff| {np.abs(tp - op).max():.2e} (max |logit| {np.abs(tp).max():.1f})")
    worst = max(np.abs(torch_net.get_vp(s, p)[1] - onnx_net.get_vp(s, p)[1]).max() for s, p in positions)
    print(f"[get_vp]  max |policy prob diff| {worst:.2e}")

    step = max(1, len(positions) // args.move_positions)
    move_positions = positions[::step][: args.move_positions]
    agree = 0
    t_torch, t_onnx = [], []
    for state, player in move_positions:
        t0 = time.perf_counter()
        at, vt = search_move(state, player, args.sims, mcts=new_mcts(torch_net))
        t1 = time.perf_counter()
        ao, vo = search_move(state, player, args.sims, mcts=new_mcts(onnx_net))
        t2 = time.perf_counter()
        t_torch.append(t1 - t0)
        t_onnx.append(t2 - t1)
        if at == ao:
            agree += 1
        else:
            print(f"  differs: torch {at} ({vt[at]:.0f} visits) onnx {ao} ({vo[ao]:.0f} visits)")
    print(f"[moves]   {agree}/{len(move_positions)} identical moves at {args.sims} sims")

    if OPENING_BOOK and OPENING_BOOK["simulations"] == args.sims:
        entries = [("empty", np.zeros(cfg.ACTION_SIZE), 1, OPENING_BOOK["empty"])]
        rng = np.random.default_rng(1)
        for idx in rng.permutation(cfg.ACTION_SIZE)[: max(0, args.book_entries - 1)]:
            state = np.zeros(cfg.ACTION_SIZE)
            state[idx] = 1
            entries.append((f"reply {idx}", state, -1, OPENING_BOOK["replies"][str(idx)]))
        same = sum(search_move(s, p, args.sims, mcts=new_mcts(onnx_net))[0] == e["action"]
                   for _, s, p, e in entries)
        print(f"[book]    {same}/{len(entries)} opening-book moves reproduced with ONNX")

    for name, t in (("torch", t_torch), ("onnx", t_onnx)):
        t = np.array(t)
        print(f"[timing]  {name:5s} {args.sims} sims: mean {t.mean():.2f}s, median {np.median(t):.2f}s, "
              f"max {t.max():.2f}s over {len(t)} moves (fresh cache per move)")


if __name__ == "__main__":
    main()
