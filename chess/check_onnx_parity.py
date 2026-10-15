#!/usr/bin/env python3
"""
check_onnx_parity.py — Check an exported ONNX model against its PyTorch source.

  1. Raw network outputs (value, policy logits) on positions from games played
     by sampling the network's own policy, so they look like real play.
  2. ChessBot move choice with both backends at --sims simulations.
  3. Per-move time for both backends at --bench-sims simulations.

Usage:
    python check_onnx_parity.py [--pt <state_dict.pt>] [--onnx deploy_model.onnx]
        [--positions 300] [--move-positions 50] [--sims 200] [--bench-sims 400]
"""
import argparse
import os
import time

import chess
import numpy as np

from bot import ChessBot, find_latest_model
import encoding

_HERE = os.path.dirname(os.path.abspath(__file__))


def sampled_positions(network, n, seed=0, max_plies=160):
    """Positions from games where each move is sampled from the policy."""
    rng = np.random.default_rng(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(int(rng.integers(1, max_plies))):
            if board.is_game_over():
                break
            _, policy = network.get_vp(board)
            moves = encoding.legal_move_index_map(board)
            idx = list(moves)
            p = policy[idx] / policy[idx].sum()
            board.push(moves[idx[int(rng.choice(len(idx), p=p))]])
            if not board.is_game_over() and rng.random() < 0.08:
                boards.append(board.copy())
                if len(boards) >= n:
                    break
    return boards


def raw_outputs(torch_bot, onnx_bot, boards):
    import torch
    x = np.stack([encoding.board_to_planes(b) for b in boards])
    with torch.no_grad():
        tv, tp = (t.numpy() for t in torch_bot.network.model(torch.from_numpy(x)))
    sess = onnx_bot.network.session
    ov, op = sess.run(None, {onnx_bot.network.input_name: x})
    return np.abs(tv - ov).max(), np.abs(tp - op).max(), np.abs(tp).max()


def time_moves(bot, boards, sims):
    times = []
    for b in boards:
        t0 = time.perf_counter()
        bot.choose_move(b, num_simulations=sims)
        times.append(time.perf_counter() - t0)
    return np.array(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", default=None, help="state_dict .pt (default: latest *_best_model.pt)")
    ap.add_argument("--onnx", default=os.path.join(_HERE, "deploy_model.onnx"))
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--move-positions", type=int, default=50)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--bench-sims", type=int, default=400)
    ap.add_argument("--bench-positions", type=int, default=10)
    args = ap.parse_args()

    os.environ.pop("CHESS_MODEL", None)
    torch_bot = ChessBot(args.pt or find_latest_model())
    onnx_bot = ChessBot(args.onnx)

    boards = sampled_positions(onnx_bot.network, args.positions)
    dv, dp, scale = raw_outputs(torch_bot, onnx_bot, boards)
    print(f"[outputs] {len(boards)} positions: max |value diff| {dv:.2e}, "
          f"max |logit diff| {dp:.2e} (max |logit| {scale:.1f})")

    # Masked/renormalized policy through each backend's get_vp.
    worst = max(np.abs(torch_bot.network.get_vp(b)[1] - onnx_bot.network.get_vp(b)[1]).max()
                for b in boards)
    print(f"[get_vp]  max |policy prob diff| {worst:.2e}")

    move_boards = boards[:: max(1, len(boards) // args.move_positions)][: args.move_positions]
    agree = 0
    for i, b in enumerate(move_boards):
        mt, it = torch_bot.choose_move(b, num_simulations=args.sims)
        mo, io = onnx_bot.choose_move(b, num_simulations=args.sims)
        if mt == mo:
            agree += 1
        else:
            print(f"  differs at {b.fen()}: torch {mt.uci()} {it['top_moves'][:2]} "
                  f"onnx {mo.uci()} {io['top_moves'][:2]}")
    print(f"[moves]   {agree}/{len(move_boards)} identical moves at {args.sims} sims")

    bench = move_boards[: args.bench_positions]
    for name, bot in (("torch", torch_bot), ("onnx", onnx_bot)):
        time_moves(bot, bench[:1], 50)  # warm-up
        t = time_moves(bot, bench, args.bench_sims)
        print(f"[timing]  {name:5s} {args.bench_sims} sims: mean {t.mean():.2f}s, "
              f"median {np.median(t):.2f}s, max {t.max():.2f}s over {len(t)} moves "
              f"({1000 * t.mean() / args.bench_sims:.2f} ms/sim)")


if __name__ == "__main__":
    main()
