#!/usr/bin/env python3
"""
gen_encoding_reference.py — Emit ground-truth encoding data for the C++ test.

Plays a batch of seeded random games and, for a sample of the positions
encountered, writes the canonical Python encoding (encoding.py) to a text file
that tests/test_encoding.cpp reads back and verifies against the C++ port.

Run from the chess/ directory:
    ../.venv/bin/python tests/gen_encoding_reference.py tests/encoding_ref.txt

Record format (one position after another):
    FEN <fen>
    MOVES <count>
    <uci> <index>          (count lines)
    PLANES <1216 floats>
    END
"""
import os
import sys
import random

# Import from the chess/ package directory (parent of tests/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np

import encoding
from config import Config as cfg


def emit_position(fh, board):
    fh.write(f"FEN {board.fen()}\n")

    legal = list(board.legal_moves)
    fh.write(f"MOVES {len(legal)}\n")
    for mv in legal:
        idx = encoding.move_to_index(mv, board)
        fh.write(f"{mv.uci()} {idx}\n")

    planes = encoding.board_to_planes(board).reshape(-1)
    assert planes.shape[0] == cfg.NUM_INPUT_PLANES * 64
    # %.7g round-trips float32 exactly enough; values are 0/1 or k/100.
    fh.write("PLANES " + " ".join("%.9g" % v for v in planes) + "\n")
    fh.write("END\n")


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "tests/encoding_ref.txt"
    num_games = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    sample_every = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    rng = random.Random(12345)
    n_positions = 0

    with open(out_path, "w") as fh:
        for g in range(num_games):
            board = chess.Board()
            ply = 0
            while not board.is_game_over(claim_draw=True) and ply < 120:
                # Sample some positions (always include the very first).
                if ply % sample_every == 0:
                    emit_position(fh, board)
                    n_positions += 1
                moves = list(board.legal_moves)
                if not moves:
                    break
                # Bias slightly toward captures/promotions to exercise more of
                # the encoding (en passant, underpromotion, castling).
                promos = [m for m in moves if m.promotion]
                pick = rng.choice(promos) if (promos and rng.random() < 0.5) \
                    else rng.choice(moves)
                board.push(pick)
                ply += 1

    print(f"Wrote {n_positions} positions to {out_path}")


if __name__ == "__main__":
    main()
