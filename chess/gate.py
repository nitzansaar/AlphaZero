"""
Gating: play the candidate from train.py against the current best model and
promote it only if it wins the match.

    python gate.py      # candidate.pt vs latest {n}_best_model.pt

Games come in pairs: each pair starts from the same opening (GATE_OPENING_PLIES
plies sampled from the best model's policy, so pairs differ) and swaps colors.
Score = (wins + draws / 2) / games from the candidate's side. If the score is
at least GATE_WIN_RATE the candidate becomes {n+1}_best_model.pt; either way
candidate.pt is removed (train.py keeps training from its own saved state, so
a rejected candidate's progress isn't lost). Results go to LOGDIR/gating.csv.

Games run on CPU (one single-threaded process per worker) so they don't
compete with each other for GPU memory.
"""
import csv
import os
import time
from multiprocessing import get_context

from config import Config as cfg

_HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_PATH = os.path.join(cfg.SAVE_MODEL_PATH, "candidate.pt")

_bots = {}


def _init_worker(best_path, candidate_path):
    # Must run before torch is imported in this process.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from bot import ChessBot
    _bots["best"] = ChessBot(best_path)
    _bots["candidate"] = ChessBot(candidate_path)


def _sample_opening(seed):
    import chess
    import numpy as np
    import encoding

    rng = np.random.default_rng(seed)
    board = chess.Board()
    for _ in range(cfg.GATE_OPENING_PLIES):
        if board.is_game_over():
            break
        _, policy = _bots["best"].network.get_vp(board)
        moves = encoding.legal_move_index_map(board)
        idx = list(moves)
        probs = np.asarray([policy[i] for i in idx], dtype=np.float64)
        probs /= probs.sum()
        board.push(moves[idx[rng.choice(len(idx), p=probs)]])
    return board


def _play(task):
    """Play one game; return the candidate's score (1, 0.5 or 0)."""
    pair_seed, candidate_white = task
    board = _sample_opening(pair_seed)
    opening_len = board.ply()
    while not board.is_game_over(claim_draw=True) and board.ply() < cfg.GATE_MAX_PLIES:
        white_to_move = board.turn
        side = "candidate" if white_to_move == candidate_white else "best"
        move, _ = _bots[side].choose_move(board, num_simulations=cfg.GATE_SIMS)
        board.push(move)

    result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    if result == "1/2-1/2":
        score = 0.5
    else:
        score = 1.0 if (result == "1-0") == candidate_white else 0.0
    return score, result, board.ply(), opening_len


def main():
    import train  # find_best_model; imported here so workers don't load torch eagerly

    best_path, generation = train.find_best_model()
    if best_path is None:
        raise SystemExit(f"No *_best_model.pt in {cfg.SAVE_MODEL_PATH}")
    if not os.path.exists(CANDIDATE_PATH):
        raise SystemExit(f"No candidate at {CANDIDATE_PATH}; run train.py first")

    pairs = cfg.GATE_GAMES // 2
    base_seed = int(time.time())
    tasks = [(base_seed + i, white) for i in range(pairs) for white in (True, False)]
    print(f"Gating candidate vs generation {generation} ({best_path}): "
          f"{len(tasks)} games, {cfg.GATE_SIMS} sims, {cfg.GATE_WORKERS} workers")

    wins = draws = losses = 0
    start = time.time()
    ctx = get_context("spawn")
    with ctx.Pool(cfg.GATE_WORKERS, initializer=_init_worker,
                  initargs=(best_path, CANDIDATE_PATH)) as pool:
        for i, (score, result, plies, _) in enumerate(pool.imap_unordered(_play, tasks), 1):
            if score == 1.0:
                wins += 1
            elif score == 0.5:
                draws += 1
            else:
                losses += 1
            print(f"  game {i}/{len(tasks)}: {result} ({plies} plies) | "
                  f"candidate +{wins} ={draws} -{losses}", flush=True)

    score = (wins + 0.5 * draws) / len(tasks)
    accepted = score >= cfg.GATE_WIN_RATE
    new_path = os.path.join(cfg.SAVE_MODEL_PATH, cfg.BEST_MODEL.format(generation + 1))
    if accepted:
        os.replace(CANDIDATE_PATH, new_path)
    else:
        os.remove(CANDIDATE_PATH)

    elapsed = time.time() - start
    verdict = f"ACCEPTED as {new_path}" if accepted else "REJECTED"
    print(f"Candidate +{wins} ={draws} -{losses} | score {score:.1%} "
          f"(need {cfg.GATE_WIN_RATE:.0%}) -> {verdict} [{elapsed:.0f}s]")

    log_path = os.path.join(cfg.LOGDIR, "gating.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["time", "vs_generation", "wins", "draws", "losses", "score",
                        "accepted", "seconds"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), generation, wins, draws, losses,
                    f"{score:.4f}", int(accepted), f"{elapsed:.0f}"])


if __name__ == "__main__":
    main()
