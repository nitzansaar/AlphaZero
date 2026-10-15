"""
Estimate the bot's playing strength with matches against Stockfish at a
limited Elo (UCI_LimitStrength / UCI_Elo; Stockfish accepts 1320-3190).

    python eval_vs_stockfish.py --elo 1600 --games 20 --sims 400
    python eval_vs_stockfish.py --elo 1400 1800 2200 --games 20

Colors alternate each game. Prints W/D/L, score and a performance estimate
(opponent Elo + 400*log10(score / (1 - score))); PGNs go to output_chess/eval/.
Stockfish is found via --stockfish, $STOCKFISH_BIN, or `which stockfish`.
"""
import argparse
import math
import os
import shutil
import time

import chess
import chess.engine
import chess.pgn

from bot import ChessBot

_HERE = os.path.dirname(os.path.abspath(__file__))


def performance(opp_elo, score):
    score = min(max(score, 0.01), 0.99)
    return opp_elo + 400 * math.log10(score / (1 - score))


def play_game(bot, engine, bot_white, sims, sf_limit, max_plies):
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        if (board.turn == chess.WHITE) == bot_white:
            move, _ = bot.choose_move(board, num_simulations=sims)
        else:
            move = engine.play(board, sf_limit).move
        board.push(move)
    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        result = "1/2-1/2"  # adjudicate over-long games as draws
    return board, result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--elo", type=int, nargs="+", default=[1600])
    parser.add_argument("--games", type=int, default=20, help="games per Elo level")
    parser.add_argument("--sims", type=int, default=400, help="bot MCTS simulations (0 = raw policy)")
    parser.add_argument("--sf-movetime", type=float, default=0.1, help="Stockfish seconds per move")
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--model", help="state_dict path (default: latest checkpoint)")
    parser.add_argument("--stockfish", default=os.environ.get("STOCKFISH_BIN") or shutil.which("stockfish"))
    args = parser.parse_args()

    if not args.stockfish:
        raise SystemExit("Stockfish not found: install it (apt install stockfish / brew install "
                         "stockfish) or pass --stockfish / set $STOCKFISH_BIN")

    bot = ChessBot(args.model)
    print(f"Bot model: {bot.model_path} | sims={args.sims}")
    out_dir = os.path.join(_HERE, "output_chess", "eval")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    try:
        for elo in args.elo:
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            limit = chess.engine.Limit(time=args.sf_movetime)
            wins = draws = losses = 0
            pgn_path = os.path.join(out_dir, f"vs_sf{elo}_sims{args.sims}_{stamp}.pgn")
            for g in range(args.games):
                bot_white = g % 2 == 0
                board, result = play_game(bot, engine, bot_white, args.sims, limit, args.max_plies)
                if result == "1/2-1/2":
                    draws += 1
                elif (result == "1-0") == bot_white:
                    wins += 1
                else:
                    losses += 1

                game = chess.pgn.Game.from_board(board)
                game.headers["White"] = "AlphaZero" if bot_white else f"Stockfish {elo}"
                game.headers["Black"] = f"Stockfish {elo}" if bot_white else "AlphaZero"
                game.headers["Result"] = result
                with open(pgn_path, "a") as f:
                    print(game, file=f, end="\n\n")
                print(f"  [SF {elo}] game {g + 1}/{args.games}: bot {'W' if bot_white else 'B'} "
                      f"{result} ({board.ply()} plies) | +{wins} ={draws} -{losses}", flush=True)

            score = (wins + 0.5 * draws) / args.games
            print(f"vs Stockfish {elo}: +{wins} ={draws} -{losses} | score {score:.1%} | "
                  f"performance ~{performance(elo, score):.0f}")
            print(f"  games: {pgn_path}")
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
