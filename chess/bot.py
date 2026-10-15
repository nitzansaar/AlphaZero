"""
Playing interface around the trained network + Python MCTS, shared by the
web app (play_human_vs_bot_flask.py) and eval_vs_stockfish.py.

    bot = ChessBot()                      # latest {n}_best_model.pt
    move, info = bot.choose_move(board, num_simulations=400)

The model is chosen by $CHESS_MODEL if set, else the highest-numbered
{n}_best_model.pt in SAVE_MODEL_PATH (relative to this file). A .onnx model
(export_onnx.py) runs on ONNX Runtime; anything else is a PyTorch state_dict.
Each backend is imported only when used, so serving ONNX never imports torch.
"""
import glob
import os

import numpy as np

from config import Config as cfg
from game import ChessGame
from mcts import MonteCarloTreeSearch
import encoding

_HERE = os.path.dirname(os.path.abspath(__file__))


def find_latest_model():
    env = os.environ.get("CHESS_MODEL")
    if env:
        return env
    best = None
    for f in glob.glob(os.path.join(_HERE, cfg.SAVE_MODEL_PATH, "*_best_model.pt")):
        prefix = os.path.basename(f).split("_")[0]
        if prefix.lstrip("-").isdigit() and (best is None or int(prefix) > best[0]):
            best = (int(prefix), f)
    return best[1] if best else None


def load_network(model_path):
    if model_path.endswith(".onnx"):
        from onnx_network import OnnxValuePolicyNetwork
        return OnnxValuePolicyNetwork(model_path)
    from value_policy_function import ValuePolicyNetwork
    return ValuePolicyNetwork(model_path, use_compile=False)


class ChessBot:
    def __init__(self, model_path=None):
        self.model_path = model_path or find_latest_model()
        if self.model_path is None:
            raise FileNotFoundError(
                f"No *_best_model.pt in {os.path.join(_HERE, cfg.SAVE_MODEL_PATH)} "
                "and $CHESS_MODEL is not set")
        self.network = load_network(self.model_path)
        self.game = ChessGame()
        self.mcts = MonteCarloTreeSearch(self.game, self.network.get_vp)

    def choose_move(self, board, num_simulations=400, top_k=5):
        """Pick a move for the side to move.

        num_simulations=0 plays the raw policy argmax (no search).
        Returns (chess.Move, info) where info has:
          value      network/search value for the side to move, in [-1, 1]
          top_moves  [{"uci", "san", "visits" or "prior"}] best candidates
        """
        value, policy = self.network.get_vp(board)

        if num_simulations <= 0:
            moves = encoding.legal_move_index_map(board)
            ranked = sorted(moves, key=lambda i: policy[i], reverse=True)
            top = [{"uci": moves[i].uci(), "san": board.san(moves[i]),
                    "prior": float(policy[i])} for i in ranked[:top_k]]
            return moves[ranked[0]], {"value": float(value), "top_moves": top}

        root = self.mcts.make_root(board.copy())
        self.mcts.run_simulation(root, num_simulations=num_simulations, add_noise=False)
        _, child, _ = self.mcts.select_move(root, temperature=0)

        moves = encoding.legal_move_index_map(board)
        ranked = sorted(root.children.items(), key=lambda kv: kv[1].total_visits_N, reverse=True)
        top = [{"uci": moves[i].uci(), "san": board.san(moves[i]),
                "visits": int(c.total_visits_N)} for i, c in ranked[:top_k]]
        # Root Q is accumulated from the root mover's own perspective.
        search_value = root.mean_action_value_Q if root.total_visits_N else value
        return moves[child.action_index], {"value": float(search_value), "top_moves": top}


def value_to_white_win_prob(value, white_to_move):
    v = value if white_to_move else -value
    return float(np.clip((v + 1) / 2, 0.0, 1.0))
