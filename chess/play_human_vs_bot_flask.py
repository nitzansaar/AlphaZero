"""
Play chess against the trained AlphaZero bot in the browser.

    python play_human_vs_bot_flask.py          # http://localhost:5002

Game state lives in the Flask session as a list of UCI moves; the board is
rebuilt by replaying them on each request (cheap, and keeps repetition
history for draw detection). Model selection: see bot.find_latest_model.
"""
import os
import random
import secrets
import threading

import chess
from flask import Flask, jsonify, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix

from bot import ChessBot, value_to_white_win_prob

app = Flask(__name__)
# Cloud Run terminates TLS at its proxy; trust X-Forwarded-* so absolute URLs
# (the og:image link preview) come out as https://<public host>/...
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(16))

# Each simulation is a sequential CPU forward pass; cap it so a request can't
# blow past the gunicorn timeout on a small Cloud Run instance.
MAX_SIMULATIONS = int(os.environ.get("MAX_SIMULATIONS", "1600"))
DEFAULT_SIMULATIONS = 400

_bot = None
_bot_lock = threading.Lock()


def get_bot():
    global _bot
    with _bot_lock:
        if _bot is None:
            _bot = ChessBot()
        return _bot


# With gunicorn --preload this loads the model once in the master, before the
# port opens; workers (including max-requests recycles) fork with it loaded.
if os.environ.get("PRELOAD_MODEL") == "1":
    get_bot()


def current_board():
    board = chess.Board()
    for uci in session.get("moves", []):
        board.push_uci(uci)
    return board


def game_result(board):
    if not board.is_game_over(claim_draw=True):
        return None
    outcome = board.outcome(claim_draw=True)
    reason = outcome.termination.name.replace("_", " ").lower()
    if outcome.winner is None:
        return {"winner": None, "text": f"Draw ({reason})"}
    winner = "white" if outcome.winner == chess.WHITE else "black"
    return {"winner": winner, "text": f"{winner.capitalize()} wins ({reason})"}


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material(board, color):
    return sum(v * len(board.pieces(pt, color)) for pt, v in PIECE_VALUES.items())


def state_payload(board, extra=None):
    san_moves = []
    # Pieces each side has taken, as piece letters, cheapest first.
    captured = {"white": [], "black": []}
    replay = chess.Board()
    for move in board.move_stack:
        san_moves.append(replay.san(move))
        if replay.is_capture(move):
            taken = (chess.PAWN if replay.is_en_passant(move)
                     else replay.piece_type_at(move.to_square))
            captured["white" if replay.turn == chess.WHITE else "black"].append(taken)
        replay.push(move)
    captured = {side: [chess.piece_symbol(pt) for pt in sorted(types)]
                for side, types in captured.items()}

    human_color = session.get("human_color", "white")
    human_to_move = (board.turn == chess.WHITE) == (human_color == "white")
    result = game_result(board)
    payload = {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "human_color": human_color,
        "human_to_move": human_to_move and result is None,
        "legal_moves": [m.uci() for m in board.legal_moves] if result is None else [],
        "last_move": board.peek().uci() if board.move_stack else None,
        "in_check": board.is_check(),
        "san_moves": san_moves,
        "captured": captured,
        # Material on the board, White minus Black (counts promotions).
        "material_diff": material(board, chess.WHITE) - material(board, chess.BLACK),
        "result": result,
        "num_simulations": session.get("num_simulations", DEFAULT_SIMULATIONS),
        "white_win_prob": session.get("white_win_prob"),
        "top_moves": session.get("top_moves", []),
    }
    if extra:
        payload.update(extra)
    return payload


@app.route("/")
def index():
    return render_template("chess.html")


@app.route("/new_game", methods=["POST"])
def new_game():
    data = request.get_json(silent=True) or {}
    color = data.get("color", "white")
    if color not in ("white", "black"):
        color = random.choice(["white", "black"])
    sims = int(data.get("num_simulations", DEFAULT_SIMULATIONS))

    session["moves"] = []
    session["human_color"] = color
    session["num_simulations"] = max(0, min(sims, MAX_SIMULATIONS))
    session["white_win_prob"] = None
    session["top_moves"] = []
    return jsonify(state_payload(chess.Board()))


@app.route("/state")
def state():
    return jsonify(state_payload(current_board()))


@app.route("/move", methods=["POST"])
def move():
    board = current_board()
    payload = request.get_json(silent=True) or {}
    try:
        mv = chess.Move.from_uci(payload.get("uci", ""))
    except ValueError:
        return jsonify({"error": "Malformed move"}), 400
    if not state_payload(board)["human_to_move"]:
        return jsonify({"error": "Not your turn"}), 400
    if mv not in board.legal_moves:
        return jsonify({"error": "Illegal move"}), 400

    board.push(mv)
    session["moves"] = session.get("moves", []) + [mv.uci()]
    return jsonify(state_payload(board))


@app.route("/bot_move", methods=["POST"])
def bot_move():
    board = current_board()
    if game_result(board) is not None:
        return jsonify({"error": "Game is over"}), 400
    if state_payload(board)["human_to_move"]:
        return jsonify({"error": "It is the human's turn"}), 400

    try:
        bot = get_bot()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500

    sims = session.get("num_simulations", DEFAULT_SIMULATIONS)
    with _bot_lock:
        mv, info = bot.choose_move(board, num_simulations=sims)

    session["white_win_prob"] = value_to_white_win_prob(info["value"], board.turn == chess.WHITE)
    session["top_moves"] = info["top_moves"]
    board.push(mv)
    session["moves"] = session.get("moves", []) + [mv.uci()]
    return jsonify(state_payload(board))


@app.route("/undo", methods=["POST"])
def undo():
    """Take back to the human's previous turn (usually two plies)."""
    moves = session.get("moves", [])
    human_white = session.get("human_color", "white") == "white"
    while moves:
        moves = moves[:-1]
        white_to_move = len(moves) % 2 == 0
        if white_to_move == human_white:
            break
    session["moves"] = moves
    session["top_moves"] = []
    return jsonify(state_payload(current_board()))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5002"))
    app.run(debug=True, host="0.0.0.0", port=port)
