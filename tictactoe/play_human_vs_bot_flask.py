import os
import json
from collections import OrderedDict
import numpy as np
from glob import glob
from flask import Flask, render_template, request, jsonify, session, redirect
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
import secrets

from config import Config as cfg
from game import TicTacToe
from mcts import MonteCarloTreeSearch, Node

app = Flask(__name__)
# Cloud Run terminates TLS at its proxy; trust X-Forwarded-* so absolute URLs
# (e.g. the og:image link preview) come out as https://<public host>/...
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
# Sessions live in a signed cookie, so every worker must share one key. The
# Dockerfile runs gunicorn with --preload so this fallback is generated once in
# the master and survives worker recycles; set FLASK_SECRET_KEY when running
# more than one instance.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(16))

# Upper bound on MCTS simulations per bot move. Each simulation is a sequential
# CPU forward pass, so an unbounded value can blow past the gunicorn timeout and
# starve memory on a small Cloud Run instance.
# MCTS simulations per Bud move. Set SIMULATIONS on the server to tune strength
# against response time; rebuild the opening book at the same value.
DEFAULT_SIMULATIONS = int(os.environ.get("SIMULATIONS", "1600"))
MAX_SIMULATIONS = int(os.environ.get("MAX_SIMULATIONS", str(DEFAULT_SIMULATIONS)))

# Global model cache
_model_cache = {
    'path': None,
    'game': None,
    'mcts': None,
    'policy_value_network': None
}

def load_model():
    """
    Find the model to serve: $TICTACTOE_MODEL if set (the Docker image points it
    at deploy_model.onnx), else the best trained .pt (highest iteration number)
    that loads. Returns the model path or None if no model found.
    """
    env_path = os.environ.get("TICTACTOE_MODEL")
    if env_path:
        return env_path if os.path.exists(env_path) else None

    # Only the PyTorch path needs torch, so the ONNX image never imports it.
    import torch
    from model import NeuralNetwork
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Look for models relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "output_tictac/models")
    all_models = glob(os.path.join(models_dir, "*_best_model.pt"))
    model_path = None

    if all_models:
        # Extract iteration numbers and sort by highest first
        files_with_numbers = []
        for f in all_models:
            basename = os.path.basename(f)
            if "_best_model.pt" in basename:
                try:
                    num = int(basename.split("_")[0])
                    files_with_numbers.append((num, f))
                except ValueError:
                    continue

        if files_with_numbers:
            # Sort by iteration number (highest first)
            files_with_numbers.sort(reverse=True)

            # Try loading models starting from highest iteration until one works
            for num, model_file in files_with_numbers:
                try:
                    # Quick test: try to load state dict to check architecture
                    test_model = NeuralNetwork().to(device)
                    test_state = torch.load(model_file, map_location=device)
                    test_model.load_state_dict(test_state)
                    # If we get here, architecture matches!
                    model_path = model_file
                    print(f"Loaded model: {os.path.basename(model_file)} (iteration {num})")
                    break
                except (RuntimeError, FileNotFoundError) as e:
                    # Architecture mismatch or file error, try next
                    print(f"Skipping {os.path.basename(model_file)}: {e}")
                    continue
                finally:
                    # Clean up test model
                    if 'test_model' in locals():
                        del test_model
                    if 'test_state' in locals():
                        del test_state
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if model_path and os.path.exists(model_path):
        return model_path

    return None


def load_network(model_path):
    """A .onnx model runs on ONNX Runtime; anything else is a PyTorch state_dict."""
    if model_path.endswith(".onnx"):
        from onnx_network import OnnxValuePolicyNetwork
        return OnnxValuePolicyNetwork(model_path)
    from value_policy_function import ValuePolicyNetwork
    return ValuePolicyNetwork(model_path, use_compile=False)


# Bud's precomputed opening move and replies to every first move, made with
# build_opening_book.py using the same model and search. It's only used for games
# running at the simulation count it was built with.
# The first exchange is answered instantly instead of after a several-second search.
_book_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opening_book.json')
try:
    with open(_book_path) as f:
        OPENING_BOOK = json.load(f)
except FileNotFoundError:
    OPENING_BOOK = None
BOOK_SIMULATIONS = OPENING_BOOK['simulations'] if OPENING_BOOK else None


def book_move(state, current_player, num_simulations):
    """Return (action_index, visit_counts) from the opening book, or None."""
    if OPENING_BOOK is None or num_simulations != BOOK_SIMULATIONS:
        return None
    stones = np.flatnonzero(state)
    if len(stones) == 0 and current_player == 1:
        entry = OPENING_BOOK['empty']
    elif len(stones) == 1 and current_player == -1 and state[stones[0]] == 1:
        entry = OPENING_BOOK['replies'].get(str(int(stones[0])))
    else:
        return None
    if entry is None:
        return None
    return entry['action'], np.array(entry['visits'], dtype=float)


def search_move(state, current_player, num_simulations, mcts=None):
    """Run Bud's MCTS from an absolute board state. Returns (action_index, visit_counts)."""
    if mcts is None:
        _, mcts, _ = initialize_game()

    # Canonicalize state from bot's perspective
    node = Node(prior_prob=0, player=current_player, action_index=None)
    node.set_state(state.copy() * current_player)

    root_node = mcts.run_simulation(root_node=node, num_simulations=num_simulations, player=current_player)
    action, _, _ = mcts.select_move(node=root_node, mode="exploit", temperature=0.1)

    visit_counts = np.zeros(cfg.ACTION_SIZE)
    for k, v in root_node.children.items():
        visit_counts[k] = v.total_visits_N
    return int(np.argmax(action)), visit_counts


class CachedEvaluator:
    """Remembers network outputs by position. The search reaches the same position
    many times (move-order transpositions, and the previous move's search tree), and
    the network is deterministic, so cached answers are identical to recomputed ones."""

    def __init__(self, evaluate, max_entries=200_000):
        self.evaluate = evaluate
        self.max_entries = max_entries
        self.cache = OrderedDict()

    def __call__(self, state, player):
        key = (state * player).astype(np.int8).tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        value, policy = self.evaluate(state, player)
        policy.setflags(write=False)  # shared between callers: must never be modified
        self.cache[key] = (value, policy)
        if len(self.cache) > self.max_entries:
            self.cache.popitem(last=False)
        return value, policy


def initialize_game():
    """Initialize or return cached game components."""
    if _model_cache['game'] is not None:
        return _model_cache['game'], _model_cache['mcts'], _model_cache['policy_value_network']

    model_path = load_model()
    if model_path is None:
        raise Exception("No trained model found")

    # Initialize game components
    game = TicTacToe()
    vpn = load_network(model_path)
    cache_size = int(os.environ.get("EVAL_CACHE_SIZE", "100000"))
    policy_value_network = CachedEvaluator(vpn.get_vp, cache_size) if cache_size > 0 else vpn.get_vp
    mcts = MonteCarloTreeSearch(game, policy_value_network)

    # Cache
    _model_cache['path'] = model_path
    _model_cache['game'] = game
    _model_cache['mcts'] = mcts
    _model_cache['policy_value_network'] = policy_value_network

    return game, mcts, policy_value_network


@app.errorhandler(Exception)
def handle_unexpected_error(e):
    """Return JSON for crashes in the API routes so the page can show a proper message."""
    if isinstance(e, HTTPException):
        return e
    app.logger.exception("Unhandled error on %s", request.path)
    if request.path in ('/', '/game'):
        return "Something went wrong. Refresh the page to try again.", 500
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


@app.route('/')
def index():
    """The game page. No game is created here: the page starts one when the
    visitor picks a side or taps the board, so crawlers never start games."""
    return render_template('game.html', simulations=DEFAULT_SIMULATIONS)


@app.route('/start_game', methods=['POST'])
def start_game():
    """Initialize a new game with the provided settings."""
    try:
        # Get settings
        human_player = int(request.json.get('human_player', 1))
        num_simulations = int(request.json.get('num_simulations', DEFAULT_SIMULATIONS))
        num_simulations = max(1, min(num_simulations, MAX_SIMULATIONS))

        # Initialize game components
        game, mcts, policy_value_network = initialize_game()

        # Initialize game state in session
        session['state'] = np.zeros(cfg.ACTION_SIZE).tolist()
        session['current_player'] = 1  # X always starts
        session['game_over'] = False
        session['human_player'] = human_player
        session['num_simulations'] = num_simulations

        # Clear MCTS cache
        session['last_mcts_visit_counts'] = None
        session['last_mcts_chosen_action_index'] = None

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/game')
def game():
    """Old address of the game page."""
    return redirect('/', code=301)


@app.route('/get_state', methods=['GET'])
def get_state():
    """Get current game state."""
    if 'state' not in session:
        return jsonify({'no_game': True})

    state = np.array(session['state'])
    game, _, _ = initialize_game()

    valid_moves = game.get_valid_moves(state).tolist()
    current_player = session['current_player']
    human_player = session['human_player']
    is_human_turn = (current_player == human_player)

    result = game.win_or_draw(state)
    game_over = result is not None

    return jsonify({
        'state': session['state'],
        'current_player': current_player,
        'human_player': human_player,
        'is_human_turn': is_human_turn,
        'game_over': game_over,
        'result': result,
        'valid_moves': valid_moves,
        'num_simulations': session.get('num_simulations', DEFAULT_SIMULATIONS),
        'last_mcts_visit_counts': session.get('last_mcts_visit_counts'),
        'last_mcts_chosen_action_index': session.get('last_mcts_chosen_action_index')
    })


@app.route('/make_move', methods=['POST'])
def make_move():
    """Process human move."""
    if 'state' not in session:
        return jsonify({'error': 'No game in progress'}), 400

    if session.get('game_over', False) or session['current_player'] != session['human_player']:
        return jsonify({'success': False, 'error': 'Not your turn'}), 400

    try:
        action_index = int((request.get_json(silent=True) or {}).get('action_index'))
    except (TypeError, ValueError):
        return jsonify({'success': False, 'error': 'Invalid move'}), 400
    if not 0 <= action_index < cfg.ACTION_SIZE:
        return jsonify({'success': False, 'error': 'Invalid move'}), 400

    state = np.array(session['state'])
    game, _, _ = initialize_game()

    # Validate move
    valid_moves = game.get_valid_moves(state)
    if valid_moves[action_index] != 1:
        return jsonify({'success': False, 'error': 'Invalid move'}), 400

    # Make move
    state[action_index] = session['current_player']
    session['state'] = state.tolist()

    # Check for game end
    result = game.win_or_draw(state)
    if result is not None:
        session['game_over'] = True
        return jsonify({
            'success': True,
            'game_over': True,
            'result': result
        })

    # Switch player
    session['current_player'] *= -1

    return jsonify({'success': True, 'game_over': False})


@app.route('/bot_move', methods=['POST'])
def bot_move():
    """Process bot move."""
    if 'state' not in session:
        return jsonify({'error': 'No game in progress'}), 400

    if session.get('game_over', False):
        return jsonify({'error': 'Game is over'}), 400

    if session['current_player'] == session['human_player']:
        return jsonify({'success': False, 'error': 'Not the bot\'s turn'}), 400

    state = np.array(session['state'])
    current_player = session['current_player']
    num_simulations = int(session.get('num_simulations', DEFAULT_SIMULATIONS))
    num_simulations = max(1, min(num_simulations, MAX_SIMULATIONS))

    game, _, _ = initialize_game()

    move = book_move(state, current_player, num_simulations)
    if move is None:
        move = search_move(state, current_player, num_simulations)
    action_index, visit_counts = move

    # Store MCTS data for heatmap
    session['last_mcts_visit_counts'] = visit_counts.tolist()
    session['last_mcts_chosen_action_index'] = int(action_index)

    # Get top moves
    top_indices = np.argsort(visit_counts)[::-1][:3].tolist()
    top_moves = []
    for idx in top_indices:
        if visit_counts[idx] > 0:
            row, col = idx // 9, idx % 9
            top_moves.append({
                'row': int(row),
                'col': int(col),
                'visits': int(visit_counts[idx])
            })

    # Make move
    state[action_index] = current_player
    session['state'] = state.tolist()

    # Check for game end
    result = game.win_or_draw(state)
    if result is not None:
        session['game_over'] = True
        return jsonify({
            'success': True,
            'action_index': int(action_index),
            'top_moves': top_moves,
            'game_over': True,
            'result': result
        })

    # Switch player
    session['current_player'] *= -1

    return jsonify({
        'success': True,
        'action_index': int(action_index),
        'top_moves': top_moves,
        'game_over': False
    })


# Load the model at import time so the first visitor doesn't pay for it (and,
# with gunicorn --preload, it's loaded once and shared by forked workers).
try:
    initialize_game()
except Exception as e:
    print(f"Model preload failed, will retry on first request: {e}")


if __name__ == '__main__':
    port = int(os.environ.get("PORT", "5001"))
    app.run(debug=True, host='0.0.0.0', port=port)
