"""Precompute the bot's first move and its replies to every first move by black.

The web app answers these positions from opening_book.json instead of running
a several-second search, so a new game's first exchange is instant. Re-run this
whenever the deployed model, the search, or the simulation count changes, with
SIMULATIONS set to the value the server will use:

    SIMULATIONS=1600 python build_opening_book.py
"""
import json
import os

import numpy as np

from play_human_vs_bot_flask import DEFAULT_SIMULATIONS as BOOK_SIMULATIONS, load_model, search_move
from config import Config as cfg


def entry(state, current_player):
    action, visits = search_move(state, current_player, BOOK_SIMULATIONS)
    return {'action': action, 'visits': visits.astype(int).tolist()}


def main():
    book = {
        'model': os.path.basename(load_model()),
        'simulations': BOOK_SIMULATIONS,
        # The bot plays black on an empty board
        'empty': entry(np.zeros(cfg.ACTION_SIZE), 1),
        # The bot plays white, replying to black's first stone at each square
        'replies': {},
    }
    for idx in range(cfg.ACTION_SIZE):
        state = np.zeros(cfg.ACTION_SIZE)
        state[idx] = 1
        book['replies'][str(idx)] = entry(state, -1)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opening_book.json')
    with open(out, 'w') as f:
        json.dump(book, f, separators=(',', ':'))
    print(f"Wrote {out}: opening move {book['empty']['action']}, {len(book['replies'])} replies")


if __name__ == '__main__':
    main()
