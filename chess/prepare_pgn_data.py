"""
Convert PGN game databases (e.g. Lichess) into compact supervised-training shards.

    python prepare_pgn_data.py lichess_elite_2024-01.pgn lichess_elite_2024-02.zip \
        --out output_chess/supervised --min-elo 2200 --workers 8

Accepts .pgn, .pgn.zst (needs `pip install zstandard`), .pgn.bz2 and .zip
(every .pgn inside). Every position of every accepted game becomes one sample:

    packed    (N, 144) uint8  np.packbits of input planes 0-17 (all binary)
    halfmove  (N,)     uint8  halfmove clock (plane 18 = halfmove / 100)
    move      (N,)     int16  index of the move actually played (policy target)
    value     (N,)     int8   game result from the side-to-move's view (+1/0/-1)

~150 bytes/position instead of ~19 KB for dense float planes + policy. Games
are split into train/val deterministically by a hash of their movetext, so
re-running on the same files reproduces the same split.

Shards are written as {train,val}_XXXXX.npz in --out; pretrain_supervised.py
reads them.
"""
import argparse
import bz2
import io
import os
import shutil
import subprocess
import sys
import time
import zipfile
import zlib
from multiprocessing import Pool

import chess
import chess.pgn
import numpy as np

import encoding

NUM_BINARY_PLANES = 18  # planes 0-17 are 0/1; plane 18 is the halfmove clock
PACKED_BYTES = NUM_BINARY_PLANES * 64 // 8  # 144

_RESULT_TO_WHITE_VALUE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
_BAD_TERMINATIONS = {"Abandoned", "Rules infraction", "Unterminated"}


# ----------------------------------------------------------------------------
# Input streaming: split raw PGN text into per-game strings
# ----------------------------------------------------------------------------
def _open_text_streams(path):
    """Yield text streams for a PGN path (handles - / .zst / .bz2 / .zip)."""
    if path == "-":
        yield io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    elif path.endswith(".zst"):
        # The zstd CLI decompresses in its own process, much faster than Python.
        if shutil.which("zstd"):
            proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
            yield io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")
            proc.stdout.close()
            proc.wait()
            return
        try:
            import zstandard
        except ImportError:
            sys.exit("Reading .zst requires the zstd CLI or: pip install zstandard")
        fh = open(path, "rb")
        reader = zstandard.ZstdDecompressor().stream_reader(fh)
        yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        fh.close()
    elif path.endswith(".bz2"):
        yield bz2.open(path, "rt", encoding="utf-8", errors="replace")
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".pgn"):
                    with zf.open(name) as raw:
                        yield io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            yield fh


def iter_game_texts(paths, opts, stats):
    """Yield the raw text of each game that passes the header filters.

    Headers are checked here, before the expensive full parse in the workers:
    on a full Lichess month only a few percent of games pass, so rejected games
    never get shipped to a worker. Rejections are tallied into `stats`.
    """
    for path in paths:
        for stream in _open_text_streams(path):
            lines = []
            headers = {}
            in_moves = False

            def finish():
                stats["games_seen"] = stats.get("games_seen", 0) + 1
                reason = _accept_headers(headers, opts)
                if reason is None:
                    return "".join(lines)
                stats[reason] = stats.get(reason, 0) + 1
                return None

            for line in stream:
                if line.startswith("["):
                    if in_moves:
                        text = finish()
                        if text is not None:
                            yield text
                        lines = []
                        headers = {}
                        in_moves = False
                    space = line.find(" ")
                    if space > 1:
                        headers[line[1:space]] = line[space + 1:].strip().rstrip("]").strip('"')
                elif line.strip():
                    in_moves = True
                lines.append(line)
            if lines and in_moves:
                text = finish()
                if text is not None:
                    yield text


def iter_chunks(paths, chunk_size, opts, stats):
    chunk = []
    for text in iter_game_texts(paths, opts, stats):
        chunk.append(text)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


# ----------------------------------------------------------------------------
# Worker: parse + filter games, encode positions
# ----------------------------------------------------------------------------
def _elo(headers, key):
    try:
        return int(headers.get(key, ""))
    except ValueError:
        return None


def _accept_headers(headers, opts):
    """Return a rejection reason, or None if the game passes the filters."""
    if headers.get("Variant", "Standard") not in ("Standard", "Chess", ""):
        return "variant"
    if headers.get("Result") not in _RESULT_TO_WHITE_VALUE:
        return "result"
    if headers.get("Termination") in _BAD_TERMINATIONS:
        return "termination"
    if opts["min_elo"] > 0:
        we, be = _elo(headers, "WhiteElo"), _elo(headers, "BlackElo")
        if we is None or be is None or min(we, be) < opts["min_elo"]:
            return "elo"
    if opts["min_base_time"] > 0:
        tc = headers.get("TimeControl", "-")
        if tc not in ("-", "?", ""):
            try:
                base, inc = (tc.split("+") + ["0"])[:2]
                # Lichess's own speed estimate: base + 40 * increment.
                if int(base) + 40 * int(inc) < opts["min_base_time"]:
                    return "time_control"
            except ValueError:
                return "time_control"
    return None


def _encode_game(game, white_value):
    """Encode every position of the main line. Returns list of tuples."""
    board = game.board()
    samples = []
    for move in game.mainline_moves():
        if not board.is_legal(move):
            break
        planes = encoding.board_to_planes(board)
        packed = np.packbits(planes[:NUM_BINARY_PLANES].astype(np.uint8).reshape(-1))
        stm_value = white_value if board.turn == chess.WHITE else -white_value
        samples.append((
            packed,
            min(board.halfmove_clock, 255),
            encoding.move_to_index(move, board),
            stm_value,
        ))
        board.push(move)
    return samples


def _empty_arrays():
    return {"packed": [], "halfmove": [], "move": [], "value": []}


def process_chunk(args):
    texts, opts = args
    out = {"train": _empty_arrays(), "val": _empty_arrays()}
    stats = {"games_used": 0}

    for text in texts:
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            stats["parse"] = stats.get("parse", 0) + 1
            continue
        reason = _accept_headers(game.headers, opts)
        if reason is None and game.errors:
            reason = "parse"
        if reason is not None:
            stats[reason] = stats.get(reason, 0) + 1
            continue

        samples = _encode_game(game, _RESULT_TO_WHITE_VALUE[game.headers["Result"]])
        if len(samples) < opts["min_plies"]:
            stats["too_short"] = stats.get("too_short", 0) + 1
            continue

        split = "val" if zlib.crc32(text.encode()) % 1000 < opts["val_permille"] else "train"
        dst = out[split]
        for packed, hm, mv, val in samples:
            dst["packed"].append(packed)
            dst["halfmove"].append(hm)
            dst["move"].append(mv)
            dst["value"].append(val)
        stats["games_used"] += 1

    result = {}
    for split, arrs in out.items():
        n = len(arrs["move"])
        result[split] = {
            "packed": np.stack(arrs["packed"]) if n else np.zeros((0, PACKED_BYTES), np.uint8),
            "halfmove": np.asarray(arrs["halfmove"], dtype=np.uint8),
            "move": np.asarray(arrs["move"], dtype=np.int16),
            "value": np.asarray(arrs["value"], dtype=np.int8),
        }
    return result, stats


# ----------------------------------------------------------------------------
# Shard writer
# ----------------------------------------------------------------------------
class ShardWriter:
    def __init__(self, out_dir, prefix, shard_size):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.buffers = []
        self.buffered = 0
        self.total = 0
        existing = [f for f in os.listdir(out_dir) if f.startswith(prefix + "_")]
        self.next_index = len(existing)

    def add(self, arrays):
        n = len(arrays["move"])
        if n == 0:
            return
        self.buffers.append(arrays)
        self.buffered += n
        self.total += n
        if self.buffered >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.buffers:
            return
        merged = {k: np.concatenate([b[k] for b in self.buffers]) for k in self.buffers[0]}
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.next_index:05d}.npz")
        tmp = path + ".tmp.npz"
        np.savez(tmp, **merged)
        os.replace(tmp, path)
        self.next_index += 1
        self.buffers = []
        self.buffered = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="PGN files (.pgn/.pgn.zst/.pgn.bz2/.zip)")
    parser.add_argument("--out", default="output_chess/supervised")
    parser.add_argument("--min-elo", type=int, default=2200,
                        help="both players must be rated at least this (0 = no filter)")
    parser.add_argument("--min-base-time", type=int, default=180,
                        help="skip games faster than this many seconds (base + 40*inc); "
                             "default 180 excludes bullet")
    parser.add_argument("--min-plies", type=int, default=10)
    parser.add_argument("--val-permille", type=int, default=5,
                        help="games per 1000 held out for validation (default 0.5%%)")
    parser.add_argument("--shard-size", type=int, default=2_000_000,
                        help="positions per output shard")
    parser.add_argument("--max-games", type=int, default=0, help="stop after N games pass the filters (0 = all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--chunk-games", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    opts = {
        "min_elo": args.min_elo,
        "min_base_time": args.min_base_time,
        "min_plies": args.min_plies,
        "val_permille": args.val_permille,
    }
    writers = {
        "train": ShardWriter(args.out, "train", args.shard_size),
        "val": ShardWriter(args.out, "val", args.shard_size),
    }

    totals = {}      # worker stats (main thread only)
    prefilter = {}   # header-filter stats (written by the pool's feeder thread)
    start = time.time()
    last_report = start

    def chunks():
        seen = 0
        for chunk in iter_chunks(args.inputs, args.chunk_games, opts, prefilter):
            if args.max_games:
                chunk = chunk[: args.max_games - seen]
            seen += len(chunk)
            yield chunk, opts
            if args.max_games and seen >= args.max_games:
                return

    with Pool(args.workers) as pool:
        for result, stats in pool.imap_unordered(process_chunk, chunks()):
            for split, arrays in result.items():
                writers[split].add(arrays)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v

            now = time.time()
            if now - last_report > 10:
                last_report = now
                seen = prefilter.get("games_seen", 0)
                rate = seen / (now - start)
                print(f"[{now - start:7.0f}s] games seen {seen:,} "
                      f"used {totals['games_used']:,} | positions "
                      f"train {writers['train'].total:,} val {writers['val'].total:,} "
                      f"| {rate:,.0f} games/s", flush=True)

    for w in writers.values():
        w.flush()

    elapsed = time.time() - start
    print("\nDone in {:.0f}s".format(elapsed))
    print(f"  train positions: {writers['train'].total:,}")
    print(f"  val positions:   {writers['val'].total:,}")
    for k, v in prefilter.items():
        totals[k] = totals.get(k, 0) + v
    print("  game counts:", ", ".join(f"{k}={v:,}" for k, v in sorted(totals.items())))
    print(f"  shards in: {args.out}")


if __name__ == "__main__":
    main()
