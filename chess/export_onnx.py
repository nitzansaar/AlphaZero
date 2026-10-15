#!/usr/bin/env python3
"""
export_onnx.py — Convert a chess state_dict .pt to ONNX for torch-free serving.

The web app / Docker image run the network with ONNX Runtime
(onnx_network.py) so the serving image doesn't need PyTorch. The exported
graph has a dynamic batch dimension:

    input   "planes"         float32 (batch, 19, 8, 8)
    outputs "value"          float32 (batch, 1)     tanh, side to move
            "policy_logits"  float32 (batch, 4672)

Denormal weights (|w| < float32 tiny, e.g. left by weight decay) are flushed
to zero: they don't change the outputs, but x86 CPUs process denormals in
slow microcode (the Gomoku model ran ~10x slower on Cloud Run until flushed).
The ONNX model is checked against the original PyTorch model on random legal
positions before it is written; the file is only replaced if the check passes.

Usage:
    python export_onnx.py [<state_dict.pt>] [<output.onnx>]
    # defaults: latest output_chess/models/<n>_best_model.pt -> deploy_model.onnx
"""
import os
import sys
import tempfile

import chess
import numpy as np
import onnx
import onnxruntime as ort
import torch

from bot import find_latest_model
from config import Config as cfg
from model import NeuralNetwork
import encoding

_HERE = os.path.dirname(os.path.abspath(__file__))
OPSET = 18
# float32 results differ slightly between conv implementations; 15 residual
# blocks accumulate ~1e-5 relative error, so bound logits relative to scale.
VALUE_ATOL = 1e-4
LOGITS_RTOL = 1e-4


def flush_denormals(state_dict):
    """Zero float32 weights below the smallest normal float. Returns (state_dict, count)."""
    tiny = torch.finfo(torch.float32).tiny
    out, count = {}, 0
    for k, v in state_dict.items():
        if v.dtype == torch.float32:
            small = (v != 0) & (v.abs() < tiny)
            count += int(small.sum())
            v = torch.where(small, torch.zeros_like(v), v)
        out[k] = v
    return out, count


def export(model, path):
    dummy = torch.zeros(2, cfg.NUM_INPUT_PLANES, 8, 8)
    batch = torch.export.Dim("batch", min=1, max=4096)
    program = torch.onnx.export(
        model, (dummy,), dynamo=True, opset_version=OPSET,
        input_names=["planes"], output_names=["value", "policy_logits"],
        dynamic_shapes={"x": {0: batch}})
    program.optimize()
    program.save(path, external_data=False)


def random_positions(n, seed=0):
    """Positions from random legal play, 0-120 plies deep."""
    rng = np.random.default_rng(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(int(rng.integers(0, 121))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        if not board.is_game_over():
            boards.append(board)
    return boards


def verify(model, path, batch_sizes=(1, 3, 32)):
    """Compare ONNX Runtime with PyTorch on real positions.

    Returns (max |value diff|, max |logit diff|, max |logit|).
    """
    onnx.checker.check_model(path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    boards = random_positions(sum(batch_sizes))
    worst_v = worst_p = scale = 0.0
    start = 0
    for n in batch_sizes:
        x = np.stack([encoding.board_to_planes(b) for b in boards[start:start + n]])
        start += n
        with torch.no_grad():
            tv, tp = (t.numpy() for t in model(torch.from_numpy(x)))
        ov, op = sess.run(None, {"planes": x})
        assert ov.shape == (n, 1) and op.shape == (n, cfg.ACTION_SIZE), (ov.shape, op.shape)
        worst_v = max(worst_v, float(np.abs(tv - ov).max()))
        worst_p = max(worst_p, float(np.abs(tp - op).max()))
        scale = max(scale, float(np.abs(tp).max()))
    return worst_v, worst_p, scale


def main():
    if len(sys.argv) > 3 or any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip(), file=sys.stderr)
        sys.exit(1)
    state_path = sys.argv[1] if len(sys.argv) > 1 else find_latest_model()
    output_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "deploy_model.onnx")
    if not state_path or state_path.endswith(".onnx"):
        sys.exit(f"Need a state_dict .pt to export (got {state_path!r})")

    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    model = NeuralNetwork.from_state_dict(raw).eval()
    flushed, n_denormal = flush_denormals(raw)
    export_model = NeuralNetwork.from_state_dict(flushed).eval()
    print(f"Flushed {n_denormal}/{sum(v.numel() for v in raw.values())} denormal weights to zero")

    # Write next to the destination, then rename, so a failed export or check
    # never leaves a broken model where the server expects one.
    fd, tmp_path = tempfile.mkstemp(suffix=".onnx", dir=os.path.dirname(os.path.abspath(output_path)))
    os.close(fd)
    try:
        export(export_model, tmp_path)
        dv, dp, scale = verify(model, tmp_path)  # against the original weights
        print(f"max |diff| vs PyTorch: value {dv:.2e}, policy logits {dp:.2e} "
              f"(max |logit| {scale:.1f})")
        if dv > VALUE_ATOL or dp > LOGITS_RTOL * max(scale, 1.0):
            sys.exit(f"ONNX output differs from PyTorch beyond tolerance; not writing {output_path}")
        os.chmod(tmp_path, 0o644)  # mkstemp creates 0600
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"Saved ONNX model ({size_mb:.1f} MB, opset {OPSET}) to: {output_path}")
    print(f"  Source       : {state_path}")
    print(f"  Input        : planes (batch, {cfg.NUM_INPUT_PLANES}, 8, 8)")
    print(f"  Outputs      : value (batch, 1), policy_logits (batch, {cfg.ACTION_SIZE})")


if __name__ == "__main__":
    main()
