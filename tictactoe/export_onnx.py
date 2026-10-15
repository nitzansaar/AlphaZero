#!/usr/bin/env python3
"""
export_onnx.py — Convert a Gomoku state_dict .pt to ONNX for torch-free serving.

The web app / Docker image run the network with ONNX Runtime
(onnx_network.py) so the serving image doesn't need PyTorch. The exported
graph has a dynamic batch dimension:

    input   "planes"         float32 (batch, 3, 9, 9)  (game.board_to_canonical_3d)
    outputs "value"          float32 (batch, 1)        tanh, side to move
            "policy_logits"  float32 (batch, 81)

Denormal weights (|w| < float32 tiny, left by weight decay; 85% of
31_best_model.pt) are flushed to zero: they don't change the outputs, but x86
CPUs process denormals in slow microcode, which made Cloud Run ~5x slower.
The ONNX model is checked against the original PyTorch model on random
positions before it is written; the file is only replaced if the check passes.

Usage:
    python export_onnx.py [<state_dict.pt>] [<output.onnx>]
    # defaults: highest output_tictac/models/<n>_best_model.pt -> deploy_model.onnx
"""
import glob
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import Config as cfg
from game import board_to_canonical_3d
from model import NeuralNetwork

_HERE = os.path.dirname(os.path.abspath(__file__))
OPSET = 18
VALUE_ATOL = 1e-5
LOGITS_RTOL = 1e-5


def latest_model():
    best = None
    for f in glob.glob(os.path.join(_HERE, cfg.SAVE_MODEL_PATH, "*_best_model.pt")):
        prefix = os.path.basename(f).split("_")[0]
        if prefix.isdigit() and (best is None or int(prefix) > best[0]):
            best = (int(prefix), f)
    return best[1] if best else None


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
    dummy = torch.zeros(2, 3, 9, 9)
    batch = torch.export.Dim("batch", min=1, max=4096)
    program = torch.onnx.export(
        model, (dummy,), dynamo=True, opset_version=OPSET,
        input_names=["planes"], output_names=["value", "policy_logits"],
        dynamic_shapes={"x": {0: batch}})
    program.optimize()
    program.save(path, external_data=False)


def random_positions(n, seed=0):
    """Random boards with 0-60 stones, black (1) and white (-1) alternating."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        stones = int(rng.integers(0, 61))
        state = np.zeros(cfg.ACTION_SIZE)
        squares = rng.permutation(cfg.ACTION_SIZE)[:stones]
        state[squares[0::2]] = 1
        state[squares[1::2]] = -1
        player = 1 if stones % 2 == 0 else -1
        out.append(board_to_canonical_3d(state, player))
    return np.stack(out)


def verify(model, path, batch_sizes=(1, 3, 64)):
    """Compare ONNX Runtime with PyTorch. Returns (max |value diff|, max |logit diff|, max |logit|)."""
    onnx.checker.check_model(path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x_all = random_positions(sum(batch_sizes))
    worst_v = worst_p = scale = 0.0
    start = 0
    for n in batch_sizes:
        x = x_all[start:start + n]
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
    state_path = sys.argv[1] if len(sys.argv) > 1 else latest_model()
    output_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "deploy_model.onnx")
    if not state_path or state_path.endswith(".onnx"):
        sys.exit(f"Need a state_dict .pt to export (got {state_path!r})")

    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    raw = {k.replace("_orig_mod.", ""): v for k, v in raw.items()}
    model = NeuralNetwork()
    model.load_state_dict(raw)
    model.eval()
    flushed, n_denormal = flush_denormals(raw)
    export_model = NeuralNetwork()
    export_model.load_state_dict(flushed)
    export_model.eval()
    n_params = sum(v.numel() for v in raw.values())
    print(f"Flushed {n_denormal}/{n_params} denormal weights to zero")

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


if __name__ == "__main__":
    main()
