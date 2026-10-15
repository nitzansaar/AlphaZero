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

--int8 also quantizes the model (static, per-channel int8 weights and uint8
activations, calibrated on positions from the network's own play). On Cloud
Run's Xeons a forward pass drops from ~10 ms to ~2.2 ms, at a small cost in
accuracy: it's checked against the float model (value error, top policy move
agreement) before it is written. The Docker image serves the int8 model.

Usage:
    python export_onnx.py [--int8] [<state_dict.pt>] [<output.onnx>]
    # defaults: latest output_chess/models/<n>_best_model.pt ->
    #           deploy_model.onnx (deploy_model_int8.onnx with --int8)
"""
import argparse
import os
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
# int8 vs float, on positions from the network's own play.
INT8_VALUE_MAE = 0.05
INT8_TOP1_AGREEMENT = 0.90
CALIBRATION_POSITIONS = 512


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


def sampled_positions(network, n, seed=0, max_plies=160):
    """Positions from games where each move is sampled from the policy."""
    rng = np.random.default_rng(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(int(rng.integers(1, max_plies))):
            if board.is_game_over():
                break
            _, policy = network.get_vp(board)
            moves = encoding.legal_move_index_map(board)
            idx = list(moves)
            p = policy[idx] / policy[idx].sum()
            board.push(moves[idx[int(rng.choice(len(idx), p=p))]])
            if not board.is_game_over() and rng.random() < 0.08:
                boards.append(board.copy())
                if len(boards) >= n:
                    break
    return boards


def quantize_int8(float_path, out_path):
    """Static int8 quantization of float_path, calibrated on self-play positions."""
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from onnx_network import OnnxValuePolicyNetwork

    boards = sampled_positions(OnnxValuePolicyNetwork(float_path), CALIBRATION_POSITIONS, seed=1)
    x = np.stack([encoding.board_to_planes(b) for b in boards])

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([{"planes": x[i:i + 16]} for i in range(0, len(x), 16)])

        def get_next(self):
            return next(self.batches, None)

    pre_path = out_path + ".pre.onnx"
    try:
        quant_pre_process(float_path, pre_path, skip_symbolic_shape=True)
        quantize_static(pre_path, out_path, Reader(), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8)
    finally:
        if os.path.exists(pre_path):
            os.remove(pre_path)


def verify_int8(float_path, int8_path, n=300):
    """Returns (mean |value diff|, top-1 legal policy move agreement) vs the float model."""
    from onnx_network import OnnxValuePolicyNetwork

    boards = sampled_positions(OnnxValuePolicyNetwork(float_path), n, seed=2)
    x = np.stack([encoding.board_to_planes(b) for b in boards])
    legal = np.stack([encoding.legal_policy_mask(b) for b in boards]) > 0
    fv, fp = ort.InferenceSession(float_path).run(None, {"planes": x})
    qv, qp = ort.InferenceSession(int8_path).run(None, {"planes": x})
    top_f = np.where(legal, fp, -np.inf).argmax(1)
    top_q = np.where(legal, qp, -np.inf).argmax(1)
    return float(np.abs(fv - qv).mean()), float((top_f == top_q).mean())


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state_path", nargs="?", help="state_dict .pt (default: latest *_best_model.pt)")
    ap.add_argument("output_path", nargs="?", help="output .onnx")
    ap.add_argument("--int8", action="store_true", help="also quantize to int8")
    args = ap.parse_args()
    state_path = args.state_path or find_latest_model()
    default_name = "deploy_model_int8.onnx" if args.int8 else "deploy_model.onnx"
    output_path = args.output_path or os.path.join(_HERE, default_name)
    if not state_path or state_path.endswith(".onnx"):
        raise SystemExit(f"Need a state_dict .pt to export (got {state_path!r})")

    raw = torch.load(state_path, map_location="cpu", weights_only=True)
    model = NeuralNetwork.from_state_dict(raw).eval()
    flushed, n_denormal = flush_denormals(raw)
    export_model = NeuralNetwork.from_state_dict(flushed).eval()
    print(f"Flushed {n_denormal}/{sum(v.numel() for v in raw.values())} denormal weights to zero")

    # Write next to the destination, then rename, so a failed export or check
    # never leaves a broken model where the server expects one.
    out_dir = os.path.dirname(os.path.abspath(output_path))
    tmp_paths = []
    for _ in range(2):
        fd, p = tempfile.mkstemp(suffix=".onnx", dir=out_dir)
        os.close(fd)
        tmp_paths.append(p)
    float_path, int8_path = tmp_paths
    try:
        export(export_model, float_path)
        dv, dp, scale = verify(model, float_path)  # against the original weights
        print(f"max |diff| vs PyTorch: value {dv:.2e}, policy logits {dp:.2e} "
              f"(max |logit| {scale:.1f})")
        if dv > VALUE_ATOL or dp > LOGITS_RTOL * max(scale, 1.0):
            raise SystemExit(f"ONNX output differs from PyTorch beyond tolerance; not writing {output_path}")
        final_path = float_path
        if args.int8:
            quantize_int8(float_path, int8_path)
            mae, top1 = verify_int8(float_path, int8_path)
            print(f"int8 vs float: mean |value diff| {mae:.3f}, top policy move agreement {top1:.1%}")
            if mae > INT8_VALUE_MAE or top1 < INT8_TOP1_AGREEMENT:
                raise SystemExit(f"int8 model differs from float beyond tolerance; not writing {output_path}")
            final_path = int8_path
        os.chmod(final_path, 0o644)  # mkstemp creates 0600
        os.replace(final_path, output_path)
    finally:
        for p in tmp_paths:
            if os.path.exists(p):
                os.remove(p)

    size_mb = os.path.getsize(output_path) / 1e6
    kind = "int8 ONNX" if args.int8 else "ONNX"
    print(f"Saved {kind} model ({size_mb:.1f} MB, opset {OPSET}) to: {output_path}")
    print(f"  Source       : {state_path}")
    print(f"  Input        : planes (batch, {cfg.NUM_INPUT_PLANES}, 8, 8)")
    print(f"  Outputs      : value (batch, 1), policy_logits (batch, {cfg.ACTION_SIZE})")


if __name__ == "__main__":
    main()
