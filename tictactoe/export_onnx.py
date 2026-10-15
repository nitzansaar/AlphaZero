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

--int8 also quantizes the model (static, per-channel int8 weights and uint8
activations, calibrated on positions from the network's own play). The first
conv and the policy head stay float: they're ~3% of the compute, and
quantizing them dropped top policy move agreement with the float model from
93% to 86%. On Cloud Run a forward pass drops from ~0.6 ms to ~0.2 ms. It's
checked against the float model before it is written; the Docker image
serves the int8 model.

Usage:
    python export_onnx.py [--int8] [<state_dict.pt>] [<output.onnx>]
    # defaults: highest output_tictac/models/<n>_best_model.pt ->
    #           deploy_model.onnx (deploy_model_int8.onnx with --int8)
"""
import argparse
import glob
import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import Config as cfg
from game import TicTacToe, board_to_canonical_3d
from model import NeuralNetwork

_HERE = os.path.dirname(os.path.abspath(__file__))
OPSET = 18
VALUE_ATOL = 1e-5
LOGITS_RTOL = 1e-5
# int8 vs float, on positions from the network's own play.
INT8_VALUE_MAE = 0.05
INT8_TOP1_AGREEMENT = 0.90
CALIBRATION_POSITIONS = 600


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


def sampled_positions(get_vp, n, seed=0):
    """(state, player) pairs from games where each move is sampled from the policy."""
    rng = np.random.default_rng(seed)
    game = TicTacToe()
    out = []
    while len(out) < n:
        state, player = np.zeros(cfg.ACTION_SIZE), 1
        for _ in range(int(rng.integers(1, 50))):
            _, policy = get_vp(state, player)
            p = policy * game.get_valid_moves(state)
            action = int(rng.choice(cfg.ACTION_SIZE, p=p / p.sum()))
            state = state.copy()
            state[action] = player
            if game.five_through(state * player, action) or not (state == 0).any():
                break
            player = -player
            if rng.random() < 0.15:
                out.append((state.copy(), player))
                if len(out) >= n:
                    break
    return out


def _float_layers(model_path):
    """Names of the first conv (3 input planes) and the policy head (ACTION_SIZE outputs)."""
    from onnx import numpy_helper
    m = onnx.load(model_path)
    shapes = {t.name: numpy_helper.to_array(t).shape for t in m.graph.initializer}
    keep = []
    for node in m.graph.node:
        w = shapes.get(node.input[1]) if node.op_type in ("Conv", "Gemm", "MatMul") else None
        if w is not None and ((len(w) == 4 and w[1] == 3) or cfg.ACTION_SIZE in w):
            keep.append(node.name)
    return keep


def quantize_int8(float_path, out_path):
    """Static int8 quantization of float_path, calibrated on self-play positions."""
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from onnx_network import OnnxValuePolicyNetwork

    positions = sampled_positions(OnnxValuePolicyNetwork(float_path).get_vp, CALIBRATION_POSITIONS, seed=1)
    x = np.stack([board_to_canonical_3d(s, p) for s, p in positions])

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([{"planes": x[i:i + 24]} for i in range(0, len(x), 24)])

        def get_next(self):
            return next(self.batches, None)

    pre_path = out_path + ".pre.onnx"
    try:
        quant_pre_process(float_path, pre_path, skip_symbolic_shape=True)
        keep = _float_layers(pre_path)
        assert len(keep) == 2, f"expected first conv + policy head, found {keep}"
        quantize_static(pre_path, out_path, Reader(), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, nodes_to_exclude=keep)
    finally:
        if os.path.exists(pre_path):
            os.remove(pre_path)


def verify_int8(float_path, int8_path, n=500):
    """Returns (mean |value diff|, top-1 legal policy move agreement) vs the float model."""
    from onnx_network import OnnxValuePolicyNetwork

    positions = sampled_positions(OnnxValuePolicyNetwork(float_path).get_vp, n, seed=2)
    x = np.stack([board_to_canonical_3d(s, p) for s, p in positions])
    valid = np.stack([TicTacToe().get_valid_moves(s) for s, _ in positions]) > 0
    fv, fp = ort.InferenceSession(float_path).run(None, {"planes": x})
    qv, qp = ort.InferenceSession(int8_path).run(None, {"planes": x})
    top_f = np.where(valid, fp, -np.inf).argmax(1)
    top_q = np.where(valid, qp, -np.inf).argmax(1)
    return float(np.abs(fv - qv).mean()), float((top_f == top_q).mean())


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("state_path", nargs="?", help="state_dict .pt (default: highest *_best_model.pt)")
    ap.add_argument("output_path", nargs="?", help="output .onnx")
    ap.add_argument("--int8", action="store_true", help="also quantize to int8")
    args = ap.parse_args()
    state_path = args.state_path or latest_model()
    default_name = "deploy_model_int8.onnx" if args.int8 else "deploy_model.onnx"
    output_path = args.output_path or os.path.join(_HERE, default_name)
    if not state_path or state_path.endswith(".onnx"):
        raise SystemExit(f"Need a state_dict .pt to export (got {state_path!r})")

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
            print(f"int8 vs float: mean |value diff| {mae:.4f}, top policy move agreement {top1:.1%}")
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


if __name__ == "__main__":
    main()
