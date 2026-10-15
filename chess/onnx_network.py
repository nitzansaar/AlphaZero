"""
ONNX Runtime backend for the chess network: same get_vp(board) interface as
value_policy_function.ValuePolicyNetwork, without importing PyTorch.

The serving image uses this with a model written by export_onnx.py. MCTS
evaluates one position at a time, so the session runs single-threaded: on a
1-vCPU Cloud Run instance extra threads only add contention.
"""
import os

import numpy as np
import onnxruntime as ort

import encoding


def _session_options():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ORT_INTRA_OP_THREADS", "1"))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Single-threaded: spinning only burns the vCPU between requests.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # Flush denormal activations to zero: x86 handles denormals in slow
    # microcode (export_onnx.py flushes denormal weights for the same reason).
    opts.add_session_config_entry("session.set_denormal_as_zero", "1")
    return opts


class OnnxValuePolicyNetwork:
    def __init__(self, path):
        self.session = ort.InferenceSession(
            path, sess_options=_session_options(), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        print(f"Loaded ONNX model from {path}")

    def get_vp(self, board):
        """Return (value, policy) for a chess.Board.

        value:  float in [-1, 1] from the side-to-move's perspective.
        policy: length-ACTION_SIZE np.array, masked to legal moves and
                normalized to sum to 1.
        """
        planes = encoding.board_to_planes(board)[None]
        value, logits = self.session.run(None, {self.input_name: planes})

        logits = logits[0]
        policy = np.exp(logits - logits.max())
        policy /= policy.sum()

        # Mask illegal moves and renormalize.
        mask = encoding.legal_policy_mask(board)
        policy = policy * mask
        total = policy.sum()
        if total > 0:
            policy = policy / total
        elif mask.sum() > 0:
            # Network gave all illegal mass; fall back to uniform over legal.
            policy = mask / mask.sum()

        return float(value[0, 0]), policy
