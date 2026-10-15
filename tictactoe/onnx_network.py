"""
ONNX Runtime backend for the Gomoku network: same get_vp(state, player)
interface as value_policy_function.ValuePolicyNetwork, without importing
PyTorch.

The Docker image serves a model written by export_onnx.py. MCTS evaluates one
position at a time and the network is tiny, so the session runs
single-threaded: on a 1-vCPU Cloud Run instance extra threads only add
contention.
"""
import os

import numpy as np
import onnxruntime as ort

from game import board_to_canonical_3d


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

    def get_vp(self, state, player=1):
        """
        Get value and policy predictions for a board state.

        Args:
            state: Flat array of 81 values (from game.state)
            player: Current player (1 or -1) for canonical representation

        Returns:
            value: Position evaluation (float32)
            policy: Move probabilities (array of 81 float32 values)
        """
        planes = board_to_canonical_3d(state, player)[None]
        value, logits = self.session.run(None, {self.input_name: planes})

        logits = logits[0]
        policy = np.exp(logits - logits.max())
        policy /= policy.sum()
        return value[0, 0], policy
