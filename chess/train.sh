#!/bin/bash
#
# Chess AlphaZero training loop: self-play -> train candidate -> gate -> repeat.
# Starts from a supervised-pretrained model (pretrain_supervised.py).
# Usage: ./train.sh [num_iterations]   (default 10)

export NVIDIA_TF32_OVERRIDE=1
export PYTORCH_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export CUDNN_BENCHMARK=1

cd "$(dirname "$0")" || exit

# Resolve the Python that has torch (project .venv lives one level up).
if [ -x ../.venv/bin/python ]; then
    PY=../.venv/bin/python
elif [ -x .venv/bin/python ]; then
    PY=.venv/bin/python
else
    PY=python3
fi

# Build (or rebuild) the C++ self-play backend before the loop.
echo "Building C++ self-play backend..."
if ! make all; then
    echo "Error: failed to build chess_selfplay (make all)"
    exit 1
fi

# Self-play fine-tunes a pretrained network; a random start wastes most of the
# compute relearning the basics (see pretrain_supervised.py).
if ! ls output_chess/models/*_best_model.pt >/dev/null 2>&1; then
    echo "Error: no output_chess/models/*_best_model.pt; run pretrain_supervised.py first"
    exit 1
fi

NUM_ITERATIONS=${1:-10}

if ! [[ "$NUM_ITERATIONS" =~ ^[0-9]+$ ]] || [ "$NUM_ITERATIONS" -lt 1 ]; then
    echo "Error: Number of iterations must be a positive integer"
    echo "Usage: $0 [number_of_iterations]"
    exit 1
fi

echo "============================================"
echo "Chess AlphaZero Training Pipeline"
echo "============================================"
echo "Iterations to run: $NUM_ITERATIONS"
echo "============================================"

mkdir -p output_chess/logs
TIMING_LOG="output_chess/logs/timing_tracking.csv"
if [ ! -f "$TIMING_LOG" ]; then
    echo "iteration,start_time,end_time,duration_seconds,selfplay_seconds,training_seconds,gating_seconds" > "$TIMING_LOG"
fi

START_TIME=$(date +%s)

for iteration in $(seq 1 "$NUM_ITERATIONS"); do
    ITER_START=$(date +%s)
    ITER_START_ISO=$(date '+%Y-%m-%d %H:%M:%S')

    echo ""
    echo "============================================"
    echo "ITERATION $iteration / $NUM_ITERATIONS"
    echo "Started at: $ITER_START_ISO"
    echo "============================================"

    echo "Phase 1/3: Generating self-play games (C++ backend)..."
    SELFPLAY_START=$(date +%s)
    # Pure-Python fallback (slow): replace the line below with: $PY selfplay.py
    $PY selfplay_cpp_runner.py
    if [ $? -ne 0 ]; then
        echo "Error: Self-play failed at iteration $iteration"
        exit 1
    fi
    SELFPLAY_END=$(date +%s)
    SELFPLAY_DURATION=$((SELFPLAY_END - SELFPLAY_START))

    echo ""
    echo "Phase 2/3: Training candidate network..."
    TRAINING_START=$(date +%s)
    $PY train.py
    if [ $? -ne 0 ]; then
        echo "Error: Training failed at iteration $iteration"
        exit 1
    fi
    TRAINING_END=$(date +%s)
    TRAINING_DURATION=$((TRAINING_END - TRAINING_START))

    echo ""
    echo "Phase 3/3: Gating candidate against the best model..."
    GATING_START=$(date +%s)
    $PY gate.py
    if [ $? -ne 0 ]; then
        echo "Error: Gating failed at iteration $iteration"
        exit 1
    fi
    GATING_DURATION=$(( $(date +%s) - GATING_START ))

    ITER_END=$(date +%s)
    ITER_DURATION=$((ITER_END - ITER_START))
    ITER_END_ISO=$(date '+%Y-%m-%d %H:%M:%S')

    echo "$iteration,$ITER_START_ISO,$ITER_END_ISO,$ITER_DURATION,$SELFPLAY_DURATION,$TRAINING_DURATION,$GATING_DURATION" >> "$TIMING_LOG"

    echo ""
    echo "Iteration $iteration complete in $((ITER_DURATION / 60))m $((ITER_DURATION % 60))s"
    echo "  Self-play: $((SELFPLAY_DURATION / 60))m $((SELFPLAY_DURATION % 60))s | Training: $((TRAINING_DURATION / 60))m $((TRAINING_DURATION % 60))s | Gating: $((GATING_DURATION / 60))m $((GATING_DURATION % 60))s"
done

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))
echo ""
echo "============================================"
echo "TRAINING PIPELINE COMPLETE!"
echo "Total Duration: $((TOTAL_DURATION / 3600))h $(((TOTAL_DURATION % 3600) / 60))m $((TOTAL_DURATION % 60))s"
echo "Models saved in: output_chess/models/"
echo "============================================"
