# AlphaZero Agent

AlphaZero-style reinforcement learning for board games. Learns through MCTS-guided self-play with a dual-head neural network (policy + value).

- [![TicTacToe demo](tictactoe/tictactoe-demo.gif)](tictactoe/tictactoe-demo.mp4)
- Play against the trained bot in your browser without downloading any code:
  https://alphazero-tictactoe-656162484525.us-west2.run.app/
- [Research Paper](nitzan_saar_research.pdf)

Supports:
- Connect Five (9x9 board)
- Go (9x9, and 19x19)
- Chess

## Connect Five (TicTacToe)

```bash
cd tictactoe

# Training
./train.sh

# Play against bot
python play_human_vs_bot_flask.py

# Testing
python test_vs_random.py
python test_bot_vs_bot.py
```

### Play TicTacToe Against the Bot with Docker

To build the image locally, run this from the repository root:

```bash
docker build -t alphazero-tictactoe .
docker run --rm -p 5001:5001 alphazero-tictactoe
```

Open http://localhost:5001 in your browser.

## Go

```bash
cd go

# Run selfplay training loop (defaults to 19x19)
bash train.sh

# Override board size
BOARD_SIZE=9 bash train.sh

# Play against bot
BOARD_SIZE=19 python3 play_human_vs_bot.py

# Test bot vs bot
BOARD_SIZE=19 python3 test_bot_vs_bot.py --model1 10 --model2 37

# Test AlphaZero vs KataGo (19x19, 100-game match)
bash run_az20_vs_katago_100.sh
# Override settings: AZ_ITERATION=146 KATAGO_ELO=482 KATAGO_VISITS=10 bash run_az20_vs_katago_100.sh

# Test KataGo vs AlphaZero (9x9)
BOARD_SIZE=9 python3 katago_vs_alphazero.py --az-iter 142 --katago-iter 10 --games 100

# Analyze a board position (NN policy/value + MCTS distribution)
BOARD_SIZE=19 python analyze_board.py --model models_19x19/10_best_model.pt --sims 800

# Interactive 19x19 match runner and move-by-move replay visualizer.
go/notebooks/az20_vs_pretrained_katago_19x19.ipynb
```

## Chess

Pure self-play from zero is out of reach on a single machine for chess, so the
network is first trained on strong human games from the
[Lichess open database](https://database.lichess.org/), then (optionally)
improved with self-play.

The repo includes a pretrained network, `chess/output_chess/models/1_best_model.pt`
(15 residual blocks x 192 channels, trained on ~140M positions from games where
both players are rated 2300+). It predicts the human move in 57% of held-out
positions and, with 400 MCTS simulations, beat the previous 10x128 network
+26 =13 -1. Against Stockfish 16 limited by `UCI_Elo` (0.1 s/move) it scored
95% vs 2100, 72.5% vs 2500 and 42.5% vs 2900.

```bash
cd chess
pip install -r requirements.txt

# Play in the browser (http://localhost:5002); loads the highest-numbered model
python play_human_vs_bot_flask.py

# Measure strength against Stockfish at a limited Elo
python eval_vs_stockfish.py --elo 2100 2500 2900 --games 20 --sims 400
```

Training a network yourself:

```bash
# 1. Convert Lichess PGNs (.pgn.zst) into training shards (both players >= 2300, no bullet)
python prepare_pgn_data.py lichess_db_standard_rated_2026-09.pgn.zst \
    --out output_chess/supervised --min-elo 2300 --workers 16

# 2. Supervised pretraining -> output_chess/models/<n>_best_model.pt
#    (~7h for 600k steps on an RTX 4090; --max-positions caps RAM at ~150 bytes/position)
python pretrain_supervised.py --data output_chess/supervised \
    --blocks 15 --channels 192 --steps 600000 --compile

# 3. Self-play loop: C++ self-play -> train candidate -> gate against the best model
make all
./train.sh 10
```

Self-play fine-tuning is experimental: in its first runs, candidates trained on
self-play data did not beat the pretrained network.

Deploy with Docker. The image runs an int8-quantized network on ONNX Runtime
instead of PyTorch (~100 MB instead of ~1.6 GB, and a 400-simulation move in
about 2 s instead of 6 s on a 2-vCPU Cloud Run instance), so first export the
checkpoint with the training environment. The export checks the ONNX model
against PyTorch, and the int8 model against the float one, before writing
the file; `check_onnx_parity.py` compares the moves the bot picks:

```bash
cd chess
python export_onnx.py --int8 output_chess/models/1_best_model.pt   # -> deploy_model_int8.onnx
python check_onnx_parity.py --onnx deploy_model_int8.onnx           # optional: moves, timing
cd ..
docker build -f Dockerfile.chess -t alphazero-chess .
docker run --rm -p 5002:5002 alphazero-chess
```

`bot.py` picks the backend from the model file: `$CHESS_MODEL=*.onnx` uses
ONNX Runtime (`onnx_network.py`, needs only `chess/requirements-serving.txt`),
anything else loads a PyTorch state_dict.
