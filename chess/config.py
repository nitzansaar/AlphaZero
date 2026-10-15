class Config:
    # ------------------------------------------------------------------
    # Action / observation space
    # ------------------------------------------------------------------
    # AlphaZero chess move encoding: 8x8 from-squares x 73 move planes.
    #   - 56 "queen" sliding moves (8 directions x 7 distances)
    #   - 8 knight moves
    #   - 9 underpromotions (3 pieces {N,B,R} x 3 directions {forward, capture-left, capture-right})
    # Queen promotions are represented implicitly by the matching sliding move.
    ACTION_SIZE = 8 * 8 * 73  # 4672

    # Input planes fed to the network (see encoding.board_to_planes):
    #   12 piece planes (6 piece types x 2 colors)
    #    1 side-to-move plane
    #    4 castling-rights planes (own K/Q side, opponent K/Q side)
    #    1 en-passant plane
    #    1 fifty-move (halfmove clock) plane
    NUM_INPUT_PLANES = 19

    # ------------------------------------------------------------------
    # Network architecture (AlphaGo Zero style residual tower)
    # ------------------------------------------------------------------
    NUM_RES_BLOCKS = 10
    NUM_CHANNELS = 128

    # ------------------------------------------------------------------
    # Training hyperparameters (per self-play iteration)
    # ------------------------------------------------------------------
    # The loop fine-tunes a supervised-pretrained network (pretrain_supervised.py),
    # so it takes a fixed, modest number of steps at a low constant LR instead
    # of many epochs over the replay buffer, which overfits the newest games.
    BATCH_SIZE = 1024
    TRAIN_STEPS = 400
    LEARNING_RATE = 0.002
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9
    VALUE_LOSS_WEIGHT = 1.0
    POLICY_LOSS_WEIGHT = 1.0

    # Mix human-game positions into each batch so early fine-tuning can't erase
    # what pretraining learned. Share decays linearly from START to 0 over
    # MIX_GENERATIONS accepted models (generation = best model number).
    SUPERVISED_DATA = "output_chess/supervised"
    SUPERVISED_MIX_START = 0.5
    SUPERVISED_MIX_GENERATIONS = 40
    SUPERVISED_MAX_POSITIONS = 20_000_000  # cap RAM / load time per iteration

    # ------------------------------------------------------------------
    # Gating: a candidate replaces the best model only if it scores at least
    # GATE_WIN_RATE over GATE_GAMES (draws count half). Games come in pairs
    # from the same sampled opening with colors swapped.
    # ------------------------------------------------------------------
    GATE_GAMES = 40
    GATE_SIMS = 200
    GATE_WIN_RATE = 0.55
    GATE_OPENING_PLIES = 8
    GATE_MAX_PLIES = 300
    GATE_WORKERS = 20

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------
    SELFPLAY_GAMES = 500
    NUM_SELFPLAY_WORKERS = 22  # one single-threaded C++ process each (fastest on a 24-core box)
    NUM_SIMULATIONS = 400
    MAX_MOVES = 400  # plies; longer games are force-ended as draws

    # Temperature decay (AlphaGo Zero style)
    TEMP_THRESHOLD = 30  # plies of exploratory play before near-deterministic
    INITIAL_TEMP = 1.0
    FINAL_TEMP = 0.1

    # MCTS / PUCT
    MCTS_UCB_C = 1.414  # exploration constant
    DIRICHLET_ALPHA = 0.3  # root noise concentration (AlphaZero chess)
    DIRICHLET_EPSILON = 0.25  # root noise mixing weight

    # ------------------------------------------------------------------
    # Dataset / checkpoint paths
    # ------------------------------------------------------------------
    SAVE_MODEL_PATH = "output_chess/models"
    SAVE_PICKLES = "output_chess/pickles"
    DATASET_PATH = "training_dataset.pkl"
    BEST_MODEL = "{}_best_model.pt"
    LOGDIR = "output_chess/logs"
    DATASET_QUEUE_SIZE = 1_000_000

    EVAL_GAMES = 20
