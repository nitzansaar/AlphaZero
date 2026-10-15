/*
 * test_mcts.cpp — MCTS unit tests with a stub neural network (no LibTorch).
 *
 * Build: g++ -O2 -std=c++17 -Wall -I. -o test_mcts \
 *            chess_encoding.cpp mcts.cpp tests/test_mcts.cpp
 */
#include "mcts.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <cmath>

static int g_failures = 0;
static void check(bool cond, const std::string &msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg.c_str()); g_failures++; }
}

/* Uniform stub NN: value 0, flat policy (renormalised to legal in expand). */
static void nn_uniform(const float *, int bs, float *v, float *p) {
    for (int b = 0; b < bs; b++) {
        v[b] = 0.0f;
        for (int a = 0; a < CHESS_ACTION_SIZE; a++)
            p[b * CHESS_ACTION_SIZE + a] = 1.0f / CHESS_ACTION_SIZE;
    }
}

static int sum_child_visits(const NodePool *pool) {
    const Node *root = &pool->nodes[0];
    int s = 0;
    for (int i = 0; i < root->num_children; i++)
        s += pool->nodes[root->children[i].pool_idx].visits;
    return s;
}

static void test_root_invariants() {
    NodePool *pool = new NodePool;
    chess::Board b;                       // startpos
    mcts_init_root(pool, b);
    mcts_simulate(pool, nn_uniform, 200, 16, true);

    const Node *root = &pool->nodes[0];
    check(root->num_children == 20, "startpos root should have 20 children, got "
          + std::to_string(root->num_children));
    check(root->visits == 200, "root visits should equal num_simulations (200), got "
          + std::to_string(root->visits));
    check(sum_child_visits(pool) == 200,
          "sum of child visits should equal 200, got "
          + std::to_string(sum_child_visits(pool)));

    float probs[CHESS_ACTION_SIZE];
    int action = mcts_select_move(pool, 1.0f, probs);
    check(action >= 0 && action < CHESS_ACTION_SIZE, "selected action in range");
    float ps = 0.0f;
    for (int a = 0; a < CHESS_ACTION_SIZE; a++) ps += probs[a];
    check(std::fabs(ps - 1.0f) < 1e-4f, "action_probs should sum to 1, got "
          + std::to_string(ps));
    delete pool;
}

static void test_no_pool_overflow() {
    NodePool *pool = new NodePool;
    chess::Board b;
    mcts_init_root(pool, b);
    mcts_simulate(pool, nn_uniform, 400, 32, true);
    check(pool->next_free < NODE_POOL_SIZE,
          "pool should not overflow at 400 sims; used "
          + std::to_string(pool->next_free));
    delete pool;
}

/* Uniform stub that also counts how many positions were actually evaluated. */
static int g_nn_rows = 0;
static void nn_uniform_counting(const float *planes, int bs, float *v, float *p) {
    g_nn_rows += bs;
    nn_uniform(planes, bs, v, p);
}

static void test_batch_spreads_over_leaves() {
    // Virtual loss must steer each leaf of a batch onto a different path. If
    // its sign is wrong, all leaves pile onto one path, dedup collapses the
    // batch to ~1 NN row, and 400 sims become ~13 real evaluations.
    NodePool *pool = new NodePool;
    chess::Board b;
    mcts_init_root(pool, b);
    g_nn_rows = 0;
    mcts_simulate(pool, nn_uniform_counting, 400, 32, false);
    check(g_nn_rows >= 300,
          "batched search should evaluate most leaves separately; evaluated "
          + std::to_string(g_nn_rows) + " of 400 sims");
    delete pool;
}

static void test_terminal_root() {
    NodePool *pool = new NodePool;
    // Fool's mate: 1.f3 e5 2.g4 Qh4#  → White (to move) is checkmated.
    chess::Board mated;
    const char *sans[] = {"f3", "e5", "g4", "Qh4#"};
    for (const char *s : sans)
        mated.makeMove(chess::uci::parseSan(mated, s));
    auto over = mated.isGameOver();
    check(over.first == chess::GameResultReason::CHECKMATE,
          "fool's mate position should be checkmate");
    mcts_init_root(pool, mated);
    mcts_simulate(pool, nn_uniform, 50, 8, true);
    check(pool->nodes[0].num_children == 0,
          "terminal root must not be expanded");
    float probs[CHESS_ACTION_SIZE];
    int action = mcts_select_move(pool, 0.0f, probs);
    check(action == -1, "select_move on terminal root returns -1");
    delete pool;
}

static void test_finds_mate_in_one() {
    NodePool *pool = new NodePool;
    // White to move: Re1-e8 is back-rank mate.
    chess::Board b("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
    mcts_init_root(pool, b);
    mcts_simulate(pool, nn_uniform, 400, 16, false);

    float probs[CHESS_ACTION_SIZE];
    chess::Move chosen;
    int action = mcts_select_move(pool, 0.0f, probs, &chosen);
    check(action >= 0, "mate-in-one: an action is selected");

    chess::Board after = b;
    after.makeMove(chosen);
    auto over = after.isGameOver();
    check(over.first == chess::GameResultReason::CHECKMATE,
          "mate-in-one: argmax move should deliver checkmate (chose "
          + std::string(chosen.from()) + std::string(chosen.to()) + ")");
    delete pool;
}

static void test_plays_legal_game() {
    // Run a short self-play-like loop with the stub NN; verify legality.
    NodePool *pool = new NodePool;
    chess::Board board;
    mcts_seed_rng(7);
    int moves = 0;
    while (board.isGameOver().first == chess::GameResultReason::NONE && moves < 60) {
        mcts_init_root(pool, board);
        mcts_simulate(pool, nn_uniform, 64, 16, true);
        float probs[CHESS_ACTION_SIZE];
        chess::Move mv;
        int action = mcts_select_move(pool, moves < 15 ? 1.0f : 0.0f, probs, &mv);
        check(action >= 0, "game move selected");

        // Verify chosen move is legal.
        chess::Movelist legal;
        chess::movegen::legalmoves(legal, board);
        bool found = false;
        for (const auto &m : legal) if (m == mv) { found = true; break; }
        check(found, "chosen move must be legal at ply " + std::to_string(moves));

        board.makeMove(mv);
        moves++;
    }
    check(moves > 0, "played at least one move");
    delete pool;
}

int main() {
    test_root_invariants();
    test_no_pool_overflow();
    test_batch_spreads_over_leaves();
    test_terminal_root();
    test_finds_mate_in_one();
    test_plays_legal_game();

    if (g_failures == 0) { printf("All MCTS tests PASSED.\n"); return 0; }
    printf("%d MCTS test(s) FAILED.\n", g_failures);
    return 1;
}
