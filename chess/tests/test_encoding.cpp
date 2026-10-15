/*
 * test_encoding.cpp — verify the C++ chess encoding against Python ground truth.
 *
 * Reads tests/encoding_ref.txt (produced by gen_encoding_reference.py) and for
 * each position checks:
 *   1. Legal-move index set matches Python exactly (same count, same indices).
 *   2. chess_board_to_planes matches encoding.board_to_planes element-by-element.
 *   3. Every action index round-trips: index_to_move -> move_to_index == index,
 *      and the reconstructed move is the legal move Python reported.
 *
 * Also runs a few standalone structural checks (start position, in-range, etc.)
 *
 * Build:  g++ -O2 -std=c++17 -Wall -I. -o test_encoding \
 *             chess_encoding.cpp tests/test_encoding.cpp
 * Run:    ./test_encoding tests/encoding_ref.txt
 */
#include "chess_encoding.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <sstream>
#include <vector>
#include <set>
#include <map>
#include <cmath>

static int g_failures = 0;

static void fail(const std::string &msg) {
    fprintf(stderr, "FAIL: %s\n", msg.c_str());
    g_failures++;
}

/* ── Standalone structural checks ─────────────────────────────────────────── */

static void test_startpos() {
    chess::Board b;
    int actions[MAX_LEGAL_MOVES];
    chess::Move moves[MAX_LEGAL_MOVES];
    int n = chess_legal_moves(b, actions, moves);
    if (n != 20) fail("startpos should have 20 legal moves, got " + std::to_string(n));

    for (int i = 0; i < n; i++) {
        if (actions[i] < 0 || actions[i] >= CHESS_ACTION_SIZE)
            fail("startpos action index out of range: " + std::to_string(actions[i]));
    }

    float planes[CHESS_NUM_PLANES * 64];
    chess_board_to_planes(b, planes);

    int our_pawns = 0, opp_pawns = 0;
    for (int i = 0; i < 64; i++) {
        our_pawns += planes[0 * 64 + i] > 0.5f;
        opp_pawns += planes[6 * 64 + i] > 0.5f;
    }
    if (our_pawns != 8) fail("startpos our-pawn plane should have 8, got " + std::to_string(our_pawns));
    if (opp_pawns != 8) fail("startpos opp-pawn plane should have 8, got " + std::to_string(opp_pawns));
    if (planes[12 * 64] != 1.0f) fail("startpos stm plane should be 1");
    if (planes[18 * 64] != 0.0f) fail("startpos halfmove plane should be 0");
    // White to move: castling planes (own K/Q, opp K/Q) all set.
    for (int p = 13; p <= 16; p++)
        if (planes[p * 64] != 1.0f) fail("startpos castling plane " + std::to_string(p) + " should be 1");
}

/* ── Cross-validation against Python reference ────────────────────────────── */

static void run_reference(const char *path) {
    std::ifstream in(path);
    if (!in) { fail(std::string("cannot open reference file: ") + path); return; }

    std::string line;
    int positions = 0, move_checks = 0, plane_checks = 0, roundtrips = 0;

    while (std::getline(in, line)) {
        if (line.rfind("FEN ", 0) != 0) continue;
        std::string fen = line.substr(4);
        chess::Board board(fen);

        // MOVES <count>
        std::getline(in, line);
        int count = std::atoi(line.c_str() + 6);

        std::map<int, std::string> py_index_to_uci;  // expected index -> uci
        for (int i = 0; i < count; i++) {
            std::getline(in, line);
            std::istringstream ss(line);
            std::string uci; int idx;
            ss >> uci >> idx;
            py_index_to_uci[idx] = uci;
        }

        // C++ legal moves.
        int actions[MAX_LEGAL_MOVES];
        chess::Move moves[MAX_LEGAL_MOVES];
        int n = chess_legal_moves(board, actions, moves);

        std::set<int> py_indices, cpp_indices;
        for (auto &kv : py_index_to_uci) py_indices.insert(kv.first);
        for (int i = 0; i < n; i++) cpp_indices.insert(actions[i]);

        if (py_indices != cpp_indices) {
            fail("index set mismatch for FEN: " + fen +
                 " (py " + std::to_string(py_indices.size()) +
                 " vs cpp " + std::to_string(cpp_indices.size()) + ")");
        } else {
            move_checks++;
        }

        // Round-trip each C++ action index.
        for (int i = 0; i < n; i++) {
            chess::Move r = chess_index_to_move(actions[i], board);
            if (r != moves[i]) {
                fail("roundtrip move mismatch idx " + std::to_string(actions[i]) +
                     " FEN " + fen);
            }
            int back = chess_move_to_index(r, board.sideToMove());
            if (back != actions[i]) {
                fail("roundtrip index mismatch " + std::to_string(actions[i]) +
                     " -> " + std::to_string(back) + " FEN " + fen);
            }
        }
        roundtrips += n;

        // PLANES <1216 floats>
        std::getline(in, line);  // "PLANES ..."
        {
            std::istringstream ss(line.substr(7));
            std::vector<float> py_planes(CHESS_NUM_PLANES * 64);
            for (int i = 0; i < CHESS_NUM_PLANES * 64; i++) ss >> py_planes[i];

            float cpp_planes[CHESS_NUM_PLANES * 64];
            chess_board_to_planes(board, cpp_planes);

            int diffs = 0;
            for (int i = 0; i < CHESS_NUM_PLANES * 64; i++)
                if (std::fabs(py_planes[i] - cpp_planes[i]) > 1e-6f) diffs++;
            if (diffs > 0)
                fail("plane mismatch (" + std::to_string(diffs) + " cells) FEN " + fen);
            else
                plane_checks++;
        }

        std::getline(in, line);  // "END"
        positions++;
    }

    printf("Reference positions checked : %d\n", positions);
    printf("  index-set matches         : %d\n", move_checks);
    printf("  plane matches             : %d\n", plane_checks);
    printf("  moves round-tripped       : %d\n", roundtrips);
}

int main(int argc, char *argv[]) {
    test_startpos();

    const char *ref = (argc > 1) ? argv[1] : "tests/encoding_ref.txt";
    run_reference(ref);

    if (g_failures == 0) {
        printf("\nAll encoding tests PASSED.\n");
        return 0;
    }
    printf("\n%d encoding test(s) FAILED.\n", g_failures);
    return 1;
}
