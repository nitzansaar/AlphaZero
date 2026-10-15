/*
 * test_nn.cpp — LibTorch inference smoke test for the chess network.
 *
 * Verifies the model loads, output shapes/ranges are correct, policies are
 * normalised, and (optionally) dumps the start-position value + policy to a
 * file so a Python script can confirm C++/Python parity end-to-end.
 *
 * Usage: ./test_nn <model_ts.pt> [dump_path]
 */
#include "nn_inference.h"
#include "chess_encoding.h"

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>

static int g_failures = 0;
static void check(bool c, const std::string &m) {
    if (!c) { fprintf(stderr, "FAIL: %s\n", m.c_str()); g_failures++; }
}

int main(int argc, char *argv[]) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model_ts.pt> [dump]\n", argv[0]); return 2; }

    NNInference nn(argv[1], /*use_cuda=*/false);

    // Build a small batch of positions: startpos + a few pushes.
    const char *fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "8/8/8/8/8/5k2/6q1/7K w - - 0 1",
    };
    const int B = 4;

    std::vector<float> planes((size_t)B * CHESS_NUM_PLANES * 64);
    for (int i = 0; i < B; i++) {
        chess::Board b(fens[i]);
        chess_board_to_planes(b, planes.data() + (size_t)i * CHESS_NUM_PLANES * 64);
    }

    std::vector<float> values(B), policies((size_t)B * CHESS_ACTION_SIZE);
    nn.eval(planes.data(), B, values.data(), policies.data());

    for (int i = 0; i < B; i++) {
        check(values[i] >= -1.0001f && values[i] <= 1.0001f,
              "value in [-1,1] for pos " + std::to_string(i) +
              " got " + std::to_string(values[i]));
        double s = 0.0;
        for (int a = 0; a < CHESS_ACTION_SIZE; a++) s += policies[(size_t)i * CHESS_ACTION_SIZE + a];
        check(std::fabs(s - 1.0) < 1e-3, "policy row sums to 1 for pos " +
              std::to_string(i) + " got " + std::to_string(s));
    }

    // Batch-vs-single consistency: eval pos 0 alone, compare to batched row 0.
    {
        float v1; std::vector<float> p1(CHESS_ACTION_SIZE);
        nn.eval(planes.data(), 1, &v1, p1.data());
        check(std::fabs(v1 - values[0]) < 1e-4f, "single vs batch value consistent");
        double d = 0.0;
        for (int a = 0; a < CHESS_ACTION_SIZE; a++) d += std::fabs(p1[a] - policies[a]);
        check(d < 1e-3, "single vs batch policy consistent (L1 " + std::to_string(d) + ")");
    }

    // Optional dump for Python parity check (startpos row).
    if (argc > 2) {
        std::ofstream out(argv[2]);
        out.precision(9);
        out << values[0] << "\n";
        for (int a = 0; a < CHESS_ACTION_SIZE; a++)
            out << policies[a] << (a + 1 < CHESS_ACTION_SIZE ? ' ' : '\n');
        fprintf(stderr, "Dumped startpos value+policy to %s\n", argv[2]);
    }

    if (g_failures == 0) { printf("All NN inference tests PASSED.\n"); return 0; }
    printf("%d NN test(s) FAILED.\n", g_failures);
    return 1;
}
