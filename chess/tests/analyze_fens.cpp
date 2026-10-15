/*
 * analyze_fens.cpp — run one C++ MCTS search per FEN and print the result, for
 * comparing the C++ search against the Python one on identical positions.
 *
 * Usage: ./analyze_fens <model_ts.pt> <sims> <batch> [--cuda] < fens.txt
 * Output per line: <fen> | <best move uci> | <best visits> | <root Q> | <top-3 uci:visits>
 * (no Dirichlet noise; root Q is from the side to move's perspective)
 */
#include "mcts.h"
#include "nn_inference.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static NNInference *g_nn = nullptr;
static void nn_callback(const float *planes, int bs, float *v, float *p) {
    g_nn->eval(planes, bs, v, p);
}

int main(int argc, char *argv[]) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model_ts.pt> <sims> <batch> [--cuda] < fens\n", argv[0]);
        return 2;
    }
    bool cuda = argc > 4 && !strcmp(argv[4], "--cuda");
    NNInference nn(argv[1], cuda);
    g_nn = &nn;
    int sims = atoi(argv[2]), batch = atoi(argv[3]);

    NodePool *pool = new NodePool;
    std::string fen;
    while (std::getline(std::cin, fen)) {
        if (fen.empty()) continue;
        chess::Board board(fen);
        mcts_init_root(pool, board);
        mcts_simulate(pool, nn_callback, sims, batch, /*add_noise=*/false, 0.0f, 0.0f);

        const Node *root = &pool->nodes[0];
        std::vector<std::pair<int, int>> kids;   /* (visits, child pool idx) */
        for (int i = 0; i < root->num_children; i++) {
            int ci = root->children[i].pool_idx;
            kids.push_back({pool->nodes[ci].visits, ci});
        }
        std::sort(kids.rbegin(), kids.rend());
        if (kids.empty()) { printf("%s | none | 0 | 0 |\n", fen.c_str()); continue; }

        float q = root->visits ? root->total_value / root->visits : 0.0f;
        printf("%s | %s | %d | %.3f |", fen.c_str(),
               chess::uci::moveToUci(pool->nodes[kids[0].second].move).c_str(),
               kids[0].first, q);
        for (size_t k = 0; k < kids.size() && k < 3; k++)
            printf(" %s:%d", chess::uci::moveToUci(pool->nodes[kids[k].second].move).c_str(),
                   kids[k].first);
        printf("\n");
        fflush(stdout);
    }
    delete pool;
    return 0;
}
