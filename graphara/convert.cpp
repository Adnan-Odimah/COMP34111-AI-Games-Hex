#include "shannon_node_switching_game.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int Swap = 121;

struct Ply {
    int colour;
    int action;
    int target;
    int value;
};

struct Counts {
    int games = 0;
    int games_encoded = 0;
    int encoded = 0;
    int swap_prefix = 0;
    int missing_target = 0;
    int truncated = 0;
    int reduced_terminal = 0;
    int resolved_games = 0;
    int winner_disagreements = 0;
    std::int32_t edges = 0;
};

void encode(const std::vector<Ply>& moves, std::ostream& index, std::ostream& edges,
            Counts& counts) {
    if (moves.empty())
        return;
    ++counts.games;
    bool has_swap = false;
    for (const auto& ply : moves)
        has_swap |= ply.action == Swap;
    Node_switching_game game(11, false);
    auto before = counts.encoded;
    for (std::size_t k = 0; k < moves.size(); ++k) {
        const auto& ply = moves[k];
        if (ply.action == Swap) {
            if (k != 1)
                throw std::runtime_error("Unexpected swap outside ply two");
            ++counts.swap_prefix;
            continue;
        }
        if (game.onturn != (ply.colour == 1 ? RED : BLUE))
            throw std::runtime_error("Course colour disagrees with GraphAra replay");
        if (game.who_won() != NOPLAYER || game.get_num_actions() <= 0) {
            counts.reduced_terminal += moves.size() - k;
            break;
        }
        const Graph& graph = game.onturn == RED ? game.graph : game.graph2;
        const int move = game.action_from_board_location(ply.action);
        const int target = ply.target == Swap ? -1 : game.action_from_board_location(ply.target);
        if (has_swap && k == 0) {
            // The game outcome before the swap is tied to changing seats.
            ++counts.swap_prefix;
        } else if (target < 0) {
            ++counts.missing_target;
        } else {
            const auto size = static_cast<std::int32_t>(graph.sources.size());
            if (graph.lprops[BOARD_LOCATION][target+2] != ply.target)
                throw std::runtime_error("Different vertex/action ordering across graphs");
            const std::array<std::int32_t,5> entry{
                graph.num_vertices, target, ply.value, counts.edges, size};
            index.write(reinterpret_cast<const char*>(entry.data()), sizeof(entry));
            for (std::int32_t edge = 0; edge < size; ++edge) {
                const std::array<std::uint8_t,2> pair{
                    static_cast<std::uint8_t>(graph.sources[edge]),
                    static_cast<std::uint8_t>(graph.targets[edge])};
                edges.write(reinterpret_cast<const char*>(pair.data()), sizeof(pair));
            }
            counts.edges += size;
            ++counts.encoded;
        }
        if (move < 0) {
            // The authors' converter also stops replay when a played cell
            // is absent from the pruned graph.
            counts.truncated += moves.size() - k - 1;
            break;
        }
        game.make_move(move, false, NOPLAYER, true);
    }
    counts.games_encoded += counts.encoded > before;
    const auto winner = game.who_won();
    if (winner != NOPLAYER) {
        const auto& last = moves.back();
        const auto recorded_winner = (last.colour == 1) == (last.value == 1) ? RED : BLUE;
        ++counts.resolved_games;
        counts.winner_disagreements += winner != recorded_winner;
    }
}
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: graphara-corpus INPUT.moves OUTPUT_PREFIX\n";
        return 2;
    }
    std::ifstream input(argv[1]);
    const std::string prefix(argv[2]);
    std::ofstream index(prefix + ".index", std::ios::binary);
    std::ofstream edges(prefix + ".edges", std::ios::binary);
    if (!input || !index || !edges)
        throw std::runtime_error("Cannot open corpus input or output");
    Counts counts;
    std::vector<Ply> game;
    std::string token;
    while (input >> token) {
        if (token == "game") {
            encode(game,index,edges,counts);
            game.clear();
            continue;
        }
        Ply ply{std::stoi(token), 0, 0, 0};
        if (!(input >> ply.action >> ply.target >> ply.value))
            throw std::runtime_error("Malformed corpus ply");
        game.push_back(ply);
    }
    encode(game,index,edges,counts);
    std::cout << "{\"games\":" << counts.games
              << ",\"games_encoded\":" << counts.games_encoded
              << ",\"samples\":" << counts.encoded
              << ",\"swap_prefix\":" << counts.swap_prefix
              << ",\"missing_target\":" << counts.missing_target
              << ",\"truncated\":" << counts.truncated
              << ",\"reduced_terminal\":" << counts.reduced_terminal
              << ",\"resolved_games\":" << counts.resolved_games
              << ",\"winner_disagreements\":" << counts.winner_disagreements
              << ",\"edges\":" << counts.edges << "}" << std::endl;
}
