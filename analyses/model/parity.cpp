// C++17 numerical core. A lineup slot uniquely identifies each of the fixed nine.
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace {
uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
double uniform01(uint64_t key) {
    return (mix(key) >> 11) * 0x1.0p-53;
}
}

extern "C" int sample_games(
    const double* hitter_cdf, const int8_t* speed, int width, const double* branch_cdf,
    const int8_t* outcomes, const double* adjustments, int innings, int games,
    uint64_t seed, uint64_t first_game, double* samples, uint64_t* visits, double* attribution) {
    // Outcomes store post-play outs, runs, then destinations of batter and incumbents.
    constexpr int measures = 7;
    for (int game = 0; game < games; ++game) {
        uint64_t game_key = mix(seed + (first_game + game) * UINT64_C(0x9e3779b97f4a7c15));
        int slot = 0;
        double* row = &samples[game * measures];
        for (int inning = 0; inning < innings; ++inning) {
            int ids[4] = {-1,-1,-1,-1};
            int mask = 0, outs = 0, turn = 0;
            const uint64_t inning_key = mix(game_key + inning);
            while (outs < 3) {
                if (++turn > 10000) return 1; // Never silently truncate a half-inning.
                if (ids[1] == slot || ids[2] == slot || ids[3] == slot) return 3;
                const int state = 8*outs + mask;
                const int j = state*9 + slot;
                ++visits[j];
                row[1] += 1; row[2] += (slot == 0); row[3] += ((mask & 6) != 0);
                row[4] += (state == 0); row[5] += (outs == 0);
                int single_base = (mask & 2) ? 2 : ((mask & 1) ? 1 : 0);
                int group1 = single_base ? speed[ids[single_base]] + 1 : 0;
                int group2 = (mask & 1) ? speed[ids[1]] + 1 : 0;
                // Hitter event probabilities and each branch probability are integrated
                // into these two continuation-value adjustments before simulation.
                const double* correction = adjustments + ((innings-inning-1)*216+j)*12;
                row[6] += correction[group1] + correction[6+group2];
                if (group1) attribution[ids[single_base]*2] += correction[group1];
                if (group2) attribution[ids[1]*2+1] += correction[6+group2];
                // Tie random numbers to game/inning/turn, making fixed-order swaps paired.
                uint64_t key = inning_key + static_cast<uint64_t>(2*turn);
                double u = uniform01(key);
                int event = 0;
                while (event < 7 && u >= hitter_cdf[slot*8 + event]) ++event;
                int group = (event == 2 ? group1 : (event == 3 ? group2 : 0));
                int start = ((event*24 + state)*6 + group)*width;
                u = uniform01(key+1);
                int branch = 0;
                while (branch < width-1 && u >= branch_cdf[start+branch]) ++branch;
                const int8_t* play = outcomes + 6*(start+branch);
                outs = play[0]; row[0] += play[1]; mask = 0;
                ids[0] = slot;
                if (outs < 3) {
                    int next[4] = {-1,-1,-1,-1};
                    for (int k = 0; k < 4; ++k) {
                        int dest = play[2+k];
                        if (dest >= 1 && dest <= 3) {
                            if (ids[k]<0 || next[dest]>=0) return 2;
                            next[dest] = ids[k]; mask |= 1 << (dest-1);
                        }
                    }
                    std::copy(next, next+4, ids);
                }
                slot = (slot+1)%9;
            }
        }
    }
    return 0;
}
