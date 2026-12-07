// Collapse a runner-only DAG up to a completed turn or a runner-only third out.
// Each due hitter has its own physical law because the players occupying live
// bases depend on that hitter's slot and the relative age of each occupant.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int make_closure(int n, const int *topology, const int *edge_offset,
    const int *target, const int *runs, const int *outcome, const int *age, const int *state,
    const double *pooled, const double *rate, const int *packed_offset, const int *packed_target,
    double *proceed, double *reward, double *ended, double *bat, double *fundamental,
    int output_visits) {
    const int m=edge_offset[n], packed=packed_offset[n];
    std::vector<double> w(m), live(n);
    for (int due=0; due<9; ++due) {
        for (int s=0; s<n; ++s) {
            double direct=1;
            for (int z=edge_offset[s]; z<edge_offset[s+1]; ++z) {
                const int runner=(due+9-age[s])%9;
                w[z]=outcome[z]<0? pooled[z] : rate[(runner*24+state[s])*2+outcome[z]];
                direct-=w[z];
            }
            if (direct<0 || !std::isfinite(direct)) return 1;
            bat[due*n+s]=direct;
        }
        for (int origin=0; origin<n; ++origin) {
            std::fill(live.begin(),live.end(),0.);
            live[origin]=1.;
            double er=0,end=0;
            for (int k=0; k<n; ++k) {
                int s=topology[k];
                if (live[s]==0) continue;
                for (int z=edge_offset[s]; z<edge_offset[s+1]; ++z) {
                    double flow=live[s]*w[z];
                    er+=flow*runs[z];
                    if (target[z]>=0) live[target[z]]+=flow;
                    else end+=flow;
                }
            }
            reward[due*n+origin]=er;
            ended[due*n+origin]=end;
            if (output_visits) std::copy(live.begin(),live.end(),fundamental+(due*n+origin)*n);
            double total=end;
            for (int j=packed_offset[origin]; j<packed_offset[origin+1]; ++j) {
                int s=packed_target[j];
                double m=live[s]*bat[due*n+s];
                proceed[due*packed+j]=m;
                total+=m;
            }
            if (std::abs(1.-total)>5e-13) return 2;
        }
    }
    return 0;
}
