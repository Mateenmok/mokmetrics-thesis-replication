// Rank linear orders for challenger nomination only. Every reported run value uses the frozen evaluator.
#include <algorithm>
#include <array>
#include <limits>
extern "C" void nominate(int n, const unsigned char *orders, const double *point,
                         const double *delta, int global_n, int per_cell, int *global, int *forced) {
    std::fill(global,global+global_n,-1);
    std::fill(forced,forced+81*per_cell,-1);
    std::array<double,128> global_score;
    std::array<double,81*8> cell_score;
    global_score.fill(-std::numeric_limits<double>::infinity());
    cell_score.fill(-std::numeric_limits<double>::infinity());
    auto insert=[](int addr,double value,int k,int *indices,double *scores) {
        if (value<=scores[k-1]) return;
        int j=k-1;
        while(j>0 && value>scores[j-1]) {
            scores[j]=scores[j-1];indices[j]=indices[j-1];--j;
        }
        scores[j]=value;indices[j]=addr;
    };
    for(int i=0;i<n;++i) {
        const unsigned char *order=orders+9*i;
        int cells[9]; double v=point[i];
        for(int j=0;j<9;++j) { cells[j]=9*order[j]+j;v+=delta[cells[j]]; }
        insert(i,v,global_n,global,global_score.data());
        for(int cell:cells) insert(i,v,per_cell,forced+cell*per_cell,cell_score.data()+cell*per_cell);
    }
}
