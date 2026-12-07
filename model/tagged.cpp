// Conditional forecast for a tagged reach, independent of the full-lineup evaluator.
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>
namespace {
struct Branch { std::array<int,4> dest; int outs,kind; double prob; };
using Values=std::array<double,2>; // conversion; hitting a later live scoring-position base
using Bases=std::array<int,3>;
struct Kernel {
    std::vector<Branch> bat[24][8][6],run[24];
    std::array<double,24> fixed_mass{};
};
struct Eval {
    const Kernel &kernel;
    const double *batprob,*action;
    const int *hitter,*group; // 1..9 future batters, 10..12 current occupants, 0 empty
    std::unordered_map<int,Values> memo;
    int maxturn=0;
    Values value(int turn,int outs,const Bases &b,int tag,int depth) {
        if(depth>30 || turn>=9) return {{NAN,NAN}};
        maxturn=std::max(maxturn,turn);
        int key=(((turn*3+outs)*3+tag)<<12)|(b[0]<<8)|(b[1]<<4)|b[2];
        const auto it=memo.find(key);
        if(it!=memo.end())return it->second;
        const int mask=(b[0]>0)+2*(b[1]>0)+4*(b[2]>0), state=8*outs+mask;
        int origin=mask==1||mask==5 ? 0 : (mask==2?1:-1);
        auto result=Values{};
        auto add=[&](const Branch &br,bool batting,double p) {
            const int dest=br.dest[tag+1];
            if(dest==4) {result[0]+=p;return;}
            if(dest<=0 || br.outs>=3) return;
            Bases next{};
            if(batting && br.dest[0]>=1 && br.dest[0]<=3)next[br.dest[0]-1]=turn+1;
            for(int k=0;k<3;++k)
                if(br.dest[k+1]>=1 && br.dest[k+1]<=3)next[br.dest[k+1]-1]=b[k];
            const Values v=value(turn+batting,br.outs,next,dest-1,depth+1);
            result[0]+=p*v[0];
            result[1]+=p*(dest>=2?1.:v[1]);
        };
        const double *p=origin<0 ? nullptr : action+(hitter[b[origin]]*24+state)*2;
        const double batting_weight=1.-kernel.fixed_mass[state]-(origin<0?0.:p[0]+p[1]);
        if(!(batting_weight>0. && batting_weight<=1.00000000001))return {{NAN,NAN}};
        for(const Branch &br:kernel.run[state])add(br,false,br.kind<0?br.prob:p[br.kind]);
        for(int e=0;e<8;++e) {
            const double pe=batting_weight*batprob[(hitter[turn+1]*24+state)*8+e];
            const int focus=e==2 ? (b[1]?b[1]:b[0]) : (e==3?b[0]:0);
            const int speed=focus?group[hitter[focus]]+1:0;
            for(const Branch &br:kernel.bat[state][e][speed])add(br,true,pe*br.prob);
        }
        memo.emplace(key,result);
        return result;
    }
};
}
extern "C" int tagged(int n,int nb,const int *rows,const double *w,const double *bat,const double *action,
                      const int *groups,const int *allids,const int *base_out,double *out,int *depth) {
    Kernel k;int inst[24][2]{};
    for(int j=0;j<nb;++j) {
        const int *r=rows+9*j;
        Branch b{{r[4],r[5],r[6],r[7]},r[3],r[8],w[j]};
        if(r[1]<8) k.bat[r[0]][r[1]][r[2]].push_back(b);
        else{
            k.run[r[0]].push_back(b);
            if(b.kind<0) k.fixed_mass[r[0]]+=b.prob;
            else ++inst[r[0]][b.kind];
        }
    }
    for(int s=0;s<24;++s)for(int t=0;t<2;++t)
        if(inst[s][t]!=(s%8==1||s%8==2||s%8==5))return -1;
    for(int i=0;i<n;++i){
        const int *ids=allids+13*i;
        Eval e{k,bat,action,ids,groups,{}};
        int b0=base_out[3*i], o=base_out[3*i+1],mask=base_out[3*i+2];
        Bases b{};for(int j=0;j<3;++j)if(mask&(1<<j))b[j]=10+j;
        Values v=e.value(0,o,b,b0-1,0);
        for(int t=0;t<2;++t) {
            if(!std::isfinite(v[t]) || v[t]<0 || v[t]>1.00000000001)return i+1;
            out[2*i+t]=v[t];
        }
        depth[i]=e.maxturn;
    }
    return 0;
}
