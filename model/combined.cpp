// Physical runner actions have already been integrated up to the next batting endpoint.
// All paths share the due hitter before AND after any number of these actions.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" int forecast(
    int n,int nb,int nt,const int *state24,const int *bo,const int *so,const int *targets,
    const int *event,const int *runs,const int *age,const int *compressed,const int *out_added,const double *prob,
    const int *ro,const int *rc,const double *proceed,const double *run_reward,const double *run_end,const double *direct,
    const double *players,const int *groups,int horizon,int by_slot,double *out) {
    std::vector<double> movement(9*nt), batting_runs(9*n), batting_end(9*n);
    double minout=1;
    for(int slot=0;slot<9;++slot) for(int s=0;s<n;++s) {
        double omass=0,total=0;
        for(int j=bo[s];j<bo[s+1];++j) {
            int g=age[j] ? groups[(slot+18-age[j])%9]+1 : 0;
            double w=players[8*slot+event[j]]*prob[6*j+g];
            total+=w;
            batting_runs[slot*n+s]+=w*runs[j];
            if(out_added[j]) omass+=w;
            if(compressed[j]<0) batting_end[slot*n+s]+=w;
            else movement[slot*nt+compressed[j]]+=w;
        }
        if(std::abs(total-1)>3e-10) return 1;
        // A guaranteed lower bound is the chance that the very next action is a batting out.
        minout=std::min(minout,direct[(by_slot?slot*n:0)+s]*omass);
    }
    double ir[9]={}, rr[9]={}, re[9]={}, ends[81]={}, max_tail=0;
    std::vector<double> raw_visits(81*n), start_visits(9*216), end_visits(9*216);
    std::vector<double> active(n), batting(n), following(n);
    for(int start=0;start<9;++start) {
        std::fill(active.begin(),active.end(),0.);
        active[0]=1;
        for(int turn=0;turn<150;++turn) {
            int slot=(start+turn)%9;
            int forward=(slot+1)%9;
            const int base=by_slot?slot*n:0;
            const int pr=by_slot?slot*ro[n]:0;
            std::fill(batting.begin(),batting.end(),0.);
            std::fill(following.begin(),following.end(),0.);
            for(int s=0;s<n;++s) {
                double m=active[s]; if(m==0) continue;
                raw_visits[(start*9+slot)*n+s]+=m;
                start_visits[start*216+slot*24+state24[s]]+=m*(1-run_end[base+s]);
                rr[start]+=m*run_reward[base+s];
                double ended=m*run_end[base+s];
                ends[9*start+slot]+=ended;
                re[start]+=ended;
                for(int j=ro[s];j<ro[s+1];++j) batting[rc[j]]+=m*proceed[pr+j];
            }
            for(int s=0;s<n;++s) {
                double m=batting[s]; if(m==0) continue;
                end_visits[start*216+slot*24+state24[s]]+=m;
                ir[start]+=m*batting_runs[slot*n+s];
                ends[9*start+forward]+=m*batting_end[slot*n+s];
                for(int j=so[s];j<so[s+1];++j) following[targets[j]]+=m*movement[slot*nt+j];
            }
            double tail=0;
            for(double m:following) tail+=m;
            if(tail<1e-13) {max_tail=std::max(max_tail,tail);break;}
            active.swap(following);
            if(turn==149) return 2;
        }
    }
    double starts[9]={1}, next[9]={}, count[9]={};
    for(int t=0;t<horizon;++t) {
        std::fill(next,next+9,0.);
        for(int i=0;i<9;++i) {
            count[i]+=starts[i];
            for(int j=0;j<9;++j) next[j]+=starts[i]*ends[i*9+j];
        }
        std::copy(next,next+9,starts);
    }
    for(int i=0;i<9;++i) {
        out[516+i]=ir[i]+rr[i];
        out[0]+=count[i]*out[516+i];
        out[525]+=count[i]*rr[i];
        out[526]+=count[i]*re[i];
        for(int j=0;j<216;++j) {
            out[1+j]+=count[i]*end_visits[i*216+j];
            out[217+j]+=count[i]*start_visits[i*216+j];
        }
        for(int j=0;j<9*n;++j) out[528+j]+=count[i]*raw_visits[i*9*n+j];
    }
    std::copy(ends,ends+81,out+433);
    out[514]=max_tail;out[515]=minout;
    return 0;
}
