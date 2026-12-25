// The union-find decoder of decoders.cpp with a flip at a chosen growth step. Returns the outcome instead of the correction.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
using std::vector;
using byte_t = uint8_t;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// field and bit as in uf(). steps[r] is the growth step before which the flip is made and returns the number of steps used.
// state: 0 the correction explains the events, 1 it does not, 2 the decoder stopped. A pointer that leaves the valid range
// or forms a loop stops the decoder without a correction, as in uf().
API void uf_timed(int n, int E, int rows, const int* endpoints, const byte_t* logical, const byte_t* syn,
                  int field, int bit, const int* positions, int* steps, byte_t* answer, byte_t* state) {
    vector<int> parent(n), boundary(n), degree(n), link(n), queue(2*E+2*n), full(2*E+n);
    vector<byte_t> odd(n), touch(n), grow(E), active(n), residual(n);
    for(int r=0;r<rows;++r) {
        const int loc=positions[r], when=steps[r];
        bool lost=false, stopped=false;
        std::iota(parent.begin(),parent.end(),0);
        std::fill(boundary.begin(),boundary.end(),-1);
        std::fill(touch.begin(),touch.end(),0);
        std::fill(grow.begin(),grow.end(),0);
        std::copy_n(syn+size_t(r)*n,n,odd.begin());
        residual=odd;
        auto root=[&](int a) {
            for(int hops=0;parent[a]!=a;a=parent[a]) if(++hops>n) {lost=true;break;}
            return a;
        };
        int used=0, step=0;
        for(;;++step) {
            const bool now=field && step==when;
            if(now && field==1) odd[loc]^=1;
            if(now && field==2) {
                parent[loc]^=1<<bit;
                if(parent[loc]>=n) {lost=true;break;}
            }
            if(now && field==3) grow[loc]^=1<<bit;
            if(now && field==4) touch[loc]^=1;
            bool any=false;
            for(int j=0;j<n && !lost;++j) {
                int p=root(j);
                parent[j]=p;
                active[j]=odd[p]&&!touch[p];
                any|=active[j];
            }
            if(lost || (!any && !(now && field==3 && bit==1))) break;
            if(step>2*n+2) {stopped=true;break;}
            bool change=false;
            for(int i=0;i<E;++i) {
                if(grow[i]>2) continue;
                int a=endpoints[2*i], b=endpoints[2*i+1];
                int add=active[a]+(b<0?0:active[b]);
                if(!add && grow[i]<2) continue;
                change=true;
                grow[i]+=add;
                if(grow[i]<2) continue;
                grow[i]=3;
                int u=root(a);
                if(b<0) {
                    touch[u]=1;
                    if(boundary[u]<0) boundary[u]=i;
                } else {
                    int w=root(b);
                    if(u==w) continue;
                    if(u>w) std::swap(u,w);
                    parent[w]=u;
                    touch[u]|=touch[w];
                    odd[u]^=odd[w];
                    if(boundary[u]<0) boundary[u]=boundary[w];
                    full[used++]=i;
                }
            }
            if(!change) {stopped=any;break;}
        }
        steps[r]=step;
        answer[r]=0;
        if(lost) {state[r]=2;continue;}
        std::fill(degree.begin(),degree.end(),0);
        std::fill(link.begin(),link.end(),0);
        for(int j=0;j<n;++j) if(parent[j]==j && boundary[j]>=0) full[used++]=boundary[j];
        for(int t=0;t<used;++t) {
            int i=full[t], a=endpoints[2*i], b=endpoints[2*i+1];
            ++degree[a]; link[a]^=i;
            if(b>=0) {++degree[b]; link[b]^=i;}
        }
        int end=0;
        for(int j=0;j<n;++j) if(degree[j]==1) queue[end++]=j;
        for(int t=0;t<end;++t) {
            int a=queue[t];
            if(!degree[a]) continue;
            int i=link[a], b=endpoints[2*i]^endpoints[2*i+1]^a;
            if(residual[a]) answer[r]^=logical[i];
            degree[a]=0;
            if(b>=0) {
                residual[b]^=residual[a]; link[b]^=i;
                if(--degree[b]==1) queue[end++]=b;
            }
            residual[a]=0;                              // the edge explains the event at a
        }
        state[r]=stopped ? 2 : std::any_of(residual.begin(),residual.end(),[](byte_t x){return x>0;});
    }
}
