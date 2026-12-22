// Bit-level union-find and six-bit min-sum BP+OSD kernels. Arrays are row-major.
// One call owns all scratch space.
#include <algorithm>
#include <numeric>
#include <cstdint>
#include "osd.hpp"
using std::vector;
using byte_t = uint8_t;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static int flip6(int x, int bit) {
    int y = (x & 63) ^ (1 << bit);
    return y < 32 ? y : y - 64;
}
static int sat(int x) { return std::max(-32, std::min(31, x)); }

// Field 1 = first V->C word, 2 = channel, 3 = final decision,
// 4 = independent bit faults on all V->C transfers, 5 = first C->V word.
API void minsum(int n, int m, int rows, int llr, const int* col, const byte_t* syn,
                int field, const int* positions, const byte_t* masks,
                byte_t* out, byte_t* fallback) {
    const int E = 6*m;
    ldpc::bp::BpSparse h(m,n);
    for(int i=0;i<E;++i) h.insert_entry(i/6,col[i]);
    vector<double> probs(n,1./(1+std::exp(llr/4.))), posterior(n);
    ldpc::osd::OsdDecoder osd(h,ldpc::osd::OSD_0,0,probs);
    vector<int> prior(n), v(E), c(E), sums(n);
    vector<byte_t> s(m), bits(n);
    for(int r=0;r<rows;++r) {
        std::copy_n(syn+r*m,m,s.begin());
        const int at=positions[r]/6, bit=positions[r]%6;
        std::fill(prior.begin(),prior.end(),llr);
        if(field==2) prior[at]=flip6(prior[at],bit);
        for(int i=0;i<E;++i) v[i]=prior[col[i]];
        if(field==1) v[at]=flip6(v[at],bit);
        bool valid=false;
        for(int it=0;it<12;++it) {
            if(field==4) for(int i=0;i<E;++i) {
                int z=(v[i]&63)^masks[(r*12+it)*E+i];
                v[i]=z<32?z:z-64;
            }
            sums=prior;
            for(int j=0;j<m;++j) {
                int sign=s[j], mn=33, next=33;
                for(int i=j*6;i<j*6+6;++i) {
                    int a=std::abs(v[i]);
                    sign ^= v[i]<0;
                    if(a<mn){next=mn;mn=a;} else next=std::min(next,a);
                }
                for(int i=j*6;i<j*6+6;++i) {
                    int a=std::abs(v[i])==mn?next:mn;
                    a=(3*a+2)/4;
                    c[i]=(sign^(v[i]<0))?-a:a;
                    if(it==0 && field==5 && i==at) c[i]=flip6(c[i],bit);
                    sums[col[i]]+=c[i];
                }
            }
            for(int j=0;j<n;++j) bits[j]=sums[j]<0;
            valid=true;
            for(int j=0;j<m && valid;++j) {
                int check=s[j];
                for(int i=j*6;i<j*6+6;++i) check^=bits[col[i]];
                valid=!check;
            }
            if(valid) break;
            for(int i=0;i<E;++i) v[i]=sat(sums[col[i]]-c[i]);
        }
        fallback[r]=!valid;
        if(!valid) {
            std::copy(sums.begin(),sums.end(),posterior.begin());
            bits=osd.decode(s,posterior);
        }
        if(field==3) bits[positions[r]]^=1;
        std::copy(bits.begin(),bits.end(),out+r*n);
    }
}

// Unit edges grow by half steps in parallel, merge in canonical edge order.
// A changed initial parent is a phantom union. It cannot create a cycle:
// only one initial self pointer can change. Out-of-range pointers trap.
API void uf(int n,int E,int rows,const int* endpoints,const byte_t* syn,
            int field,int bit,const int* positions,byte_t* out,byte_t* trap) {
    vector<int> parent(n), boundary(n), degree(n), link(n), queue(n), full(E);
    vector<byte_t> odd(n), touch(n), grow(E), active(n), residual(n);
    for(int r=0;r<rows;++r) {
        auto y=out+r*E;
        int loc=positions[r];
        std::iota(parent.begin(),parent.end(),0);
        std::fill(boundary.begin(),boundary.end(),-1);
        std::fill(touch.begin(),touch.end(),0);
        std::fill(grow.begin(),grow.end(),0);
        std::copy_n(syn+r*n,n,odd.begin());
        residual=odd;
        if(field==1) odd[loc]^=1;
        if(field==2) {
            parent[loc]^=1<<bit;
            if(parent[loc]>=n) {trap[r]=1;continue;}
        }
        if(field==3) grow[loc]^=1<<bit;
        if(field==4) touch[loc]^=1;
        auto root=[&](int a) {
            while(parent[a]!=a) a=parent[a];
            return a;
        };
        int used=0;
        for(int step=0;;++step) {
            bool any=false;
            for(int j=0;j<n;++j) {
                int p=parent[j]=root(j);
                active[j]=odd[p]&&!touch[p];
                any|=active[j];
            }
            if(!any && !(field==3 && bit==1 && step==0)) break;
            if(step>2*n+2) {trap[r]=1;break;}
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
            if(!change) {trap[r]=1;break;}
        }
        // Peel the physical forest. One open boundary edge per cluster.
        std::fill(degree.begin(),degree.end(),0);
        std::fill(link.begin(),link.end(),0);
        for(int j=0;j<n;++j) if(parent[j]==j && boundary[j]>=0) full[used++]=boundary[j];
        for(int t=0;t<used;++t) {
            int i=full[t], a=endpoints[2*i], b=endpoints[2*i+1];
            ++degree[a]; link[a]^=i;
            if(b>=0){++degree[b]; link[b]^=i;}
        }
        int end=0;
        for(int j=0;j<n;++j) if(degree[j]==1) queue[end++]=j;
        for(int t=0;t<end;++t) {
            int a=queue[t];
            if(!degree[a]) continue;
            int i=link[a], b=endpoints[2*i]^endpoints[2*i+1]^a;
            y[i]=residual[a];
            degree[a]=0;
            if(b>=0) {
                residual[b]^=residual[a];link[b]^=i;
                if(--degree[b]==1) queue[end++]=b;
            }
        }
    }
}
