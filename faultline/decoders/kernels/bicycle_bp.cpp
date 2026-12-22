// Min-sum BP+OSD for two-layer bicycle checks (six data neighbours and one readout).
// Arrays are row-major. One call owns all scratch space.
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
    const int E = 7*m;
    ldpc::bp::BpSparse h(m,n);
    for(int i=0;i<E;++i) h.insert_entry(i/7,col[i]);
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
                for(int i=j*7;i<j*7+7;++i) {
                    int a=std::abs(v[i]);
                    sign ^= v[i]<0;
                    if(a<mn){next=mn;mn=a;} else next=std::min(next,a);
                }
                for(int i=j*7;i<j*7+7;++i) {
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
                for(int i=j*7;i<j*7+7;++i) check^=bits[col[i]];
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
