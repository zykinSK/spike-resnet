// Independent CPU oracle: round using the integer significand and the
// position relative to a midpoint, including the subnormal interval.
#include <bit>
#include <cmath>
#include <cstdint>
#include <algorithm>

static inline float round_grid(float v, int e, int m) {
    if (m == 23) return v;
    const unsigned raw=std::bit_cast<unsigned>(v);
    const unsigned sign=raw&0x80000000u, mag=raw&0x7fffffffu;
    if (e==8 && mag<0x800000u) { // binary32 zero or subnormal, no implicit one
        const unsigned step=1u<<(23-m);
        unsigned q=mag/step, tail=mag%step;
        if (tail>step/2 || (tail==step/2 && (q&1))) ++q;
        return std::bit_cast<float>(sign|(q*step));
    }
    const int exponent=int(mag>>23)-127, emin=2-(1<<(e-1));
    if (exponent<emin-m-1) return std::bit_cast<float>(sign);
    const int shift=23-m+std::max(0,emin-exponent);
    const unsigned unit=1u<<shift;
    const unsigned sig=(mag&0x7fffffu)|0x800000u;
    unsigned q=sig>>shift;
    const unsigned tail=sig%unit;
    if (tail>unit/2 || (tail==unit/2 && (q&1))) ++q;
    if (exponent<emin) return std::copysign(std::ldexp(float(q),emin-m),v);
    const unsigned rounded=(mag&0x7f800000u)-0x800000u+q*unit;
    if ((rounded>>23)>=unsigned(127+(1<<(e-1)))) return std::copysign(INFINITY,v);
    return std::bit_cast<float>(sign|rounded);
}

extern "C" void accumulate_grid(const float* x, const float* w, const float* b,
        int channels,int terms,int sites,int e,int m,float* out) {
    for (int c=0;c<channels;c++) {
        float* y=out+c*sites;
        std::fill_n(y,sites,b[c]);
        for (int k=0;k<terms;k++)
            for (int j=0;j<sites;j++)
                y[j]=round_grid(std::fma(w[c*terms+k],x[k*sites+j],y[j]),e,m);
    }
}
