// Independent oracle. Binary64 represents every finite product and exact sum
// here (at most 36 significant bits). Test the two adjacent midpoints of the
// returned code instead of reproducing the implementation's rounding algorithm.
#include "../src/spike/fp12-fma.h"
#include "../src/spike/fp8-accumulator.h"
#include <cmath>
#include <cstdio>

static double decode(unsigned code, unsigned m) {
    const unsigned unit=1u<<m, e=(code>>m)&15, frac=code&(unit-1);
    const double v=std::ldexp(double(frac+(e ? unit : 0)), int(e ? e : 1)-7-int(m));
    return (code & (16*unit)) ? -v : v;
}

int main() {
    uint64_t finite=0, different=0;
    double grid[4096], mid[1920];
    for (unsigned i=0;i<4096;++i) grid[i]=decode(i,7);
    // Virtual endpoint 256 defines the overflow midpoint at 255.5.
    for (unsigned i=0;i<1920;++i) mid[i]=(grid[i]+grid[i+1])/2;
    for (unsigned x=0;x<256;++x) for (unsigned w=0;w<256;++w) {
        const double product=decode(x,3)*decode(w,3);
        for (unsigned c=0;c<4096;++c) {
            const unsigned r=fp12::fma(x,w,c), mag=r&2047;
            bool ok;
            if ((x&127)==127 || (w&127)==127 || (c&2047)>1920) ok=r==0x7c0;
            else if ((c&2047)==1920) ok=r==c;
            else {
                const double exact=product+grid[c], v=std::abs(exact);
                // Binary64 is exact. Casting once to binary32 reproduces RN32 FMA.
                const auto old=xfp8_acc::quantize<4,7>(std::bit_cast<uint32_t>(float(exact)));
                different += old != fp12::unpack(r);
                ++finite;
                ok=(r>>11)==unsigned(std::signbit(exact)) && mag<=1920 &&
                    (!mag || v>mid[mag-1] || (v==mid[mag-1] && !(mag&1))) &&
                    (mag==1920 || v<mid[mag] || (v==mid[mag] && !(mag&1)));
            }
            if (!ok) {
                std::fprintf(stderr,"x=%02x w=%02x c=%03x result=%03x\n",x,w,c,r);
                return 1;
            }
        }
    }
    std::puts("E4M3FN x E4M3FN + E4M7: all 268435456 packed triples passed");
    std::printf("finite=%llu via_binary32_differences=%llu\n",
                (unsigned long long)finite, (unsigned long long)different);
    return different != 0;
}
