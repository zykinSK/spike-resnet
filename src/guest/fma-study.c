// Fixed code and iteration counts. Only the two input arrays change between points.
#include "output.h"
enum { lanes = 1024, iterations = 256 };
static float a[lanes], b[lanes], out[lanes];
static unsigned flags[lanes];
static unsigned rng = 17651;
static unsigned random_word(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static unsigned long instret(void) {
    unsigned long value;
    __asm__ volatile ("rdinstret %0" : "=r"(value) :: "memory");
    return value;
}
int main(void) {
    extern volatile unsigned long tohost, fromhost;
    unsigned long argv[128];
    volatile unsigned long msg[8] __attribute__((aligned(64))) =
        {2011,(unsigned long)argv,sizeof(argv),0,0,0,0,0};
    __asm__ volatile ("fence" ::: "memory");
    tohost=(unsigned long)msg;
    while (!fromhost) {}
    fromhost=0;
    if (argv[0]!=3) return 2;
    unsigned zeros=0;
    for (const char *p=(const char*)argv[2]; *p; ++p) zeros=zeros*10+(*p-'0');
    if (zeros>lanes) return 2;
    unsigned short permutation[lanes];
    for (unsigned i=0;i<lanes;++i) {
        permutation[i]=i;
        a[i]=(float)(1025+(random_word()%1700))*0x1p-10f;
        b[i]=(float)(2001+(random_word()%1600))*0x1p-11f;
    }
    if (*(const char*)argv[3]=='r') {
        for (unsigned i=lanes-1;i;i--) {
            unsigned j=random_word()%(i+1),t=permutation[i];
            permutation[i]=permutation[j]; permutation[j]=t;
        }
    }
    for (unsigned i=0;i<zeros;i++) a[permutation[i]]=0;
    unsigned long start=instret();
    for (unsigned r=0;r<iterations;r++) {
        __asm__ volatile ("" ::: "memory");
        for (unsigned i=0;i<lanes;i++)
            __asm__ volatile ("fmadd.s %0,%1,%2,%3,rne" : "=f"(out[i]) : "f"(a[i]),"f"(b[i]),"f"(1.125f));
    }
    unsigned long count=instret()-start;
    // Replay once with clean sticky flags per lane, outside the measured guest loop.
    for (unsigned i=0;i<lanes;i++) {
        unsigned long f;
        __asm__ volatile ("csrw fflags,zero\n\tfmadd.s %0,%2,%3,%4,rne\n\tcsrr %1,fflags"
            : "=f"(out[i]),"=r"(f) : "f"(a[i]),"f"(b[i]),"f"(1.125f) : "memory");
        flags[i]=f;
    }
    write_output(&count,sizeof(count));
    write_output(out,sizeof(out));
    write_output(flags,sizeof(flags));
    return 0;
}
