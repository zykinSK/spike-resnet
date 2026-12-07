// First 3x3 convolution in residual group 1, block 1 (16 -> 16 at 32x32).
#include "output.h"
enum { channels=16, terms=144, sites=1024, blocks=(terms+31)/32 };
extern const unsigned char packed[channels][blocks][17];
extern const float patches[terms][sites], bias[channels];
static float output[channels][sites];
#if PREDECODE
static float expanded[channels][terms];
#endif

static inline unsigned long retired(void) {
    unsigned long value;
    __asm__ volatile ("rdinstret %0" : "=r"(value) :: "memory");
    return value;
}
static float scale(unsigned byte) {
    union { unsigned bits; float value; } number;
    number.bits=byte ? byte<<23 : 0x00400000U;
    return number.value;
}
static float element(const unsigned char* block,int k,float factor) {
    static const float table[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
    unsigned code=(block[1+k/2] >> (4*(k%2))) & 15;
    return table[code]*factor;
}
__attribute__((noinline))
static void add_plane(float *sum,const float *input,float weight) {
    for(int s=0;s<sites;++s) sum[s]+=input[s]*weight;
}
__attribute__((noinline))
static void convolution(void) {
    for(int oc=0;oc<channels;++oc) {
        for(int s=0;s<sites;++s) output[oc][s]=bias[oc];
        for(int block=0;block<blocks;++block) {
#if !PREDECODE
            const unsigned char* src=packed[oc][block];
            float factor=scale(src[0]);
#endif
            for(int k=0;k<32 && block*32+k<terms;++k) {
                int t=block*32+k;
#if PREDECODE
                float weight=expanded[oc][t];
#else
                float weight=element(src,k,factor);
#endif
                add_plane(output[oc],patches[t],weight);
            }
        }
    }
}

int main(void) {
    unsigned long start=retired();
#if PREDECODE
    for(int oc=0;oc<channels;++oc) {
        for(int block=0;block<blocks;++block) {
            const unsigned char* src=packed[oc][block];
            float factor=scale(src[0]);
            for(int k=0;k<32 && block*32+k<terms;++k)
                expanded[oc][block*32+k]=element(src,k,factor);
        }
    }
#endif
    unsigned long ready=retired();
    for(int n=0;n<REPEATS;++n) {
        __asm__ volatile ("" ::: "memory");
        convolution();
    }
    unsigned long end=retired();
    unsigned long stats[2]={ready-start,end-ready};
    write_output(stats,sizeof(stats));
    write_output(output,sizeof(output));
    return 0;
}
