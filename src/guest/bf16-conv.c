#include "output.h"
enum { channels=16, terms=144, sites=1024 };
extern const unsigned short patches[terms][sites], weights[channels][terms];
extern const float bias[channels];
extern void vector_row(float*,const unsigned short*,const unsigned short*,unsigned);
static float output[channels][sites];

static inline unsigned long retired(void) {
    unsigned long n;
    __asm__ volatile ("rdinstret %0":"=r"(n)::"memory");
    return n;
}
static inline float expand(unsigned short bf) {
    union { unsigned bits; float value; } x={(unsigned)bf<<16};
    return x.value;
}
#if EXPANDED
static float x32[terms][sites],w32[channels][terms];
#endif
int main(void) {
    unsigned long lanes=1;
#if VECTOR
    // Enable vector state and read the actual register length in bytes.
    __asm__ volatile ("csrs mstatus,%1\n\tcsrr %0,0xc22":"=r"(lanes):"r"(0x600UL):"memory");
    lanes/=2;
#elif EXPANDED
    for(int k=0;k<terms;k++)
        for(int i=0;i<sites;i++) x32[k][i]=expand(patches[k][i]);
    for(int c=0;c<channels;c++)
        for(int k=0;k<terms;k++) w32[c][k]=expand(weights[c][k]);
#endif
    unsigned long start=retired();
    for(int r=0;r<REPEATS;r++) {
        __asm__ volatile ("" ::: "memory");
        for(int c=0;c<channels;c++) {
            for(int i=0;i<sites;i++) output[c][i]=bias[c];
#if VECTOR
            vector_row(output[c],patches[0],weights[c],sites);
#else
            for(int i=0;i<sites;i++) {
                float sum=output[c][i];
                for(int k=0;k<terms;k++) {
#if EXPANDED
                    sum+=w32[c][k]*x32[k][i];
#else
                    sum+=expand(weights[c][k])*expand(patches[k][i]);
#endif
                }
                output[c][i]=sum;
            }
#endif
        }
    }
    unsigned long stats[3]={lanes,retired()-start,0};
    __asm__ volatile ("csrr %0,fflags":"=r"(stats[2]));
    write_output(stats,sizeof(stats));
    write_output(output,sizeof(output));
    return 0;
}
