// NCHW inference for the CIFAR ResNet-20 with option-A shortcuts.
// Weights include the batch-normalization scale and bias (inference mode).
#include "output.h"
#include "dataset.h"
#ifndef BLOCKS_PER_STAGE
#define BLOCKS_PER_STAGE 3
#endif
extern const float images[];
#ifdef PACKED_NETWORK
#include "packed-network.h"
#else
extern const float weights[];
#define activation_operand(value) (value)
#define mark_layer() ((void)0)
#endif
static float activations[3][16 * 32 * 32];
static float padded[16 * 34 * 34];

// In the stochastic experiment the random stream advances once per dynamic FMA.
// Volatile assembly fixes the order even when the compiler unrolls independent sums.
static inline float multiply_add(float a,float b,float sum) {
#ifdef ORDERED_FMA
    __asm__ volatile ("fmadd.s %0,%1,%2,%0" : "+f"(sum) : "f"(a),"f"(b));
    return sum;
#else
    return a*b+sum;
#endif
}

// An optional guest-side blocked reduction uses FP8-rounded fmadd.s for
// partial sums and ordinary FP32 fadd.s for joins. Keep bias in the wide sum.
#ifdef BLOCK_SIZE
#if BLOCK_SIZE < 1 || !defined(ORDERED_FMA)
#error "Blocked reduction requires a positive BLOCK_SIZE and ORDERED_FMA"
#endif
typedef struct { float total, partial; int used; } Reduction;
static inline Reduction begin_sum(float bias) { return (Reduction){bias,0,0}; }
static inline void add_term(Reduction *r,float a,float b) {
    r->partial = multiply_add(a,b,r->partial);
    if (++r->used == BLOCK_SIZE) {
        r->total += r->partial;
        r->partial = 0;
        r->used = 0;
    }
}
static inline float finish_sum(Reduction r) { return r.used ? r.total+r.partial : r.total; }
#else
typedef float Reduction;
static inline Reduction begin_sum(float bias) { return bias; }
static inline void add_term(Reduction *r,float a,float b) { *r = multiply_add(a,b,*r); }
static inline float finish_sum(Reduction r) { return r; }
#endif

static void conv(const float *input, int cin, int side, int cout, int stride,
                 const float **parameters, float *output, int relu) {
    mark_layer();
    const int width = side + 2;
    const int dst = side / stride;
    const float *kernel = *parameters;
    const float *bias = kernel + 9 * cin * cout;
    *parameters = bias + cout;
    for (int ch = 0; ch < cin; ++ch) {
        float *plane = padded + ch * width * width;
        for (int i = 0; i < width * width; ++i) plane[i] = 0;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                plane[(y+1)*width+x+1] = activation_operand(input[(ch*side+y)*side+x]);
    }
    for (int oc = 0; oc < cout; ++oc) {
        for (int y = 0; y < dst; ++y) {
            for (int x = 0; x < dst; ++x) {
                Reduction acc = begin_sum(bias[oc]);
                const float *w = kernel + oc * cin * 9;
                const float *p = padded + stride * (y * width + x);
                for (int ch = 0; ch < cin; ++ch, w += 9, p += width * width) {
                    for (int ky = 0; ky < 3; ++ky) {
                        const float *r = p + ky * width;
                        add_term(&acc,r[0],w[ky*3]);
                        add_term(&acc,r[1],w[ky*3+1]);
                        add_term(&acc,r[2],w[ky*3+2]);
                    }
                }
                float sum = finish_sum(acc);
                output[(oc*dst+y)*dst+x] = relu && sum < 0 ? 0 : sum;
            }
        }
    }
}

static void infer(const float *image, float logits[10]) {
    const float *params = weights;
    float *current = activations[0], *mid = activations[1], *next = activations[2];
    int side = 32, cin = 16;
    conv(image, 3, side, cin, 1, &params, current, 1);
    for (int stage = 0; stage < 3; ++stage) {
        const int cout = 16 << stage;
        for (int block = 0; block < BLOCKS_PER_STAGE; ++block) {
            const int stride = cin == cout ? 1 : 2;
            const int size = side / stride;
            conv(current, cin, side, cout, stride, &params, mid, 1);
            conv(mid, cout, size, cout, 1, &params, next, 0);
            for (int oc = 0; oc < cout; ++oc) {
                const int ic = oc - (cout - cin) / 2;
                for (int y = 0; y < size; ++y) {
                    for (int x = 0; x < size; ++x) {
                        const int dst = (oc*size+y)*size+x;
                        float v = next[dst];
                        if (ic >= 0 && ic < cin)
                            v += current[(ic*side + y*stride)*side + x*stride];
                        next[dst] = v > 0 ? v : 0;
                    }
                }
            }
            float *swap = current;
            current = next;
            next = swap;
            cin = cout;
            side = size;
        }
    }
    float pool[64];
    for (int c = 0; c < 64; ++c) {
        float s = 0;
        for (int k = 0; k < 64; ++k) s += current[c*64+k];
        pool[c] = activation_operand(s / 64);
    }
    mark_layer();
    for (int c = 0; c < 10; ++c) {
        Reduction s = begin_sum(params[640+c]);
        for (int k = 0; k < 64; ++k) add_term(&s,params[c*64+k],pool[k]);
        logits[c] = finish_sum(s);
    }
}

#ifdef RANGE_INPUT
static int first_image;
#endif
static int requested_count(void) {
    extern volatile unsigned long tohost, fromhost;
    unsigned long args[128];
    volatile unsigned long msg[8] __attribute__((aligned(64))) = {
        2011, (unsigned long)args, sizeof(args), 0, 0, 0, 0, 0
    };
    __asm__ volatile ("fence" ::: "memory");
    tohost = (unsigned long)msg;
    while (!fromhost) {}
    fromhost = 0;
    __asm__ volatile ("fence" ::: "memory");
    if (msg[0] != 0) return -1;
    if (args[0] == 1) return IMAGE_COUNT;
#ifdef RANGE_INPUT
    if (args[0] != 3) return -1;
    for (const char *s = (const char *)args[3]; *s; ++s) {
        if (*s < '0' || *s > '9') return -1;
        first_image = first_image*10 + (*s-'0');
        if (first_image >= IMAGE_COUNT) return -1;
    }
#endif
    int n = 0;
    for (const char *s = (const char *)args[2]; *s; ++s) {
        if (*s < '0' || *s > '9') return -1;
        n = n*10 + (*s-'0');
        if (n > IMAGE_COUNT) return -1;
    }
#ifdef RANGE_INPUT
    if (first_image + n > IMAGE_COUNT) return -1;
#endif
    return n;
}

int main(void) {
    const int count = requested_count();
    if (count <= 0) return 2;
#ifdef PACKED_NETWORK
    unsigned long start=retired_now();
    prepare_weights();
    unsigned long setup=retired_now()-start;
#endif
    for (int i = 0; i < count; ++i) {
#ifdef PACKED_NETWORK
        active_layer=0;
        start=retired_now();
#endif
        float logits[10];
#ifdef RANGE_INPUT
        infer(images + (first_image+i)*3072, logits);
#else
        infer(images + i*3072, logits);
#endif
#ifdef PACKED_NETWORK
        unsigned long counts[2]={setup,retired_now()-start};
        write_output(counts,sizeof(counts));
#endif
        write_output(logits, sizeof(logits));
    }
    return 0;
}
