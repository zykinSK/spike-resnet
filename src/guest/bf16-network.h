#pragma once
#include "bf16-operand.h"

extern void bf16_dot_sites(float *output, const unsigned short *patches,
                           const unsigned short *weights, unsigned sites, unsigned terms);

static void bf16_conv(const float *input, int cin, int side, int cout, int stride,
                      const float *kernel, const float *bias, float *output, int relu) {
    // The largest spatial stage is 16 channels at 32 x 32.
    static unsigned short padded[16 * 34 * 34];
    static unsigned short patches[16 * 9 * 32 * 32];
    unsigned short row[64 * 9];
    const int width = side + 2;
    const int dst = side / stride;
    const int sites = dst * dst;
    const int terms = cin * 9;
    for (int ch = 0; ch < cin; ++ch) {
        unsigned short *plane = padded + ch * width * width;
        for (int i = 0; i < width * width; ++i) plane[i] = 0;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                plane[(y+1)*width+x+1] = bf16_operand(input[(ch*side+y)*side+x]);
        for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx) {
                unsigned short *patch = patches + (ch*9+ky*3+kx)*sites;
                for (int y = 0; y < dst; ++y)
                    for (int x = 0; x < dst; ++x)
                        patch[y*dst+x] = plane[(y*stride+ky)*width+x*stride+kx];
            }
    }
    for (int oc = 0; oc < cout; ++oc) {
        for (int i = 0; i < terms; ++i) row[i] = bf16_operand(kernel[oc*terms+i]);
        float *plane = output + oc*sites;
        for (int i = 0; i < sites; ++i) plane[i] = bias[oc];
        bf16_dot_sites(plane, patches, row, sites, terms);
        if (relu)
            for (int i = 0; i < sites; ++i)
                if (plane[i] < 0) plane[i] = 0;
    }
}

static void bf16_classifier(const float *params, const float pool[64], float logits[10]) {
    unsigned short patches[64 * 10], row[64];
    for (int k = 0; k < 64; ++k) {
        row[k] = bf16_operand(pool[k]);
        for (int c = 0; c < 10; ++c) patches[k*10+c] = bf16_operand(params[c*64+k]);
    }
    for (int c = 0; c < 10; ++c) logits[c] = params[640+c];
    bf16_dot_sites(logits, patches, row, 10, 64);
}
