#pragma once

#include "bf16-operand.h"
#include "mxfp4-ops.h"

extern const unsigned char packed_weights[];
extern const float layer_biases[];

typedef struct {
    const unsigned char *weights;
    const float *biases;
    unsigned layer;
} Parameters;

typedef struct {
    const unsigned char *weights;
    const float *bias;
    unsigned formats;
    unsigned w_stride, x_stride;
} MxLayer;

static unsigned mx_row_bytes(unsigned terms, unsigned bf) {
    return bf ? 2 * terms : ((terms + 31) / 32) * 17;
}

static MxLayer mx_layer(Parameters *params, unsigned rows, unsigned terms) {
    const unsigned bf = (MX_BF16_WEIGHTS >> params->layer) & 1;
    const MxLayer layer = {
        params->weights, params->biases, (MX_BF16_ACTIVATIONS ? MX_X_BF : 0) | (bf ? MX_W_BF : 0),
        mx_row_bytes(terms, bf), mx_row_bytes(terms, MX_BF16_ACTIVATIONS),
    };
    params->weights += rows * layer.w_stride;
    params->biases += rows;
    ++params->layer;
    return layer;
}

static void mx_pack_input(const float *values, unsigned terms, unsigned char *out) {
#if MX_BF16_ACTIVATIONS
    for (unsigned i = 0; i < terms; ++i) {
        const unsigned short bits = bf16_operand(values[i]);
        out[2 * i] = bits;
        out[2 * i + 1] = bits >> 8;
    }
#else
    for (unsigned start = 0; start < terms; start += 32, out += 17) {
        const unsigned count = terms - start < 32 ? terms - start : 32;
        const unsigned factor = mx_scale(values + start, count);
        const unsigned long lo = mx_pack(values + start, count < 16 ? count : 16, factor);
        const unsigned long hi = count > 16 ? mx_pack(values + start + 16, count - 16, factor) : 0;
        out[0] = factor;
        for (unsigned i = 0; i < 8; ++i) {
            out[1 + i] = lo >> (8 * i);
            out[9 + i] = hi >> (8 * i);
        }
    }
#endif
}

static float mx_reduce(const MxLayer *layer, unsigned row, const unsigned char *patch, unsigned terms) {
    const unsigned char *weights = layer->weights + row * layer->w_stride;
    const unsigned w_block = layer->formats & MX_W_BF ? 64 : 17;
    const unsigned x_block = MX_BF16_ACTIVATIONS ? 64 : 17;
    union { float value; unsigned bits; } sum = {.value = layer->bias[row]};
    for (unsigned start = 0, block = 0; start < terms; start += 32, ++block) {
        const unsigned count = terms - start < 32 ? terms - start : 32;
        sum.bits = mx_dot(sum.bits, patch + block * x_block, weights + block * w_block,
                          count, layer->formats);
    }
    return sum.value;
}

static void mx_conv(const float *input, int cin, int side, int cout, int stride,
                    Parameters *params, float *output, int relu) {
    // Both maxima occur in the 32x32 stage with 16 input channels.
    static float padded[16 * 34 * 34];
    static unsigned char patches[32 * 32 * 16 * 9 * 2];
    float values[64 * 9];
    const int width = side + 2;
    const int dst = side / stride;
    const int sites = dst * dst;
    const unsigned terms = cin * 9;
    const MxLayer layer = mx_layer(params, cout, terms);
    for (int ch = 0; ch < cin; ++ch) {
        float *plane = padded + ch * width * width;
        for (int i = 0; i < width * width; ++i) plane[i] = 0;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                plane[(y + 1) * width + x + 1] = input[(ch * side + y) * side + x];
    }
    for (int y = 0; y < dst; ++y)
        for (int x = 0; x < dst; ++x) {
            unsigned term = 0;
            for (int ch = 0; ch < cin; ++ch) {
                const float *plane = padded + ch * width * width + stride * (y * width + x);
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx)
                        values[term++] = plane[ky * width + kx];
            }
            mx_pack_input(values, terms, patches + (y * dst + x) * layer.x_stride);
        }
    for (int oc = 0; oc < cout; ++oc)
        for (int i = 0; i < sites; ++i) {
            const float value = mx_reduce(&layer, oc, patches + i * layer.x_stride, terms);
            output[oc * sites + i] = relu && value < 0 ? 0 : value;
        }
}

static void mx_classifier(Parameters *params, const float pool[64], float logits[10]) {
    const MxLayer layer = mx_layer(params, 10, 64);
    unsigned char patch[64 * 2];
    mx_pack_input(pool, 64, patch);
    for (unsigned i = 0; i < 10; ++i) logits[i] = mx_reduce(&layer, i, patch, 64);
}
