#include "output.h"
#include "bf16-operand.h"
#include "mxfp4-ops.h"

static void pack_row(const float *values, unsigned char block[17]) {
    block[0] = mx_scale(values, 32);
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned long word = mx_pack(values + 16 * half, 16, block[0]);
        for (unsigned i = 0; i < 8; ++i) block[1 + 8 * half + i] = word >> (8 * i);
    }
}

int main(void) {
    const float x[32] = {
        0, -.0f, .25f, -.25f, .75f, -.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5, -5,
        6, -6, .5f, -.5f, 1, -1, 1.5f, -1.5f, 2, -2, 3, -3, 4, -4, 6, -6,
    };
    float w[32];
    unsigned short x_bf[32], w_bf[32];
    for (unsigned i = 0; i < 32; ++i) {
        w[i] = x[31 - i] / 8;
        x_bf[i] = bf16_operand(x[i]);
        w_bf[i] = bf16_operand(w[i]);
    }
    unsigned char x_mx[17], w_mx[17];
    pack_row(x, x_mx);
    pack_row(w, w_mx);
    write_output(x_mx, 17);
    write_output(w_mx, 17);
    const unsigned counts[] = {1, 15, 16, 17, 31, 32};
    for (unsigned fmt = 0; fmt < 4; ++fmt)
        for (unsigned i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i) {
            const unsigned char *a = fmt & MX_X_BF ? (const unsigned char *)x_bf : x_mx;
            const unsigned char *b = fmt & MX_W_BF ? (const unsigned char *)w_bf : w_mx;
            const unsigned result = mx_dot(0xbe000000, a, b, counts[i], fmt); // bias -0.125
            write_output(&result, sizeof(result));
        }

    // Three increments of one each tie at 2^24; ordering rounds each one down.
    const unsigned char ones[] = {127, 0x22, 0x02};
    // 0.5 * 2^-127, multiplied by one, produces an FP32 subnormal.
    const unsigned char half_min[] = {0, 0x01};
    // The full scale byte 255 denotes NaN.
    const unsigned char nan_block[] = {255, 0x00};
    const unsigned probes[] = {
        mx_dot(0x4b800000, ones, ones, 3, 0),
        mx_dot(0, half_min, ones, 1, 0),
        mx_dot(0, nan_block, ones, 1, 0),
        mx_scale(x, 2),
    };
    write_output(probes, sizeof(probes));
    return 0;
}
