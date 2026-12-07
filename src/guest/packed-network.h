// The exported payload stores a sequence of layer tensors plus a separate FP32 bias array.
extern const unsigned char packed_weights[];
extern const float layer_biases[];
extern const unsigned layer_shapes[20][3]; // output count, reduction length, BF16 flag
static float weights[268336+698];
static unsigned active_layer;
static inline float from_bits(unsigned bits) {
    union { unsigned bits; float value; } v={bits};
    return v.value;
}
static inline float activation_operand(float value) {
    union { float value; unsigned bits; } v={value};
    return from_bits((v.bits+0x7fff+((v.bits>>16)&1)) & 0xffff0000u);
}
static void mark_layer(void) {
    ++active_layer;
    __asm__ volatile ("csrw mscratch,%0" :: "r"((unsigned long)active_layer) : "memory");
}
static unsigned long retired_now(void) {
    unsigned long count;
    __asm__ volatile ("rdinstret %0" : "=r"(count) :: "memory");
    return count;
}
static void prepare_weights(void) {
    static const float levels[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
    const unsigned char *src=packed_weights;
    const float *bias=layer_biases;
    float *dst=weights;
    for(unsigned l=0;l<20;++l) {
        unsigned rows=layer_shapes[l][0], terms=layer_shapes[l][1];
        for(unsigned r=0;r<rows;++r) {
            if(layer_shapes[l][2]) {
                for(unsigned k=0;k<terms;k++,src+=2)
                    *dst++=from_bits(((unsigned)src[0]<<16)|((unsigned)src[1]<<24));
            } else {
                for(unsigned start=0;start<terms;start+=32,src+=17) {
                    float scale=from_bits(src[0] ? (unsigned)src[0]<<23 : 0x00400000u);
                    for(unsigned k=0;k<32 && start+k<terms;k++)
                        *dst++=scale*levels[(src[1+k/2]>>(4*(k%2)))&15];
                }
            }
        }
        for(unsigned i=0;i<rows;i++) *dst++=*bias++;
    }
}
