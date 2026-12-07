// void vector_row(float *out, const uint16_t *patches, const uint16_t *weights, unsigned sites)
// GNU binutils 2.35 predates Zvfbfwma. Encode the six RVV instructions using
// their standard opcode fields. a0=x10, a1=x11, a2=x12, a3=x13, t0..t2=x5..7.
.text
.balign 4
.global vector_row
vector_row:
1:
    # vsetvli t0,a3,e16,m1,ta,ma
    .word (0xc8<<20)|(13<<15)|0x7057|(5<<7)
    # vle32.v v8,(a0)   FP32 accumulator group v8:v9
    .word (1<<25)|(10<<15)|0x6007|(8<<7)
    mv t1,a1
    mv t2,a2
    li a4,144
    li a6,2048
2:
    lhu a5,0(t2)
    # vmv.v.x v4,a5
    .word 0x5e004057|(15<<15)|(4<<7)
    # vle16.v v2,(t1)
    .word (1<<25)|(6<<15)|0x5007|(2<<7)
    # vfwmaccbf16.vv v8,v2,v4
    .word 0xec001057|(1<<25)|(2<<20)|(4<<15)|(8<<7)
    add t1,t1,a6
    addi t2,t2,2
    addi a4,a4,-1
    bnez a4,2b
    # vse32.v v8,(a0)
    .word (1<<25)|(10<<15)|0x6027|(8<<7)
    sub a3,a3,t0
    slli a5,t0,1
    add a1,a1,a5
    slli a5,t0,2
    add a0,a0,a5
    bnez a3,1b
    ret
