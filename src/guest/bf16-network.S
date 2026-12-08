// void bf16_dot_sites(float *out, const unsigned short *patches,
//                     const unsigned short *weights, unsigned sites, unsigned terms);
// Each lane is a separate dot product. The term order matches network.c.
// The bundled assembler predates RVV; the .word directives encode the mnemonics below.
.text
.balign 4
.global bf16_dot_sites
bf16_dot_sites:
    slli a5,a3,1
1:
    # vsetvli t0,a3,e16,m1,ta,ma
    .word (0xc8<<20)|(13<<15)|0x7057|(5<<7)
    # vle32.v v8,(a0)
    .word (1<<25)|(10<<15)|0x6007|(8<<7)
#ifdef BF16_ACC
    # vfncvtbf16.f.f.w v10,v8
    .word 0x480e9057|(1<<25)|(8<<20)|(10<<7)
    # vsetvli zero,t0,e16,m1,ta,ma with vtype.altfmt=1 (Zvfbfa)
    .word (0x1c8<<20)|(5<<15)|0x7057
#endif
    mv t1,a1
    mv t2,a2
    mv t3,a4
2:
    lhu t4,0(t2)
    # vmv.v.x v4,t4
    .word 0x5e004057|(29<<15)|(4<<7)
    # vle16.v v2,(t1)
    .word (1<<25)|(6<<15)|0x5007|(2<<7)
#ifdef BF16_ACC
    # vfmacc.vv v10,v4,v2 in BF16 format
    .word 0xb0001057|(1<<25)|(2<<20)|(4<<15)|(10<<7)
#else
    # vfwmaccbf16.vv v8,v2,v4
    .word 0xec001057|(1<<25)|(2<<20)|(4<<15)|(8<<7)
#endif
    add t1,t1,a5
    addi t2,t2,2
    addi t3,t3,-1
    bnez t3,2b
#ifdef BF16_ACC
    # vsetvli zero,t0,e16,m1,ta,ma
    .word (0xc8<<20)|(5<<15)|0x7057
    # vfwcvtbf16.f.f.v v8,v10
    .word 0x48069057|(1<<25)|(10<<20)|(8<<7)
#endif
    # vse32.v v8,(a0)
    .word (1<<25)|(10<<15)|0x6027|(8<<7)
    sub a3,a3,t0
    slli t1,t0,1
    add a1,a1,t1
    slli t1,t0,2
    add a0,a0,t1
    bnez a3,1b
    ret
