.section .text.start,"ax"
.global _start
_start:
    la sp, stack_top
    li t0, 0x6000
    csrs mstatus, t0
    call main
    slli a0, a0, 1
    ori a0, a0, 1
    la t0, tohost
    sd a0, 0(t0)
1:  j 1b

.section .tohost,"aw"
.balign 64
.global tohost, fromhost
tohost: .dword 0
.balign 64
fromhost: .dword 0
