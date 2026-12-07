// Spike's front-end server accepts the Linux write syscall via HTIF.
static void write_output(const void *data, unsigned long size) {
    extern volatile unsigned long tohost, fromhost;
    volatile unsigned long message[8] __attribute__((aligned(64))) = {
        64, 1, (unsigned long)data, size, 0, 0, 0, 0
    };
    __asm__ volatile ("fence" ::: "memory");
    tohost = (unsigned long)message;
    while (fromhost == 0) {}
    fromhost = 0;
    __asm__ volatile ("fence" ::: "memory");
}
