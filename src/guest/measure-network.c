// Link with --wrap=main to report the retired instructions for the full guest run.
#include "output.h"

extern int __real_main(void);

int __wrap_main(void) {
    unsigned long before, after;
    __asm__ volatile ("rdinstret %0" : "=r"(before) :: "memory");
    const int status = __real_main();
    __asm__ volatile ("rdinstret %0" : "=r"(after) :: "memory");
    if (status == 0) {
        const unsigned long total = after - before;
        write_output(&total, sizeof(total));
    }
    return status;
}
