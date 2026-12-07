#include "../src/spike/stochastic.h"
extern "C" void nearest(uint32_t *x, unsigned n) {
    for (unsigned i=0;i<n;++i) x[i]=approx::e5m2(x[i]);
}
extern "C" uint32_t stochastic(uint32_t x, uint32_t word) {
    return approx::stochastic_e5m2(x,word);
}
