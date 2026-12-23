// Local comparisons at identical E5M2 factors on the narrow network's trajectory.
#include "../spike/rounding.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <algorithm>

static float round5(float v) {
    return std::bit_cast<float>(approx::e5m2(std::bit_cast<uint32_t>(v)));
}

extern "C" void trace(const float* x, const float* w, const float* bias, int channels,
                      int terms, int sites, float* result, double* metrics, int64_t* gaps) {
    for (int c=0; c<channels; ++c) for (int j=0; j<sites; ++j) {
        float s=bias[c], wide=s, block=s, part=0;
        for (int i=0; i<terms; ++i) {
            float a=x[i*sites+j], b=w[c*terms+i], p=a*b;
            float v=std::fma(a,b,s), q=round5(v);
            float next=std::fma(a,b,wide);
            float bp=round5(std::fma(a,b,part));
            // All products are exactly representable in FP32.
            double exact=double(s)+double(p);
            metrics[0]++;
            metrics[1]+=p!=0;
            metrics[2]+=p!=0 && q==s;
            metrics[3]+=p!=0 && next==wide;
            metrics[4]+=p!=0 && bp==part;
            metrics[5]+=v!=0 && q==0;
            metrics[6]+=!std::isfinite(q);
            metrics[20]+=std::isnan(q);
            metrics[21]+=std::isinf(q);
            metrics[22]+=q==0;
            metrics[23]+=s==0;
            metrics[7]+=std::abs(p);
            metrics[8]+=q==s ? std::abs(p) : 0;
            metrics[9]+=std::abs(q-exact);
            metrics[10]+=p!=0 && q==s && v==s;
            metrics[11]=std::max(metrics[11],double(std::abs(p)));
            metrics[12]=std::max(metrics[12],double(std::abs(q)));
            // A disagreement with direct RNE requires v exactly at a midpoint.
            // Compare the residual to half of the grid spacing on v's binade.
            float mag=std::abs(v);
            float half=std::max(0x1p-17f,std::bit_cast<float>(
                std::bit_cast<uint32_t>(mag)&0x7f800000u)*0.125f);
            if (std::abs(v-q)==half) {
                metrics[13]++;
                metrics[14]+=p!=0 && q==s;
                metrics[15]+=(v>q && exact>v) || (v<q && exact<v);
            }
            if (p!=0 && s!=0 && i) {
                int gap=int(std::bit_cast<uint32_t>(std::abs(s))>>23)
                       -int(std::bit_cast<uint32_t>(std::abs(p))>>23);
                // Separate a right shift of the accumulator (gap < 0) from no shift.
                int k=(std::clamp(gap,-1,6)+1)*2;
                gaps[k]++;
                gaps[k+1]+=q==s;
                if (q==s && gap<=2 && std::abs(s)<0x1p-14f) metrics[17]++;
                if (q==s && gap<=2 && !metrics[18]) {
                    metrics[18]=s;
                    metrics[19]=p;
                }
            }
            if (i==0) metrics[16]+=q!=v;
            s=q;
            wide=next;
            part=bp;
            if ((i+1)%8==0 || i+1==terms) {
                block+=part;
                part=0;
            }
        }
        int index=c*sites+j, size=channels*sites;
        result[index]=s;
        result[index+size]=wide;
        result[index+2*size]=block;
    }
}
