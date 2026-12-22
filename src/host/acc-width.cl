// FP32 FMA, then round the running state to a configurable IEEE-like grid.
// All normal exponents except the all-ones field, gradual underflow, ties to even.
#pragma OPENCL FP_CONTRACT OFF
inline float grid(float x, int e, int m) {
    if (m == 23) return x;
    uint shift = 23 - m, step = 1u << shift;
    uint bits = as_uint(fabs(x));
    float a = as_float((bits + (step/2 - 1) + ((bits >> shift)&1u)) & ~(step-1));
    if (e < 8) {
        int emin = 2 - (1 << (e-1));
        float magic = as_float((uint)(127+emin+23-m) << 23);
        float sub = (magic + fabs(x)) - magic;
        if (bits < ((uint)(127+emin) << 23)) a = sub;
        if (a >= as_float((uint)(127+(1<<(e-1))) << 23)) a = INFINITY;
    }
    return copysign(a,x);
}

inline float operand(float x) {
#if F == 0
    return x;
#elif F == 4
    // E4M3FN includes the last exponent except its NaN code.
    float z = grid(x,4,3);
    if (fabs(x) >= 248.0f) {
        z = copysign(rint(fabs(x)/32.0f)*32.0f,x);
        if (fabs(x) > 464.0f) z = INFINITY;
    }
    return z;
#else
    return grid(x,5,2);
#endif
}

// Layout C,N,H,W. Each row of the matrix corresponds to (channel,ky,kx).
kernel void patches(global const float *x, global float *p, int side, int sites, int stride) {
    int j=get_global_id(0), c=get_global_id(1);
    int dst=side/stride, plane=dst*dst;
    int n=j/plane, i=j%plane, y=i/dst*stride, col=i%dst*stride;
    int off = c*sites*stride*stride+n*side*side;
    for (int k=0;k<9;k++) {
        int r=y+k/3-1, s=col+k%3-1;
        p[(9*c+k)*sites+j]=((uint)r<(uint)side && (uint)s<(uint)side)
                            ? operand(x[off+r*side+s]) : 0.0f;
    }
}

// One work group computes 16 output channels by 128 sites.
// Each lane owns 4x4 independent reductions in the original term order.
kernel __attribute__((reqd_work_group_size(32,4,1)))
void reduce(global const float *p, global const float *wb, global float *y,
            int off,int channels,int terms,int sites,global int *bad) {
    local float X[8][128], W[8][16];
    int l=get_local_id(0), r=get_local_id(1), id=32*r+l;
    int c=16*get_group_id(1), j=128*get_group_id(0);
    float4 a[4];
    for (int i=0;i<4;i++) a[i]=(float4)(wb[off+channels*terms+c+4*r+i]);
    for (int t=0;t<terms;t+=8) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int h=0;h<8;h++)
            if (t+h<terms) X[h][id]=p[(t+h)*sites+j+id];
        if (t+id/16<terms) W[id/16][id%16]=wb[off+(c+id%16)*terms+t+id/16];
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll 4
        for (int h=0;h<8;h++) {
            if (t+h>=terms) break;
            float4 b=vload4(l,X[h]);
            #pragma unroll
            for (int i=0;i<4;i++) {
                float4 v=fma(b,(float4)(W[h][4*r+i]),a[i]);
                a[i]=(float4)(grid(v.x,E,M),grid(v.y,E,M),grid(v.z,E,M),grid(v.w,E,M));
            }
        }
    }
    for (int i=0;i<4;i++) {
        if (!all(isfinite(a[i]))) atomic_or(bad,1);
        vstore4(a[i],l,y+(c+4*r+i)*sites+j);
    }
}

kernel void activate(global float *y,global const float *skip,int mode,int side,int n,int cout) {
    int i=get_global_id(0);
    float a=y[i];
    if (mode==1) a+=skip[i];
    if (mode==2) {
        int ch=i/(n*side*side)-cout/4;
        if ((uint)ch<(uint)(cout/2)) {
            int p=i%(n*side*side);
            a+=skip[ch*n*side*side*4+(p/side)*4*side+(p%side)*2];
        }
    }
    y[i]=fmax(a,0.0f);
}

kernel void head(global const float *x,global const float *wb,global float *y,int off,int n) {
    int b=get_global_id(0),k=get_global_id(1);
    float a=wb[off+640+k];
    for (int c=0;c<64;c++) {
        float s=0;
        for (int j=0;j<64;j++) s+=x[(c*n+b)*64+j];
        a=grid(fma(operand(s/64.0f),wb[off+k*64+c],a),E,M);
    }
    y[b*10+k]=a;
}

kernel void test_grid(global const float *x,global float *y) {
    int i=get_global_id(0);
    y[i]=grid(x[i],E,M);
}
