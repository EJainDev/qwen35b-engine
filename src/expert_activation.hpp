#pragma once
#include <cmath>

namespace qwen35b {

// A shared FP32 range reduction and degree-eight exponential keep SiLU identical
// on either side of a cache hit. |r| <= log(2)/2, so the Taylor remainder is
// below 3e-10 before FP32 rounding. Use an exact power of two for rescaling.
#ifdef __CUDACC__
__device__ __forceinline__
#else
inline
#endif
float expert_activation(float gate, float up) {
    const float x = -gate;
    if (x < -18.f) return gate*up;
    if (x > 88.f) return 0;
    const float n = nearbyintf(x * 1.4426950408889634f);
    const float r = fmaf(n, -1.42860677e-6f, fmaf(n, -0.693145751953125f, x));
    float p = fmaf(r, 1.f/40320, 1.f/5040);
    p = fmaf(r, p, 1.f/720);
    p = fmaf(r, p, 1.f/120);
    p = fmaf(r, p, 1.f/24);
    p = fmaf(r, p, 1.f/6);
    p = fmaf(r, p, .5f);
    p = fmaf(r, p, 1.f);
    p = fmaf(r, p, 1.f);
    return gate*up / (1.f + ldexpf(p,int(n)));
}

} // namespace qwen35b
