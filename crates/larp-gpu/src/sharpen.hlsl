cbuffer Params : register(b0) {
    uint g_width;
    uint g_height;
    float g_strength;
    uint g_split;
};

Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

float3 sanitize(float3 c) {
    return float3(
        (c.r > 0.0) ? min(c.r, 65000.0) : 0.0,
        (c.g > 0.0) ? min(c.g, 65000.0) : 0.0,
        (c.b > 0.0) ? min(c.b, 65000.0) : 0.0
    );
}

float4 load_clamped(int2 p) {
    int2 q = clamp(p, int2(0, 0), int2((int)g_width - 1, (int)g_height - 1));
    return g_src.Load(int3(q, 0));
}

float3 to_work(float3 c) {
    c = sanitize(c);
#if SHARPEN_HDR
    // Hue-preserving perceptual Reinhard: maps linear [0, +inf) -> [0, 1)
    // with ~gamma-2 perceptual spacing in shadows/midtones and smooth roll-off
    // on bright specular highlights.
    float m = max(c.r, max(c.g, c.b));
    float tm = sqrt(m / (1.0 + m));
    return (m > 1e-6) ? c * (tm / m) : float3(0.0, 0.0, 0.0);
#else
    return saturate(c);
#endif
}

float3 from_work(float3 t, float max_linear) {
#if SHARPEN_HDR
    t = max(t, 0.0);
    float tm = max(t.r, max(t.g, t.b));
    if (tm <= 1e-6) {
        return float3(0.0, 0.0, 0.0);
    }
    float u = min(tm, 0.9999);
    float u2 = u * u;
    float m = u2 / max(1.0 - u2, 1e-4);
    // Bound linear peak relative to local neighborhood so highlights never
    // spike near the Reinhard asymptote into bloom blowups or fireflies.
#if SHARPEN_CAS
    m = min(m, max_linear);
#else
    m = min(m, max_linear * 1.25 + 0.25);
#endif
    return t * (m / tm);
#else
    return saturate(t);
#endif
}

float fast_luma(float3 c) {
    return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
}

float max3(float3 v) {
    return max(v.r, max(v.g, v.b));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= g_width || tid.y >= g_height) {
        return;
    }
    int2 pos = int2(tid.xy);
    float4 center = load_clamped(pos);
#if SHARPEN_CAS
    // The same reconstruction feeds both halves. Keep the filter footprint
    // intact across the seam, with no divider drawn into the scene.
    if (g_split != 0 && tid.x < g_width / 2) {
        g_dst[pos] = center;
        return;
    }
#endif
    float3 b_lin = sanitize(load_clamped(pos + int2( 0, -1)).rgb);
    float3 d_lin = sanitize(load_clamped(pos + int2(-1,  0)).rgb);
    float3 e_lin = sanitize(center.rgb);
    float3 f_lin = sanitize(load_clamped(pos + int2( 1,  0)).rgb);
    float3 h_lin = sanitize(load_clamped(pos + int2( 0,  1)).rgb);

    float3 b = to_work(b_lin);
    float3 d = to_work(d_lin);
    float3 e = to_work(e_lin);
    float3 f = to_work(f_lin);
    float3 h = to_work(h_lin);

    float max_lin = max(max(max(max3(b_lin), max3(d_lin)), max(max3(f_lin), max3(h_lin))), max3(e_lin));
    float s = saturate(g_strength);

#if SHARPEN_CAS
    // AMD FidelityFX CAS (Contrast Adaptive Sharpening) with 3x3 soft min/max.
    float3 a_lin = sanitize(load_clamped(pos + int2(-1, -1)).rgb);
    float3 c_lin = sanitize(load_clamped(pos + int2( 1, -1)).rgb);
    float3 g_lin = sanitize(load_clamped(pos + int2(-1,  1)).rgb);
    float3 i_lin = sanitize(load_clamped(pos + int2( 1,  1)).rgb);
    float3 a = to_work(a_lin);
    float3 c = to_work(c_lin);
    float3 g = to_work(g_lin);
    float3 i = to_work(i_lin);
    max_lin = max(max_lin, max(max(max3(a_lin), max3(c_lin)), max(max3(g_lin), max3(i_lin))));

    // Estimate contrast from the cross and the full footprint. Use a
    // single luma gain so sharpening cannot tint a neutral edge or pull
    // a neighbouring material's hue into this pixel.
    float4 crossL = float4(fast_luma(b), fast_luma(d), fast_luma(f), fast_luma(h));
    float4 diagL = float4(fast_luma(a), fast_luma(c), fast_luma(g), fast_luma(i));
    float mid = fast_luma(e);
    float lo = min(mid, min(min(crossL.x, crossL.y), min(crossL.z, crossL.w)));
    float hi = max(mid, max(max(crossL.x, crossL.y), max(crossL.z, crossL.w)));
    float low = min(lo, min(min(diagL.x, diagL.y), min(diagL.z, diagL.w)));
    float high = max(hi, max(max(diagL.x, diagL.y), max(diagL.z, diagL.w)));
    float peak = hi + high;
    float amp = sqrt(saturate(min(lo + low, 2.0 - peak) / max(peak, 1e-5)));
    // A near-Nyquist texture can reverse contrast on every subpixel pan.
    // Estimate edge direction with the 3x3 Sobel gradient. A clean step
    // spans four times the local range, while alternating texels cancel.
    // Fade the sharpening lobe itself so high strengths stay well behaved.
    float2 slope = float2(
        (diagL.y - diagL.x) + 2.0 * (crossL.z - crossL.y) + (diagL.w - diagL.z),
        (diagL.z - diagL.x) + 2.0 * (crossL.w - crossL.x) + (diagL.w - diagL.y)
    );
    float span = max(high - low, 1.0 / 255.0);
    float coherence = dot(slope, slope) / (16.0 * span * span);
    float edgeWeight = smoothstep(0.04, 0.64, coherence);
    float w = -0.2 * s * amp * edgeWeight;
    float detail = mid - dot(crossL, float4(0.25, 0.25, 0.25, 0.25));
    float delta = detail * (-4.0 * w / (1.0 + 4.0 * w));
    // Stay inside the local range. A hard step or an isolated glint is
    // already at an extremum, so it cannot grow a halo. Limit gain near
    // black and keep saturated colours inside the working gamut.
    delta = clamp(delta, low - mid, high - mid);
    float gain = clamp(1.0 + delta / max(mid, 1e-4), 0.75, 1.25);
    float3 outRGB = e * min(gain, rcp(max(max3(e), 1e-5)));
#else
    // AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening) with single-
    // pixel denoise damping and analytical anti-ringing lobe bounds.
    float bL = fast_luma(b);
    float dL = fast_luma(d);
    float eL = fast_luma(e);
    float fL = fast_luma(f);
    float hL = fast_luma(h);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float maxL = max(max(max(bL, dL), max(fL, hL)), eL);
    float minL = min(min(min(bL, dL), min(fL, hL)), eL);
    nz = saturate(abs(nz) * rcp(max(maxL - minL, 1e-5)));
    nz = -0.5 * nz + 1.0;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));

    float3 hitMin = min(mn4, e) * rcp(max(4.0 * mx4, 1e-5));
    float3 hitMax = (1.0 - max(mx4, e)) * rcp(min(4.0 * mn4 - 4.0, -1e-5));
    float3 lobeRGB = max(-hitMin, hitMax);

    // RCAS limit: 0.25 - 1/16 = 0.1875.
    float lobe = max(-0.1875, min(max3(lobeRGB), 0.0)) * s * nz;
    float3 outRGB = (lobe * (b + d + f + h) + e) * rcp(4.0 * lobe + 1.0);
#endif

    float3 result = from_work(outRGB, max_lin);
#if SHARPEN_CAS
    // An extremum or flat field needs no adjustment. Bypass the inverse
    // transform here so even HDR peaks beyond its knee survive unchanged.
    if (gain == 1.0) result = e_lin;
#endif
    g_dst[pos] = float4(result, center.a);
}
