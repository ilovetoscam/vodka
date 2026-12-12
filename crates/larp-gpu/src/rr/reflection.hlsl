// Conservative firefly rejection before temporal resolve. Use four
// neighbours with similar hit distance. Do not mix across silhouettes.
Texture2D<float4> radiance : register(t0);
Texture2D<float> distanceMap : register(t1);
RWTexture2D<float4> result : register(u0);

[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    radiance.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    int2 p = id.xy;
    float4 c = radiance[p];
    float d = distanceMap[p];
    if (id.x > 0 && id.y > 0 && id.x + 1 < w && id.y + 1 < h &&
        d > 0 && isfinite(d) && all(isfinite(c.rgb)) && all(c.rgb >= 0))
    {
        const int2 offsets[4] = { int2(-1,0), int2(1,0), int2(0,-1), int2(0,1) };
        float peak = 0;
        bool valid = true;
        [unroll] for (int i = 0; i < 4; ++i)
        {
            int2 q = p + offsets[i];
            float t = distanceMap[q];
            float3 a = radiance[q].rgb;
            valid = valid && t > 0 && abs(t - d) <= 0.05 * d && all(isfinite(a)) && all(a >= 0);
            peak = max(peak, max(a.r, max(a.g, a.b)));
        }
        float center = max(c.r, max(c.g, c.b));
        if (valid && peak > 0 && center > 4 * peak)
            c.rgb *= (2 * peak) / center;
    }
    result[p] = c;
}
