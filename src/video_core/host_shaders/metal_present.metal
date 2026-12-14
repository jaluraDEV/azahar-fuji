// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <metal_stdlib>
using namespace metal;

struct PresentVertexIn {
    float2 position [[attribute(0)]];
    float2 tex_coord [[attribute(1)]];
};

struct PresentVertexOut {
    float4 position [[position]];
    float2 tex_coord;
};

struct PresentUniforms {
    float4x4 modelview_matrix;
    float4 i_resolution;
    float4 o_resolution;
    int screen_id_l;
    int screen_id_r;
    int layer;
    int reverse_interlaced;
    int pre_oriented;
    int interlaced_horizontal;
    int pad0;
    int pad1;
};

vertex PresentVertexOut present_vs(PresentVertexIn in [[stage_in]],
                                   constant PresentUniforms& uniforms [[buffer(1)]]) {
    PresentVertexOut out;
    out.position = uniforms.modelview_matrix * float4(in.position, 0.0, 1.0);
    out.tex_coord = in.tex_coord;
    return out;
}

fragment float4 present_fs(PresentVertexOut in [[stage_in]],
                           texture2d<float> screen_tex_l [[texture(0)]],
                           sampler samp [[sampler(0)]]) {
    return screen_tex_l.sample(samp, in.tex_coord);
}

fragment float4 present_normalize_fs(PresentVertexOut in [[stage_in]],
                                     texture2d<float> screen_tex_l [[texture(0)]],
                                     sampler samp [[sampler(0)]]) {
    return float4(screen_tex_l.sample(samp, in.tex_coord).rgb, 1.0);
}

// Anaglyph Red-Cyan shader based on Dubois algorithm
// Constants taken from Eric Dubois, March 2009:
// 'Conversion of a Stereo Pair to Anaglyph with the Least-Squares Projection Method'
constant float3x3 dubois_l = float3x3(
    float3(0.437, 0.449, 0.164),
    float3(-0.062, -0.062, -0.024),
    float3(-0.048, -0.050, -0.017)
);

constant float3x3 dubois_r = float3x3(
    float3(-0.011, -0.032, -0.007),
    float3(0.377, 0.761, 0.009),
    float3(-0.026, -0.093, 1.234)
);

fragment float4 present_anaglyph_fs(PresentVertexOut in [[stage_in]],
                                    texture2d<float> screen_tex_l [[texture(0)]],
                                    texture2d<float> screen_tex_r [[texture(1)]],
                                    sampler samp [[sampler(0)]]) {
    const float4 color_tex_l = screen_tex_l.sample(samp, in.tex_coord);
    const float4 color_tex_r = screen_tex_r.sample(samp, in.tex_coord);
    return float4(color_tex_l.rgb * dubois_l + color_tex_r.rgb * dubois_r, color_tex_l.a);
}

fragment float4 present_interlaced_fs(PresentVertexOut in [[stage_in]],
                                      constant PresentUniforms& uniforms [[buffer(1)]],
                                      texture2d<float> screen_tex_l [[texture(0)]],
                                      texture2d<float> screen_tex_r [[texture(1)]],
                                      sampler samp [[sampler(0)]]) {
    const float coord =
        (uniforms.pre_oriented != 0 && uniforms.interlaced_horizontal == 0)
            ? in.tex_coord.y
            : in.tex_coord.x;
    const float screen_row = uniforms.o_resolution.x * coord;
    if (int(screen_row) % 2 == uniforms.reverse_interlaced) {
        return screen_tex_l.sample(samp, in.tex_coord);
    }
    return screen_tex_r.sample(samp, in.tex_coord);
}

struct CursorVertexIn {
    float2 position [[attribute(0)]];
};

struct CursorVertexOut {
    float4 position [[position]];
};

vertex CursorVertexOut cursor_vs(CursorVertexIn in [[stage_in]]) {
    CursorVertexOut out;
    out.position = float4(in.position, 0.0, 1.0);
    return out;
}

fragment float4 cursor_fs() {
    return float4(1.0, 1.0, 1.0, 1.0);
}
