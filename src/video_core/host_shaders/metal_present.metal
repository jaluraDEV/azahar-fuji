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
    float2 display_uv;
};

struct PresentUniforms {
    float4x4 modelview_matrix;
    float4 i_resolution;
    float4 o_resolution;
    float4 tex_res;
    float4 uv_bounds;
    int screen_id_l;
    int screen_id_r;
    int layer;
    int reverse_interlaced;
    int pre_oriented;
    int interlaced_horizontal;
    int is_portrait;
    int pad0;
};

vertex PresentVertexOut present_vs(PresentVertexIn in [[stage_in]],
                                   uint vid [[vertex_id]],
                                   constant PresentUniforms& uniforms [[buffer(1)]]) {
    PresentVertexOut out;
    out.position = uniforms.modelview_matrix * float4(in.position, 0.0, 1.0);
    out.tex_coord = in.tex_coord;
    out.display_uv = float2((vid & 1u) ? 1.0 : 0.0, (vid & 2u) ? 1.0 : 0.0);
    return out;
}

static float3 apply_3ds_lcd_color(float3 c) {
    c = saturate(c);
    const float3 contrasted = pow(c, float3(1.07));
    c = mix(c, contrasted, 0.75);
    const float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    const float max_c = max(c.r, max(c.g, c.b));
    const float min_c = min(c.r, min(c.g, c.b));
    const float sat = max_c - min_c;
    const float vibrance = 1.0 + 0.18 * (1.0 - sat);
    c = mix(float3(luma), c, vibrance);
    c *= float3(1.015, 1.005, 0.985);
    return saturate(c);
}

static float4 sample_cas(texture2d<float> tex, sampler samp, float2 uv,
                         constant PresentUniforms& u) {
    const float2 step = u.tex_res.zw;
    const float2 uv_min = u.uv_bounds.xy + 0.5 * step;
    const float2 uv_max = max(uv_min, u.uv_bounds.zw - 0.5 * step);

    const float4 center = tex.sample(samp, clamp(uv, uv_min, uv_max));
    const float3 n = tex.sample(samp, clamp(uv + float2(0.0, -step.y), uv_min, uv_max)).rgb;
    const float3 s = tex.sample(samp, clamp(uv + float2(0.0, step.y), uv_min, uv_max)).rgb;
    const float3 w = tex.sample(samp, clamp(uv + float2(-step.x, 0.0), uv_min, uv_max)).rgb;
    const float3 e = tex.sample(samp, clamp(uv + float2(step.x, 0.0), uv_min, uv_max)).rgb;

    const float3 c = center.rgb;
    const float3 min_rgb = min(c, min(min(n, s), min(w, e)));
    const float3 max_rgb = max(c, max(max(n, s), max(w, e)));

    const float3 rcp_max = 1.0 / max(max_rgb, float3(1e-4));
    float3 amp = saturate(min(min_rgb, 1.0 - max_rgb) * rcp_max);
    amp = sqrt(amp);

    constexpr float sharpness = 0.65;
    const float3 w_peak = -1.0 / mix(8.0, 5.0, sharpness);
    const float3 weight = amp * w_peak;
    const float3 rcp_weight = 1.0 / (1.0 + 4.0 * weight);
    const float3 sharpened = saturate((c + (n + s + w + e) * weight) * rcp_weight);
    return float4(sharpened, center.a);
}

static float4 bicubic_weights(float v) {
    const float4 n = float4(1.0, 2.0, 3.0, 4.0) - v;
    const float4 s = n * n * n;
    const float x = s.x;
    const float y = s.y - 4.0 * s.x;
    const float z = s.z - 4.0 * s.y + 6.0 * s.x;
    const float w = 6.0 - x - y - z;
    return float4(x, y, z, w) * (1.0 / 6.0);
}

static float4 sample_bicubic_clamped(texture2d<float> tex, float2 uv, constant PresentUniforms& u) {
    constexpr sampler s_linear(mag_filter::linear, min_filter::linear,
                               s_address::clamp_to_edge, t_address::clamp_to_edge);
    const float2 tex_size = max(u.tex_res.xy, float2(1.0));
    const float2 inv_size = u.tex_res.zw;
    const float2 uv_min = u.uv_bounds.xy + 0.5 * inv_size;
    const float2 uv_max = max(uv_min, u.uv_bounds.zw - 0.5 * inv_size);

    float2 coords = uv * tex_size - 0.5;
    const float2 fxy = fract(coords);
    coords -= fxy;

    const float4 xcubic = bicubic_weights(fxy.x);
    const float4 ycubic = bicubic_weights(fxy.y);

    const float4 c = coords.xxyy + float2(-0.5, 1.5).xyxy;
    const float4 s = float4(xcubic.xz + xcubic.yw, ycubic.xz + ycubic.yw);
    float4 offset = c + float4(xcubic.yw, ycubic.yw) / s;
    offset *= inv_size.xxyy;

    const float4 sample0 = tex.sample(s_linear, clamp(offset.xz, uv_min, uv_max));
    const float4 sample1 = tex.sample(s_linear, clamp(offset.yz, uv_min, uv_max));
    const float4 sample2 = tex.sample(s_linear, clamp(offset.xw, uv_min, uv_max));
    const float4 sample3 = tex.sample(s_linear, clamp(offset.yw, uv_min, uv_max));

    const float sx = s.x / (s.x + s.y);
    const float sy = s.z / (s.z + s.w);
    return mix(mix(sample3, sample2, sx), mix(sample1, sample0, sx), sy);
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

fragment float4 present_lcd_color_fs(PresentVertexOut in [[stage_in]],
                                     texture2d<float> screen_tex_l [[texture(0)]],
                                     sampler samp [[sampler(0)]]) {
    const float4 color = screen_tex_l.sample(samp, in.tex_coord);
    return float4(apply_3ds_lcd_color(color.rgb), color.a);
}

fragment float4 present_cas_fs(PresentVertexOut in [[stage_in]],
                               constant PresentUniforms& uniforms [[buffer(1)]],
                               texture2d<float> screen_tex_l [[texture(0)]],
                               sampler samp [[sampler(0)]]) {
    return sample_cas(screen_tex_l, samp, in.tex_coord, uniforms);
}

fragment float4 present_lcd_color_cas_fs(PresentVertexOut in [[stage_in]],
                                         constant PresentUniforms& uniforms [[buffer(1)]],
                                         texture2d<float> screen_tex_l [[texture(0)]],
                                         sampler samp [[sampler(0)]]) {
    const float4 color = sample_cas(screen_tex_l, samp, in.tex_coord, uniforms);
    return float4(apply_3ds_lcd_color(color.rgb), color.a);
}

fragment float4 present_lcd_grid_fs(PresentVertexOut in [[stage_in]],
                                    constant PresentUniforms& uniforms [[buffer(1)]],
                                    texture2d<float> screen_tex_l [[texture(0)]],
                                    sampler samp [[sampler(0)]]) {
    const float4 sample_col = screen_tex_l.sample(samp, in.tex_coord);
    const float2 grid_res = max(uniforms.i_resolution.xy, float2(1.0));
    const float2 out_res = max(uniforms.o_resolution.xy, float2(1.0));
    const float2 ppc = out_res / grid_res;
    const float fade = smoothstep(1.35, 2.5, min(ppc.x, ppc.y));
    if (fade <= 0.001) {
        return sample_col;
    }

    const float2 cell = fract(in.display_uv * grid_res);
    const float2 edge = smoothstep(0.0, 0.14, cell) * smoothstep(1.0, 0.86, cell);
    const float grid_mask = mix(1.0, 0.78 + 0.22 * edge.x * edge.y, fade);
    const float subpixel_x = cell.x;
    const float3 subpixel_tint = mix(
        float3(1.0),
        float3(
            0.94 + 0.12 * smoothstep(0.0, 0.33, subpixel_x) * smoothstep(0.66, 0.33, subpixel_x),
            0.94 + 0.12 * smoothstep(0.25, 0.55, subpixel_x) * smoothstep(0.85, 0.55, subpixel_x),
            0.94 + 0.12 * smoothstep(0.55, 0.85, subpixel_x)),
        fade * 0.45);
    const float3 out_rgb = saturate(sample_col.rgb * grid_mask * subpixel_tint * mix(1.0, 1.07, fade));
    return float4(out_rgb, sample_col.a);
}

fragment float4 present_crt_fs(PresentVertexOut in [[stage_in]],
                               constant PresentUniforms& uniforms [[buffer(1)]],
                               texture2d<float> screen_tex_l [[texture(0)]],
                               sampler samp [[sampler(0)]]) {
    const float4 sample_col = screen_tex_l.sample(samp, in.tex_coord);
    const float logical_lines =
        clamp(uniforms.is_portrait != 0 ? uniforms.i_resolution.x : uniforms.i_resolution.y,
              240.0, 480.0);
    const float out_axis =
        max(uniforms.is_portrait != 0 ? uniforms.o_resolution.x : uniforms.o_resolution.y, 1.0);
    const float coord_axis = uniforms.is_portrait != 0 ? in.display_uv.x : in.display_uv.y;
    const float fade = smoothstep(1.4, 2.5, out_axis / logical_lines);
    const float wave = 0.5 - 0.5 * cos(coord_axis * logical_lines * 6.2831853);
    const float scanline = mix(1.0, 0.72 + 0.36 * wave, fade);
    const float3 out_rgb = saturate(apply_3ds_lcd_color(sample_col.rgb) * scanline * mix(1.0, 1.08, fade));
    return float4(out_rgb, sample_col.a);
}

fragment float4 present_bicubic_fs(PresentVertexOut in [[stage_in]],
                                   constant PresentUniforms& uniforms [[buffer(1)]],
                                   texture2d<float> screen_tex_l [[texture(0)]]) {
    return sample_bicubic_clamped(screen_tex_l, in.tex_coord, uniforms);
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
