// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <metal_stdlib>
using namespace metal;

struct HardwareVertexIn {
    float4 position [[attribute(0)]];
    float4 color [[attribute(1)]];
    float2 tex_coord0 [[attribute(2)]];
    float2 tex_coord1 [[attribute(3)]];
    float2 tex_coord2 [[attribute(4)]];
    float tex_coord0_w [[attribute(5)]];
    float4 normquat [[attribute(6)]];
    float3 view [[attribute(7)]];
};

struct HardwareVertexOut {
    float4 position [[position]];
    float4 primary_color;
    float2 texcoord0;
    float2 texcoord1;
    float2 texcoord2;
    float texcoord0_w;
    float4 normquat;
    float3 view;
};

vertex HardwareVertexOut sw_raster_vs(HardwareVertexIn in [[stage_in]]) {
    HardwareVertexOut out;
    out.position = float4(in.position.x, -in.position.y, -in.position.z, in.position.w);
    out.primary_color = in.color;
    out.texcoord0 = in.tex_coord0;
    out.texcoord1 = in.tex_coord1;
    out.texcoord2 = in.tex_coord2;
    out.texcoord0_w = in.tex_coord0_w;
    out.normquat = in.normquat;
    out.view = in.view;
    return out;
}

fragment float4 sw_raster_fs(HardwareVertexOut in [[stage_in]]) {
    return in.primary_color;
}
