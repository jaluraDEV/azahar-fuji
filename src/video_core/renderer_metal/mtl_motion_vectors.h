// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include "common/common_types.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/shader/generator/shader_uniforms.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

class Device;
class Scheduler;

struct ShadowMapParams {
    float light_right[4]{}; // .w = texel-snapped light-space center offset X
    float light_up[4]{};    // .w = texel-snapped light-space center offset Y
    float light_fwd[4]{};   // .w = light-space center offset Z
    float tan_half_fov[2]{};
    float far_near_ratio = 100.0f;
    float center_z = 11.0f;
    float inv_half_extent = 1.0f / 18.0f;
    float depth_half = 32.0f;
    float inv_depth_span = 1.0f / 64.0f;
    float sky_threshold = 0.9990f;
    u32 is_landscape = 1u;
    float inv_near = 1.0f;
    u32 has_proj = 0u;
    u32 pad2 = 0u;

    [[nodiscard]] static ShadowMapParams Build(u32 width, u32 height, bool landscape,
                                                 float fov_deg, float far_near_ratio,
                                                 float azimuth_deg, float elevation_deg,
                                                 float center_z, float half_extent,
                                                 float sky_threshold = 0.9990f,
                                                 float near_plane = 0.0f) noexcept;
};

/// Records opaque / alpha-tested 3D PICA draws during a frame and replays them with a lightweight
/// bytecode-interpreter motion-vector pass (and optional 3D directional shadow-map pass).
class MotionVectorPass {
public:
    struct RecordedDraw {
        u64 prog_hash{};
        u64 geom_hash{};
        u64 vs_uniform_offset{};
        u64 vs_pica_uniform_offset{};
        u64 index_offset{};
        u32 index_count{};
        u32 binding_count{};
        std::array<u64, 13> binding_offsets{};
        Pica::Shader::Generator::MSL::MeshDrawUniforms mesh_uniforms{};
        Pica::Shader::Generator::MSL::UberVSUniforms uber_vs_uni{};
        double vp_x{};
        double vp_y{};
        double vp_w{};
        double vp_h{};
        double vp_znear{};
        double vp_zfar{};
        u32 sc_x{};
        u32 sc_y{};
        u32 sc_w{};
        u32 sc_h{};
        u32 rt_width{};
        u32 rt_height{};
        u32 cull_mode{}; // MTLCullMode
        u32 winding{};   // MTLWinding
        u32 index_type{};
        u32 primitive_type{};
        bool is_indexed{};
        bool use_clip_planes{};
        bool uses_alpha_test{};
        bool use_frag_depth{};
        bool use_hw_depth{};
        bool writes_depth = true;
        bool depth_w_buffering{};
        bool shadow_alpha_ready{};
        u32 alpha_test_func = 1u; // CompareFunc::Always
        s32 alpha_test_ref = 0;
        u32 tex0_flags = 0u; // bit 0 = projection2d, bit 1 = unflipped_etc2
        u32 alpha_scale = 1u;
        float depth_scale{};
        float depth_offset{};
        u64 stream_cursor{};
        u64 uni_cursor{};
        u64 stream_buf_size{};
        u64 uni_buf_size{};
#ifdef __OBJC__
        id<MTLTexture> depth_tex = nil;
        id<MTLBuffer> bytecode_buf = nil;
        id<MTLBuffer> stream_buf = nil;
        id<MTLBuffer> uni_buf = nil;
        id<MTLTexture> tex0_tex = nil;
        id<MTLSamplerState> tex0_samp = nil;
#else
        void* depth_tex = nullptr;
        void* bytecode_buf = nullptr;
        void* stream_buf = nullptr;
        void* uni_buf = nullptr;
        void* tex0_tex = nullptr;
        void* tex0_samp = nullptr;
#endif
    };

    explicit MotionVectorPass(const Device& device);
    ~MotionVectorPass();

    MotionVectorPass(const MotionVectorPass&) = delete;
    MotionVectorPass& operator=(const MotionVectorPass&) = delete;

    [[nodiscard]] bool IsEnabled() const noexcept;

    /// Drops the current frame's recorded draws (e.g., if a ring buffer wrapped mid-frame).
    void InvalidateCurrentFrame() noexcept;

    /// Clears both recorded draws and previous-frame uniform history (e.g., on ClearAll/reset).
    void Reset() noexcept;

    /// Releases all GPU resources cleanly before `Device` destruction.
    void ReleaseResources(u64 retire_tick = 0);

    /// Records a draw for end-of-frame geometry motion-vector replay.
    void RecordDraw(const RecordedDraw& draw,
                    const Pica::Shader::Generator::VSPicaUniformData& curr_vs_pica);

#ifdef __OBJC__
    /// Replays all recorded draws matching `depth_src` into a private `RGBA16Float` texture from
    /// an internal ring buffer and swaps the uniform-snapshot history maps. Returns `nil` when
    /// disabled or when no matching draws were recorded. When `out_frame_id` is non-null it receives
    /// the ring slot's unique frame ID (or `0` when no texture was produced). Set `clear_pending`
    /// to `false` if a shadow-map replay will immediately consume the same pending draws.
    [[nodiscard]] id<MTLTexture> Replay(Scheduler& scheduler, id<MTLTexture> depth_src,
                                        bool& out_scene_cut, u64* out_frame_id = nullptr,
                                        bool clear_pending = true);

    /// Replays recorded depth-writing 3D draws matching `depth_src` into a private `Depth32Float`
    /// directional shadow map using `params`. Works with off-screen submitted triangles and clears
    /// pending draws when `clear_pending` is true.
    [[nodiscard]] id<MTLTexture> ReplayShadowMap(Scheduler& scheduler, id<MTLTexture> depth_src,
                                                 const ShadowMapParams& params,
                                                 u64* out_frame_id = nullptr,
                                                 bool clear_pending = true);

    /// Looks up a previously replayed shadow-map texture and its exact light-space parameters.
    [[nodiscard]] id<MTLTexture> GetShadowMapTexture(u64 frame_id,
                                                     ShadowMapParams& out_params) const noexcept;

    /// Returns auto-detected camera projection parameters from recorded 3D draws (zero-stall).
    [[nodiscard]] bool GetDetectedProjection(float& out_fov_deg, float& out_far_near_ratio,
                                             float& out_near_plane) const noexcept;

    /// Clears currently recorded pending draws without touching uniform history.
    void ClearPendingDraws() noexcept;

    /// Returns whether any recorded draws target `depth_src`.
    [[nodiscard]] bool HasPendingDrawsForDepth(id<MTLTexture> depth_src) const noexcept;

    /// Looks up a previously replayed motion-vector texture by its unique frame ID (`0` or evicted
    /// returns `nil`).
    [[nodiscard]] id<MTLTexture> GetMotionVectorTexture(u64 frame_id) const noexcept;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    const Device& device;
};

} // namespace Metal
