// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "common/common_types.h"
#include "common/vector_math.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_pipeline.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Metal::PicaToMTL {

inline Common::Vec4f ColorRGBA8(u32 color) {
    return Common::Vec4f{
        static_cast<float>((color >> 0) & 0xFFu) / 255.0f,
        static_cast<float>((color >> 8) & 0xFFu) / 255.0f,
        static_cast<float>((color >> 16) & 0xFFu) / 255.0f,
        static_cast<float>((color >> 24) & 0xFFu) / 255.0f,
    };
}

inline Pica::Shader::Generator::AttribLoadFlags GetAttribLoadFlags(
    Pica::PipelineRegs::VertexAttributeFormat fmt) {
    using Fmt = Pica::PipelineRegs::VertexAttributeFormat;
    using Flags = Pica::Shader::Generator::AttribLoadFlags;
    switch (fmt) {
    case Fmt::BYTE:
    case Fmt::SHORT:
        return Flags::Sint;
    case Fmt::UBYTE:
        return Flags::Uint;
    case Fmt::FLOAT:
    default:
        return Flags::Float;
    }
}

#ifdef __OBJC__

inline MTLCompareFunction CompareFunc(Pica::FramebufferRegs::CompareFunc func) {
    using Func = Pica::FramebufferRegs::CompareFunc;
    switch (func) {
    case Func::Never:
        return MTLCompareFunctionNever;
    case Func::Always:
        return MTLCompareFunctionAlways;
    case Func::Equal:
        return MTLCompareFunctionEqual;
    case Func::NotEqual:
        return MTLCompareFunctionNotEqual;
    case Func::LessThan:
        return MTLCompareFunctionLess;
    case Func::LessThanOrEqual:
        return MTLCompareFunctionLessEqual;
    case Func::GreaterThan:
        return MTLCompareFunctionGreater;
    case Func::GreaterThanOrEqual:
        return MTLCompareFunctionGreaterEqual;
    default:
        return MTLCompareFunctionAlways;
    }
}

inline MTLStencilOperation StencilOp(Pica::FramebufferRegs::StencilAction action) {
    using Action = Pica::FramebufferRegs::StencilAction;
    switch (action) {
    case Action::Keep:
        return MTLStencilOperationKeep;
    case Action::Zero:
        return MTLStencilOperationZero;
    case Action::Replace:
        return MTLStencilOperationReplace;
    case Action::Increment:
        return MTLStencilOperationIncrementClamp;
    case Action::Decrement:
        return MTLStencilOperationDecrementClamp;
    case Action::Invert:
        return MTLStencilOperationInvert;
    case Action::IncrementWrap:
        return MTLStencilOperationIncrementWrap;
    case Action::DecrementWrap:
        return MTLStencilOperationDecrementWrap;
    default:
        return MTLStencilOperationKeep;
    }
}

inline MTLBlendOperation BlendEquation(Pica::FramebufferRegs::BlendEquation eq) {
    using Eq = Pica::FramebufferRegs::BlendEquation;
    switch (eq) {
    case Eq::Add:
        return MTLBlendOperationAdd;
    case Eq::Subtract:
        return MTLBlendOperationSubtract;
    case Eq::ReverseSubtract:
        return MTLBlendOperationReverseSubtract;
    case Eq::Min:
        return MTLBlendOperationMin;
    case Eq::Max:
        return MTLBlendOperationMax;
    default:
        return MTLBlendOperationAdd;
    }
}

inline MTLBlendFactor BlendFactor(Pica::FramebufferRegs::BlendFactor factor) {
    using Factor = Pica::FramebufferRegs::BlendFactor;
    switch (factor) {
    case Factor::Zero:
        return MTLBlendFactorZero;
    case Factor::One:
        return MTLBlendFactorOne;
    case Factor::SourceColor:
        return MTLBlendFactorSourceColor;
    case Factor::OneMinusSourceColor:
        return MTLBlendFactorOneMinusSourceColor;
    case Factor::DestColor:
        return MTLBlendFactorDestinationColor;
    case Factor::OneMinusDestColor:
        return MTLBlendFactorOneMinusDestinationColor;
    case Factor::SourceAlpha:
        return MTLBlendFactorSourceAlpha;
    case Factor::OneMinusSourceAlpha:
        return MTLBlendFactorOneMinusSourceAlpha;
    case Factor::DestAlpha:
        return MTLBlendFactorDestinationAlpha;
    case Factor::OneMinusDestAlpha:
        return MTLBlendFactorOneMinusDestinationAlpha;
    case Factor::ConstantColor:
        return MTLBlendFactorBlendColor;
    case Factor::OneMinusConstantColor:
        return MTLBlendFactorOneMinusBlendColor;
    case Factor::ConstantAlpha:
        return MTLBlendFactorBlendAlpha;
    case Factor::OneMinusConstantAlpha:
        return MTLBlendFactorOneMinusBlendAlpha;
    case Factor::SourceAlphaSaturate:
        return MTLBlendFactorSourceAlphaSaturated;
    default:
        return MTLBlendFactorOne;
    }
}

inline MTLCullMode CullMode(Pica::RasterizerRegs::CullMode mode, bool is_flipped) {
    using Cull = Pica::RasterizerRegs::CullMode;
    switch (mode) {
    case Cull::KeepAll:
    case Cull::KeepAll2:
        return MTLCullModeNone;
    case Cull::KeepClockWise:
    case Cull::KeepCounterClockWise:
        return is_flipped ? MTLCullModeFront : MTLCullModeBack;
    default:
        return MTLCullModeNone;
    }
}

inline MTLWinding FrontFacingWinding(Pica::RasterizerRegs::CullMode mode) {
    using Cull = Pica::RasterizerRegs::CullMode;
    // Metal evaluates winding in top-left screen coordinates while PICA Y is inverted in VS.
    switch (mode) {
    case Cull::KeepClockWise:
        return MTLWindingCounterClockwise;
    case Cull::KeepCounterClockWise:
    default:
        return MTLWindingClockwise;
    }
}

inline MTLPrimitiveType PrimitiveTopology(Pica::PipelineRegs::TriangleTopology topology) {
    using Topology = Pica::PipelineRegs::TriangleTopology;
    switch (topology) {
    case Topology::Strip:
        return MTLPrimitiveTypeTriangleStrip;
    case Topology::List:
    case Topology::Shader:
    case Topology::Fan: // Expanded to triangle list indices cleanly in SetupIndexArray
    default:
        return MTLPrimitiveTypeTriangle;
    }
}

#endif // __OBJC__

} // namespace Metal::PicaToMTL
