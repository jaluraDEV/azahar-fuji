// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <nihstro/shader_bytecode.h>
#include "common/assert.h"
#include "common/bit_set.h"
#include "common/logging/log.h"
#include "video_core/shader/generator/msl_shader_decompiler.h"

using nihstro::DestRegister;
using nihstro::Instruction;
using nihstro::OpCode;
using nihstro::RegisterType;
using nihstro::SourceRegister;
using nihstro::SwizzlePattern;

namespace Pica::Shader::Generator::MSL {

namespace {

struct Subroutine {
    u32 begin;
    u32 end;

    bool operator<(const Subroutine& other) const {
        return std::tie(begin, end) < std::tie(other.begin, other.end);
    }

    std::string GetName(const std::string& prefix = {}) const {
        return fmt::format("{}sub_{:04x}_{:04x}", prefix, begin, end);
    }
};

std::string SelectorToString(SwizzlePattern swizzle, u32 src_index) {
    static constexpr std::array<char, 4> kComponents{'x', 'y', 'z', 'w'};
    std::string out;
    out.reserve(4);
    for (int i = 0; i < 4; ++i) {
        SwizzlePattern::Selector sel{};
        if (src_index == 1) {
            sel = swizzle.GetSelectorSrc1(i);
        } else if (src_index == 2) {
            sel = swizzle.GetSelectorSrc2(i);
        } else {
            sel = swizzle.GetSelectorSrc3(i);
        }
        out.push_back(kComponents[static_cast<u32>(sel)]);
    }
    return out;
}

std::string DestMaskString(SwizzlePattern swizzle) {
    static constexpr std::array<char, 4> kComponents{'x', 'y', 'z', 'w'};
    std::string mask;
    for (int i = 0; i < 4; ++i) {
        if (swizzle.DestComponentEnabled(i)) {
            mask.push_back(kComponents[i]);
        }
    }
    return mask;
}

std::string FormatSource(SourceRegister src, const std::string& swizzle_str, bool negate,
                         u32 address_register_index, const DecompileOptions& options) {
    const int idx = src.GetIndex();
    std::string base;
    switch (src.GetRegisterType()) {
    case RegisterType::Input:
        base = fmt::format("state.reg_in[{}]", idx);
        break;
    case RegisterType::Temporary:
        base = fmt::format("state.reg_tmp[{}]", idx);
        break;
    case RegisterType::FloatUniform:
        if (address_register_index == 0) {
            if (options.use_gs_input_uniforms && options.gs_in_from_payload &&
                options.gs_input_count >= 96u) {
                base = fmt::format("read_gs_uniform(state, {}u)", static_cast<u32>(idx));
            } else if (options.use_gs_input_uniforms &&
                       idx >= static_cast<int>(options.gs_input_start) &&
                       idx < static_cast<int>(options.gs_input_start + options.gs_input_count)) {
                const char* container =
                    options.gs_in_from_payload ? "state.payload->gs_in" : "state.gs_in";
                base = fmt::format("{}[{}]", container,
                                   static_cast<u32>(idx) - options.gs_input_start);
            } else {
                base = idx < 96 ? fmt::format("state.uniforms->f[{}]", idx) : "float4(1.0f)";
            }
        } else {
            const char* helper = options.use_gs_input_uniforms ? "read_gs_uniform_indexed(state"
                                                               : "read_uniform_indexed(state.uniforms";
            base = fmt::format("{}, {}u, state.address_registers[{}])", helper,
                               static_cast<u32>(idx), address_register_index - 1);
        }
        break;
    default:
        base = "float4(0.0f)";
        break;
    }
    std::string swizzled = fmt::format("({}).{}", base, swizzle_str);
    return negate ? fmt::format("(-{})", swizzled) : swizzled;
}

std::string FormatDest(DestRegister dst, const std::array<u32, 16>& output_map,
                       const DecompileOptions& options) {
    const int idx = dst.GetIndex();
    switch (dst.GetRegisterType()) {
    case RegisterType::Output:
        if (idx >= 0 && idx < 16) {
            const u32 mapped = output_map[idx];
            if (mapped < options.max_outputs) {
                if (options.is_geometry_shader) {
                    return fmt::format("state.reg_out[state.output_bank][{}]", mapped);
                }
                return fmt::format("state.reg_out[{}]", mapped);
            }
        }
        return {};
    case RegisterType::Temporary:
        if (idx >= 0 && idx < 16) {
            return fmt::format("state.reg_tmp[{}]", idx);
        }
        return {};
    default:
        return {};
    }
}

std::string FormatCondition(Instruction::FlowControlType flow) {
    const std::string cond_x = flow.refx.Value() ? "state.conditional_code.x"
                                                 : "!state.conditional_code.x";
    const std::string cond_y = flow.refy.Value() ? "state.conditional_code.y"
                                                 : "!state.conditional_code.y";
    switch (flow.op.Value()) {
    case Instruction::FlowControlType::Op::Or:
        return fmt::format("({}) || ({})", cond_x, cond_y);
    case Instruction::FlowControlType::Op::And:
        return fmt::format("({}) && ({})", cond_x, cond_y);
    case Instruction::FlowControlType::Op::JustX:
        return cond_x;
    case Instruction::FlowControlType::Op::JustY:
        return cond_y;
    default:
        UNREACHABLE();
        return "false";
    }
}

void Indent(std::string& out, int level) {
    out.append(static_cast<std::size_t>(level) * 4, ' ');
}

void EmitMaskedWrite(std::string& out, int indent, DestRegister dst,
                     const std::array<u32, 16>& output_map, const DecompileOptions& options,
                     SwizzlePattern swizzle, const std::string& rhs,
                     bool is_scalar_replicate = false) {
    const std::string dest_name = FormatDest(dst, output_map, options);
    const std::string mask = DestMaskString(swizzle);
    if (dest_name.empty() || mask.empty()) {
        return;
    }

    Indent(out, indent);
    if (is_scalar_replicate) {
        if (mask.size() == 4) {
            out += fmt::format("{} = float4({});\n", dest_name, rhs);
        } else if (mask.size() == 1) {
            out += fmt::format("{}.{} = {};\n", dest_name, mask, rhs);
        } else {
            out += fmt::format("{}.{} = float{}({});\n", dest_name, mask, mask.size(), rhs);
        }
    } else {
        if (mask.size() == 4) {
            out += fmt::format("{} = {};\n", dest_name, rhs);
        } else {
            out += fmt::format("{}.{} = ({}).{};\n", dest_name, mask, rhs, mask);
        }
    }
}

class MSLShaderCompiler {
public:
    MSLShaderCompiler(const ProgramCode& program_code_, const SwizzleData& swizzle_data_,
                      u32 main_offset_, const std::array<u32, 16>& output_map_, bool sanitize_mul_,
                      DecompileOptions options_)
        : program_code(program_code_), swizzle_data(swizzle_data_), main_offset(main_offset_),
          output_map(output_map_), sanitize_mul(sanitize_mul_), options(std::move(options_)) {}

    std::string Compile() {
        const u32 main_end = FindEndOfMain(main_offset);
        main_sub = Subroutine{main_offset, main_end};
        DiscoverSubroutines(main_sub);

        std::string code;
        if (options.emit_helpers) {
            // Helper for dynamic uniform array indexing with PICA hardware wrapping/bounds behavior
            code += R"(
inline float4 read_uniform_indexed(constant VSPicaUniformData* uniforms, uint base_idx, int offset) {
    int clamped_offset = (offset < -128 || offset > 127) ? 0 : offset;
    uint idx = uint(int(base_idx) + clamped_offset) & 0x7Fu;
    return idx < 96u ? uniforms->f[idx] : float4(1.0f);
}

inline float4 sanitize_mul(float4 lhs, float4 rhs) {
    float4 product = lhs * rhs;
    return select(product, float4(0.0f), isnan(product));
}
)";
        }

        const std::string sig_params = SubroutineParamsDecl();
        for (const auto& sub : subroutines) {
            code += fmt::format("bool {}({});\n", sub.GetName(options.function_prefix), sig_params);
        }
        code += '\n';

        for (const auto& sub : subroutines) {
            code +=
                fmt::format("bool {}({}) {{\n", sub.GetName(options.function_prefix), sig_params);
            if (HasUnstructuredJump(sub)) {
                CompileStateMachine(sub, code, 1);
            } else {
                CompileStructuredRange(sub.begin, sub.end, 0, code, 1, sub.end);
                Indent(code, 1);
                code += "return false;\n";
            }
            code += "}\n\n";
        }

        code += fmt::format(
            "inline bool {}exec_shader({}) {{\n    return {}({});\n}}\n",
            options.function_prefix, sig_params, main_sub.GetName(options.function_prefix),
            SubroutineCallArgs());
        return code;
    }

private:
    std::string FormatBoolUniformCond(u32 bool_id, bool invert = false) const {
        if (options.gs_force_b15_false && bool_id == 15u) {
            return invert ? "true" : "false";
        }
        return fmt::format("(state.uniforms->b & (1u << {}u)) {} 0u", bool_id,
                           invert ? "==" : "!=");
    }

    std::string SubroutineParamsDecl() const {
        if (options.is_geometry_shader) {
            if (options.gs_count_only) {
                return fmt::format("thread {}& state", options.state_type);
            }
            if (options.gs_slice_mesh) {
                return fmt::format(
                    "thread {}& state, AzaharPicaMesh out_mesh, constant VSUniformData& vs_data, "
                    "uint slice_begin, uint max_prims",
                    options.state_type);
            }
            return fmt::format(
                "thread {}& state, AzaharPicaMesh out_mesh, constant VSUniformData& vs_data, "
                "uint base_out_vertex, uint max_prims",
                options.state_type);
        }
        return fmt::format("thread {}& state", options.state_type);
    }

    std::string SubroutineCallArgs() const {
        if (options.is_geometry_shader) {
            if (options.gs_count_only) {
                return "state";
            }
            if (options.gs_slice_mesh) {
                return "state, out_mesh, vs_data, slice_begin, max_prims";
            }
            return "state, out_mesh, vs_data, base_out_vertex, max_prims";
        }
        return "state";
    }
    Instruction FetchInstruction(u32 offset) const {
        Instruction instr{};
        if (offset < MAX_PROGRAM_CODE_LENGTH - 1) {
            instr.hex = program_code[offset];
        } else {
            instr.opcode.Assign(OpCode::Id::END);
        }
        return instr;
    }

    SwizzlePattern FetchSwizzle(u32 desc_id) const {
        SwizzlePattern swizzle{};
        swizzle.hex = swizzle_data[desc_id % MAX_SWIZZLE_DATA_LENGTH];
        return swizzle;
    }

    u32 FindEndOfMain(u32 start) const {
        // Track reachable bounds via simple DFS of basic control flow without crossing CALLs
        u32 max_end = start;
        std::set<u32> visited;
        std::vector<u32> worklist{start};

        while (!worklist.empty()) {
            u32 pc = worklist.back();
            worklist.pop_back();

            while (pc < MAX_PROGRAM_CODE_LENGTH) {
                if (!visited.insert(pc).second) {
                    break;
                }
                max_end = std::max(max_end, pc + 1);
                const Instruction instr = FetchInstruction(pc);
                const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();

                if (op == OpCode::Id::END) {
                    break;
                }
                if (op == OpCode::Id::IFU || op == OpCode::Id::IFC) {
                    const u32 else_addr = instr.flow_control.dest_offset;
                    const u32 end_addr = else_addr + instr.flow_control.num_instructions;
                    if (else_addr < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(else_addr);
                    }
                    if (end_addr < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(end_addr);
                    }
                    ++pc;
                    continue;
                }
                if (op == OpCode::Id::LOOP) {
                    const u32 after_loop = instr.flow_control.dest_offset + 1;
                    if (after_loop < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(after_loop);
                    }
                    ++pc;
                    continue;
                }
                if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                    const u32 dest = instr.flow_control.dest_offset;
                    if (dest < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(dest);
                    }
                    ++pc;
                    continue;
                }
                ++pc;
            }
        }
        return std::clamp<u32>(max_end, start + 1, MAX_PROGRAM_CODE_LENGTH);
    }

    bool IsEndTarget(u32 dest) const {
        return dest >= MAX_PROGRAM_CODE_LENGTH - 1u ||
               FetchInstruction(dest).opcode.Value().EffectiveOpCode() == OpCode::Id::END;
    }

    bool IsIgnoredB15Jump(OpCode::Id op, Instruction instr) const {
        return op == OpCode::Id::JMPU && options.gs_force_b15_false &&
               instr.flow_control.bool_uniform_id.Value() == 15u &&
               (instr.flow_control.num_instructions.Value() & 1u) == 0u;
    }

    std::set<u32> CollectReachablePCs(const Subroutine& sub) const {
        std::set<u32> reachable_pcs;
        std::vector<u32> ext_worklist;
        for (u32 pc = sub.begin; pc < sub.end && pc < MAX_PROGRAM_CODE_LENGTH; ++pc) {
            reachable_pcs.insert(pc);
            const Instruction instr = FetchInstruction(pc);
            const OpCode::Id eff_op = instr.opcode.Value().EffectiveOpCode();
            if (eff_op == OpCode::Id::JMPC || eff_op == OpCode::Id::JMPU) {
                if (IsIgnoredB15Jump(eff_op, instr)) {
                    continue;
                }
                const u32 dest = instr.flow_control.dest_offset.Value();
                if (!IsEndTarget(dest) && (dest < sub.begin || dest > sub.end)) {
                    ext_worklist.push_back(dest);
                }
            }
        }

        // Pull in any non-END external blocks reachable via cross-boundary JMPs so state dispatch
        // never hits default: return false before reaching END or returning to sub.end.
        while (!ext_worklist.empty()) {
            const u32 ext_pc = ext_worklist.back();
            ext_worklist.pop_back();
            if (ext_pc == sub.end || ext_pc >= MAX_PROGRAM_CODE_LENGTH) {
                continue;
            }
            if (!reachable_pcs.insert(ext_pc).second) {
                continue;
            }
            const Instruction instr = FetchInstruction(ext_pc);
            const OpCode::Id eff_op = instr.opcode.Value().EffectiveOpCode();
            if (eff_op == OpCode::Id::END) {
                continue;
            }
            if (eff_op == OpCode::Id::IFU || eff_op == OpCode::Id::IFC) {
                const u32 else_addr = instr.flow_control.dest_offset.Value();
                const u32 end_addr = else_addr + instr.flow_control.num_instructions.Value();
                ext_worklist.push_back(ext_pc + 1u);
                ext_worklist.push_back(else_addr);
                ext_worklist.push_back(end_addr);
            } else if (eff_op == OpCode::Id::LOOP) {
                ext_worklist.push_back(ext_pc + 1u);
                ext_worklist.push_back(instr.flow_control.dest_offset.Value() + 1u);
            } else if (eff_op == OpCode::Id::JMPC || eff_op == OpCode::Id::JMPU) {
                ext_worklist.push_back(ext_pc + 1u);
                if (!IsIgnoredB15Jump(eff_op, instr)) {
                    const u32 dest = instr.flow_control.dest_offset.Value();
                    if (!IsEndTarget(dest)) {
                        ext_worklist.push_back(dest);
                    }
                }
            } else {
                ext_worklist.push_back(ext_pc + 1u);
            }
        }

        return reachable_pcs;
    }

    void DiscoverSubroutines(const Subroutine& root) {
        if (!subroutines.insert(root).second) {
            return;
        }
        for (const u32 pc : CollectReachablePCs(root)) {
            const Instruction instr = FetchInstruction(pc);
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();
            if (op == OpCode::Id::CALL || op == OpCode::Id::CALLC || op == OpCode::Id::CALLU) {
                const u32 begin = instr.flow_control.dest_offset;
                const u32 end =
                    std::min<u32>(begin + instr.flow_control.num_instructions, MAX_PROGRAM_CODE_LENGTH);
                if (begin < end) {
                    DiscoverSubroutines(Subroutine{begin, end});
                }
            }
        }
    }

    bool HasUnstructuredJump(const Subroutine& sub) const {
        for (u32 pc = sub.begin; pc < sub.end && pc < MAX_PROGRAM_CODE_LENGTH; ++pc) {
            const Instruction instr = FetchInstruction(pc);
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();
            if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                if (IsIgnoredB15Jump(op, instr)) {
                    continue;
                }
                const u32 dest = instr.flow_control.dest_offset;
                // A jump strictly to the subroutine end or an END instruction is a clean early return
                if (dest != sub.end && !IsEndTarget(dest)) {
                    return true;
                }
            }
        }
        return false;
    }

    std::string MulExpr(const std::string& lhs, const std::string& rhs) const {
        return sanitize_mul ? fmt::format("sanitize_mul({}, {})", lhs, rhs)
                            : fmt::format("(({}) * ({}))", lhs, rhs);
    }

    void EmitSingleInstruction(Instruction instr, std::string& out, int indent) const {
        const OpCode opcode = instr.opcode.Value();
        const OpCode::Id eff_op = opcode.EffectiveOpCode();

        if (opcode.GetInfo().type == OpCode::Type::Arithmetic) {
            const SwizzlePattern swizzle = FetchSwizzle(instr.common.operand_desc_id);
            const bool is_inverted = (opcode.GetInfo().subtype & OpCode::Info::SrcInversed) != 0;
            const u32 addr_idx = instr.common.address_register_index;

            const std::string src1 = FormatSource(
                instr.common.GetSrc1(is_inverted), SelectorToString(swizzle, 1),
                swizzle.negate_src1.Value() != 0, !is_inverted ? addr_idx : 0u, options);
            const std::string src2 = FormatSource(
                instr.common.GetSrc2(is_inverted), SelectorToString(swizzle, 2),
                swizzle.negate_src2.Value() != 0, is_inverted ? addr_idx : 0u, options);
            const DestRegister dest = instr.common.dest.Value();

            switch (eff_op) {
            case OpCode::Id::ADD:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("(({}) + ({}))", src1, src2));
                break;
            case OpCode::Id::MUL:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                MulExpr(src1, src2));
                break;
            case OpCode::Id::FLR:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("floor({})", src1));
                break;
            case OpCode::Id::MAX:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("select({}, {}, ({}) > ({}))", src2, src1, src1, src2));
                break;
            case OpCode::Id::MIN:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("select({}, {}, ({}) < ({}))", src2, src1, src1, src2));
                break;
            case OpCode::Id::DP3:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("dot(({}).xyz, float3(1.0f))", MulExpr(src1, src2)),
                                true);
                break;
            case OpCode::Id::DP4:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("dot({}, float4(1.0f))", MulExpr(src1, src2)), true);
                break;
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, options, swizzle,
                    fmt::format("dot({}, float4(1.0f))",
                                MulExpr(fmt::format("float4(({}).xyz, 1.0f)", src1), src2)),
                    true);
                break;
            case OpCode::Id::DST:
            case OpCode::Id::DSTI:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("float4(1.0f, ({}).y * ({}).y, ({}).z, ({}).w)",
                                            src1, src2, src1, src2));
                break;
            case OpCode::Id::RCP:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("(1.0f / ({}).x)", src1), true);
                break;
            case OpCode::Id::RSQ:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("rsqrt(({}).x)", src1), true);
                break;
            case OpCode::Id::EX2:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("exp2(({}).x)", src1), true);
                break;
            case OpCode::Id::LG2:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle,
                                fmt::format("log2(({}).x)", src1), true);
                break;
            case OpCode::Id::MOVA:
                if (swizzle.DestComponentEnabled(0)) {
                    Indent(out, indent);
                    out += fmt::format("state.address_registers.x = int(({}).x);\n", src1);
                }
                if (swizzle.DestComponentEnabled(1)) {
                    Indent(out, indent);
                    out += fmt::format("state.address_registers.y = int(({}).y);\n", src1);
                }
                break;
            case OpCode::Id::MOV:
                EmitMaskedWrite(out, indent, dest, output_map, options, swizzle, src1);
                break;
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, options, swizzle,
                    fmt::format("select(float4(0.0f), float4(1.0f), ({}) >= ({}))", src1, src2));
                break;
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, options, swizzle,
                    fmt::format("select(float4(0.0f), float4(1.0f), ({}) < ({}))", src1, src2));
                break;
            case OpCode::Id::CMP: {
                const auto emit_cmp = [&](int comp, Instruction::Common::CompareOpType::Op cmp_op) {
                    static constexpr std::array<char, 2> kXY{'x', 'y'};
                    const std::string lhs = fmt::format("({}).{}", src1, kXY[comp]);
                    const std::string rhs = fmt::format("({}).{}", src2, kXY[comp]);
                    const char* op_str = nullptr;
                    switch (cmp_op) {
                    case Instruction::Common::CompareOpType::Equal:
                        op_str = "==";
                        break;
                    case Instruction::Common::CompareOpType::NotEqual:
                        op_str = "!=";
                        break;
                    case Instruction::Common::CompareOpType::LessThan:
                        op_str = "<";
                        break;
                    case Instruction::Common::CompareOpType::LessEqual:
                        op_str = "<=";
                        break;
                    case Instruction::Common::CompareOpType::GreaterThan:
                        op_str = ">";
                        break;
                    case Instruction::Common::CompareOpType::GreaterEqual:
                        op_str = ">=";
                        break;
                    default:
                        LOG_ERROR(Render_Metal, "Unknown PICA CMP mode: {}",
                                  static_cast<u32>(cmp_op));
                        return;
                    }
                    Indent(out, indent);
                    out += fmt::format("state.conditional_code.{} = (({}) {} ({}));\n", kXY[comp],
                                       lhs, op_str, rhs);
                };
                emit_cmp(0, instr.common.compare_op.x.Value());
                emit_cmp(1, instr.common.compare_op.y.Value());
                break;
            }
            default:
                LOG_ERROR(Render_Metal, "Unhandled PICA VS arithmetic opcode: 0x{:02x}",
                          static_cast<u32>(eff_op));
                break;
            }
            return;
        }

        if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
            const SwizzlePattern swizzle = FetchSwizzle(instr.mad.operand_desc_id);
            const bool is_inverted = (eff_op == OpCode::Id::MADI);
            const u32 addr_idx = instr.mad.address_register_index;

            const std::string src1 = FormatSource(instr.mad.GetSrc1(is_inverted),
                                                  SelectorToString(swizzle, 1),
                                                  swizzle.negate_src1.Value() != 0, 0u, options);
            const std::string src2 = FormatSource(
                instr.mad.GetSrc2(is_inverted), SelectorToString(swizzle, 2),
                swizzle.negate_src2.Value() != 0, !is_inverted ? addr_idx : 0u, options);
            const std::string src3 = FormatSource(
                instr.mad.GetSrc3(is_inverted), SelectorToString(swizzle, 3),
                swizzle.negate_src3.Value() != 0, is_inverted ? addr_idx : 0u, options);

            const std::string expr = fmt::format("(({}) + ({}))", MulExpr(src1, src2), src3);
            EmitMaskedWrite(out, indent, instr.mad.dest.Value(), output_map, options, swizzle, expr);
            return;
        }
    }

    void EmitEmitInstruction(std::string& out, int indent) const {
        if (!options.is_geometry_shader) {
            return;
        }
        Indent(out, indent);
        if (options.gs_count_only) {
            out += "gs_cnt_emit(state);\n";
        } else if (options.gs_slice_mesh) {
            out += "gs_emit_slice(state, out_mesh, vs_data, slice_begin, max_prims);\n";
        } else {
            out += "gs_emit(state, out_mesh, vs_data, base_out_vertex, max_prims);\n";
        }
    }

    void EmitSetEmitInstruction(Instruction instr, std::string& out, int indent) const {
        if (!options.is_geometry_shader) {
            return;
        }
        Indent(out, indent);
        out += fmt::format("state.emit_vertex_id = {}u;\n",
                           static_cast<u32>(instr.setemit.vertex_id.Value()));
        Indent(out, indent);
        out += fmt::format("state.emit_prim = {};\n",
                           instr.setemit.prim_emit.Value() != 0 ? "true" : "false");
        Indent(out, indent);
        out += fmt::format("state.emit_winding = {};\n",
                           instr.setemit.winding.Value() != 0 ? "true" : "false");
    }

    void CompileStructuredRange(u32 begin, u32 end, int loop_depth, std::string& out, int indent,
                                u32 sub_end) const {
        u32 pc = begin;
        const std::string call_args = SubroutineCallArgs();
        while (pc < end && pc < MAX_PROGRAM_CODE_LENGTH) {
            const Instruction instr = FetchInstruction(pc);
            const OpCode opcode = instr.opcode.Value();
            const OpCode::Id eff_op = opcode.EffectiveOpCode();

            if (opcode.GetInfo().type == OpCode::Type::Arithmetic ||
                opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
                EmitSingleInstruction(instr, out, indent);
                ++pc;
                continue;
            }

            switch (eff_op) {
            case OpCode::Id::NOP:
                ++pc;
                break;
            case OpCode::Id::EMIT:
                EmitEmitInstruction(out, indent);
                ++pc;
                break;
            case OpCode::Id::SETEMIT:
                EmitSetEmitInstruction(instr, out, indent);
                ++pc;
                break;
            case OpCode::Id::END:
                Indent(out, indent);
                out += "return true;\n";
                ++pc;
                break;
            case OpCode::Id::CALL:
            case OpCode::Id::CALLU:
            case OpCode::Id::CALLC: {
                const u32 target_begin = instr.flow_control.dest_offset;
                const u32 target_end = std::min<u32>(
                    target_begin + instr.flow_control.num_instructions, MAX_PROGRAM_CODE_LENGTH);
                const std::string callee =
                    Subroutine{target_begin, target_end}.GetName(options.function_prefix);
                if (eff_op == OpCode::Id::CALLU) {
                    Indent(out, indent);
                    out += fmt::format("if ({}) {{\n",
                                       FormatBoolUniformCond(
                                           instr.flow_control.bool_uniform_id.Value()));
                    Indent(out, indent + 1);
                    out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                    Indent(out, indent);
                    out += "}\n";
                } else if (eff_op == OpCode::Id::CALLC) {
                    Indent(out, indent);
                    out += fmt::format("if ({}) {{\n", FormatCondition(instr.flow_control));
                    Indent(out, indent + 1);
                    out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                    Indent(out, indent);
                    out += "}\n";
                } else {
                    Indent(out, indent);
                    out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                }
                ++pc;
                break;
            }
            case OpCode::Id::IFU:
            case OpCode::Id::IFC: {
                const std::string cond =
                    eff_op == OpCode::Id::IFU
                        ? FormatBoolUniformCond(instr.flow_control.bool_uniform_id.Value())
                        : FormatCondition(instr.flow_control);
                const u32 else_addr = std::min(instr.flow_control.dest_offset.Value(), end);
                const u32 end_addr =
                    std::min(else_addr + instr.flow_control.num_instructions.Value(), end);

                Indent(out, indent);
                out += fmt::format("if ({}) {{\n", cond);
                CompileStructuredRange(pc + 1, else_addr, loop_depth, out, indent + 1, sub_end);
                Indent(out, indent);
                out += "}\n";
                if (end_addr > else_addr) {
                    Indent(out, indent);
                    out += "else {\n";
                    CompileStructuredRange(else_addr, end_addr, loop_depth, out, indent + 1,
                                           sub_end);
                    Indent(out, indent);
                    out += "}\n";
                }
                pc = end_addr;
                break;
            }
            case OpCode::Id::LOOP: {
                const u32 body_begin = pc + 1;
                const u32 body_end =
                    std::min(instr.flow_control.dest_offset.Value() + 1, end);
                const u32 int_id = instr.flow_control.int_uniform_id.Value();

                Indent(out, indent);
                out += "{\n";
                Indent(out, indent + 1);
                out += "const int prev_al = state.address_registers.z;\n";
                Indent(out, indent + 1);
                out += fmt::format("const uint4 loop_u = state.uniforms->i[{}u];\n", int_id);
                Indent(out, indent + 1);
                out += "state.address_registers.z = int(loop_u.y);\n";
                Indent(out, indent + 1);
                out += "for (uint loop_i = 0u; loop_i <= loop_u.x; ++loop_i) {\n";
                CompileStructuredRange(body_begin, body_end, loop_depth + 1, out, indent + 2,
                                       sub_end);
                Indent(out, indent + 2);
                out += "state.address_registers.z = int(uint(state.address_registers.z) + loop_u.z);\n";
                Indent(out, indent + 1);
                out += "}\n";
                if (loop_depth > 0) {
                    Indent(out, indent + 1);
                    out += "state.address_registers.z = prev_al;\n";
                } else {
                    Indent(out, indent + 1);
                    out += "(void)prev_al;\n";
                }
                Indent(out, indent);
                out += "}\n";
                pc = body_end;
                break;
            }
            case OpCode::Id::BREAK:
                Indent(out, indent);
                out += "break;\n";
                ++pc;
                break;
            case OpCode::Id::BREAKC:
                Indent(out, indent);
                out += fmt::format("if ({}) {{ break; }}\n", FormatCondition(instr.flow_control));
                ++pc;
                break;
            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (eff_op == OpCode::Id::JMPU && options.gs_force_b15_false &&
                    instr.flow_control.bool_uniform_id.Value() == 15u &&
                    (instr.flow_control.num_instructions.Value() & 1u) == 0u) {
                    ++pc;
                    break;
                }
                const u32 dest = instr.flow_control.dest_offset.Value();
                const bool target_is_end =
                    FetchInstruction(dest).opcode.Value().EffectiveOpCode() == OpCode::Id::END;
                const bool ret_val = target_is_end || (dest != sub_end);
                std::string cond;
                if (eff_op == OpCode::Id::JMPC) {
                    cond = FormatCondition(instr.flow_control);
                } else {
                    const bool invert = (instr.flow_control.num_instructions.Value() & 1u) != 0;
                    cond = FormatBoolUniformCond(instr.flow_control.bool_uniform_id.Value(), invert);
                }
                Indent(out, indent);
                out += fmt::format("if ({}) {{ return {}; }}\n", cond, ret_val ? "true" : "false");
                ++pc;
                break;
            }
            default:
                LOG_ERROR(Render_Metal, "Unhandled PICA shader instruction: 0x{:02x}",
                          static_cast<u32>(eff_op));
                ++pc;
                break;
            }
        }
    }

    void CompileStateMachine(const Subroutine& sub, std::string& out, int indent) const {
        const std::string call_args = SubroutineCallArgs();
        constexpr u32 kEndSentinelPc = MAX_PROGRAM_CODE_LENGTH + 1u;
        const std::set<u32> state_pcs = CollectReachablePCs(sub);

        Indent(out, indent);
        out += fmt::format("uint pc = {}u;\n", sub.begin);
        Indent(out, indent);
        out += "uint2 if_stack[8];\n";
        Indent(out, indent);
        out += "uint if_sp = 0u;\n";
        Indent(out, indent);
        out += "uint4 loop_stack[4];\n";
        Indent(out, indent);
        out += "uint loop_prev_al[4];\n";
        Indent(out, indent);
        out += "uint loop_sp = 0u;\n";
        Indent(out, indent);
        out += fmt::format("while (pc != {}u && pc <= {}u) {{\n", sub.end, kEndSentinelPc);
        Indent(out, indent + 1);
        out += "const uint old_pc = pc;\n";
        Indent(out, indent + 1);
        out += "bool is_break = false;\n";
        Indent(out, indent + 1);
        out += "switch (pc) {\n";

        for (const u32 pc : state_pcs) {
            Indent(out, indent + 1);
            out += fmt::format("case {}u: {{\n", pc);

            const Instruction instr = FetchInstruction(pc);
            const OpCode opcode = instr.opcode.Value();
            const OpCode::Id eff_op = opcode.EffectiveOpCode();

            if (opcode.GetInfo().type == OpCode::Type::Arithmetic ||
                opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
                EmitSingleInstruction(instr, out, indent + 2);
            } else {
                switch (eff_op) {
                case OpCode::Id::NOP:
                    break;
                case OpCode::Id::EMIT:
                    EmitEmitInstruction(out, indent + 2);
                    break;
                case OpCode::Id::SETEMIT:
                    EmitSetEmitInstruction(instr, out, indent + 2);
                    break;
                case OpCode::Id::END:
                    Indent(out, indent + 2);
                    out += "return true;\n";
                    break;
                case OpCode::Id::JMPC: {
                    const u32 dest = instr.flow_control.dest_offset.Value();
                    const u32 target_pc = IsEndTarget(dest) ? kEndSentinelPc : dest;
                    Indent(out, indent + 2);
                    out += fmt::format("if ({}) {{ pc = {}u; }}\n",
                                       FormatCondition(instr.flow_control), target_pc - 1u);
                    break;
                }
                case OpCode::Id::JMPU: {
                    const bool invert = (instr.flow_control.num_instructions.Value() & 1u) != 0;
                    const std::string cond = FormatBoolUniformCond(
                        instr.flow_control.bool_uniform_id.Value(), invert);
                    const u32 dest = instr.flow_control.dest_offset.Value();
                    const u32 target_pc = IsEndTarget(dest) ? kEndSentinelPc : dest;
                    Indent(out, indent + 2);
                    out += fmt::format("if ({}) {{ pc = {}u; }}\n", cond, target_pc - 1u);
                    break;
                }
                case OpCode::Id::CALL:
                case OpCode::Id::CALLU:
                case OpCode::Id::CALLC: {
                    const u32 target_begin = instr.flow_control.dest_offset;
                    const u32 target_end = std::min<u32>(
                        target_begin + instr.flow_control.num_instructions, MAX_PROGRAM_CODE_LENGTH);
                    const std::string callee =
                        Subroutine{target_begin, target_end}.GetName(options.function_prefix);
                    if (eff_op == OpCode::Id::CALLU) {
                        Indent(out, indent + 2);
                        out += fmt::format("if ({}) {{\n",
                                           FormatBoolUniformCond(
                                               instr.flow_control.bool_uniform_id.Value()));
                        Indent(out, indent + 3);
                        out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                        Indent(out, indent + 2);
                        out += "}\n";
                    } else if (eff_op == OpCode::Id::CALLC) {
                        Indent(out, indent + 2);
                        out += fmt::format("if ({}) {{\n", FormatCondition(instr.flow_control));
                        Indent(out, indent + 3);
                        out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                        Indent(out, indent + 2);
                        out += "}\n";
                    } else {
                        Indent(out, indent + 2);
                        out += fmt::format("if ({}({})) {{ return true; }}\n", callee, call_args);
                    }
                    break;
                }
                case OpCode::Id::IFU:
                case OpCode::Id::IFC: {
                    const std::string cond =
                        eff_op == OpCode::Id::IFU
                            ? FormatBoolUniformCond(instr.flow_control.bool_uniform_id.Value())
                            : FormatCondition(instr.flow_control);
                    const u32 else_addr = instr.flow_control.dest_offset;
                    const u32 end_addr = else_addr + instr.flow_control.num_instructions;
                    Indent(out, indent + 2);
                    out += fmt::format(
                        "if ({}) {{ if (if_sp < 8u) {{ if_stack[if_sp++] = uint2({}u, {}u); }} }} else {{ pc = {}u; }}\n",
                        cond, else_addr, end_addr, else_addr - 1u);
                    break;
                }
                case OpCode::Id::LOOP: {
                    const u32 int_id = instr.flow_control.int_uniform_id.Value();
                    const u32 end_addr = instr.flow_control.dest_offset.Value() + 1u;
                    Indent(out, indent + 2);
                    out += fmt::format("const uint4 lu = state.uniforms->i[{}u];\n", int_id);
                    Indent(out, indent + 2);
                    out += "if (loop_sp < 4u) {\n";
                    Indent(out, indent + 3);
                    out += "loop_prev_al[loop_sp] = uint(state.address_registers.z);\n";
                    Indent(out, indent + 3);
                    out += fmt::format(
                        "loop_stack[loop_sp++] = uint4({}u, {}u, lu.x, lu.z);\n", pc + 1u,
                        end_addr);
                    Indent(out, indent + 2);
                    out += "}\n";
                    Indent(out, indent + 2);
                    out += "state.address_registers.z = int(lu.y);\n";
                    break;
                }
                case OpCode::Id::BREAK:
                    Indent(out, indent + 2);
                    out += "is_break = true;\n";
                    break;
                case OpCode::Id::BREAKC:
                    Indent(out, indent + 2);
                    out += fmt::format("if ({}) {{ is_break = true; }}\n",
                                       FormatCondition(instr.flow_control));
                    break;
                default:
                    break;
                }
            }

            Indent(out, indent + 2);
            out += "break;\n";
            Indent(out, indent + 1);
            out += "}\n";
        }

        Indent(out, indent + 1);
        out += fmt::format("case {}u: return true;\n", kEndSentinelPc);
        Indent(out, indent + 1);
        out += "default: return false;\n";
        Indent(out, indent + 1);
        out += "}\n";
        Indent(out, indent + 1);
        out += "++pc;\n";
        Indent(out, indent + 1);
        out += R"(const uint next_pc = old_pc + 1u;
        if (if_sp > 0u && if_stack[if_sp - 1u].x == next_pc) {
            pc = if_stack[if_sp - 1u].y;
            --if_sp;
        }
        if (loop_sp > 0u && (loop_stack[loop_sp - 1u].y == next_pc || is_break)) {
            state.address_registers.z = int(uint(state.address_registers.z) + loop_stack[loop_sp - 1u].w);
            if (!is_break && loop_stack[loop_sp - 1u].z > 0u) {
                loop_stack[loop_sp - 1u].z -= 1u;
                pc = loop_stack[loop_sp - 1u].x;
            } else {
                pc = loop_stack[loop_sp - 1u].y;
                --loop_sp;
                if (loop_sp > 0u) {
                    state.address_registers.z = int(loop_prev_al[loop_sp]);
                }
            }
        }
    }
    return false;
)";
    }

    const ProgramCode& program_code;
    const SwizzleData& swizzle_data;
    u32 main_offset;
    const std::array<u32, 16>& output_map;
    bool sanitize_mul;
    DecompileOptions options;
    Subroutine main_sub{};
    std::set<Subroutine> subroutines;
};

constexpr u32 kMaxMeshPrimsPerInvocation = 1024;

class GSAnalyzer {
public:
    GSAnalyzer(const ProgramCode& program_code_, const SwizzleData& swizzle_data_, u32 main_offset_,
               const std::array<Common::Vec4<u8>, 4>& int_uniforms_, u32 gs_output_mask_,
               const std::array<u32, 16>& required_out_comp_mask_, u32 valid_input_reg_mask_,
               bool allow_input_regs_, u32 gs_input_start_, u32 gs_input_count_,
               bool check_gs_input_window_)
        : program_code(program_code_), swizzle_data(swizzle_data_), main_offset(main_offset_),
          int_uniforms(int_uniforms_), gs_output_mask(gs_output_mask_),
          required_out_comp_mask(required_out_comp_mask_),
          valid_input_reg_mask(valid_input_reg_mask_), allow_input_regs(allow_input_regs_),
          gs_input_start(gs_input_start_), gs_input_count(gs_input_count_),
          check_gs_input_window(check_gs_input_window_) {}

    GSAnalysisResult Analyze() {
        if (main_offset >= MAX_PROGRAM_CODE_LENGTH - 1) {
            return {false, 0, false, "Invalid GS main_offset"};
        }
        const u32 main_end = FindEndOfMain(main_offset);
        if (main_end <= main_offset) {
            return {false, 0, false, "Invalid GS main range"};
        }

        AbstractGSState entry_state{};
        RangeOutcome outcome =
            AnalyzeRange(main_offset, main_end, main_end, 0, 0, false, entry_state);
        if (!outcome.ok) {
            return {false, 0, false, outcome.reject_reason};
        }
        if ((b15_live_consts & outer_written_tmp) != 0) {
            return {false, 0, false, "GS mutates b15-initialized register across invocations"};
        }
        if (outcome.max_prims == 0) {
            return {false, 0, false, "GS emits zero primitives"};
        }
        if (outcome.max_prims > kMaxMeshPrimsPerInvocation) {
            return {false, 0, false, "GS exceeds 1024 primitives per invocation"};
        }
        return {true, static_cast<u32>(outcome.max_prims), uses_b15_init, nullptr,
                std::min<u32>(max_used_tmp_reg, 15u)};
    }

private:
    enum class BankParity : u8 {
        Zero = 0,
        One = 1,
        Unknown = 2,
    };

    struct AbstractGSState {
        u64 written_tmp{0};
        u64 b15_seed_tmp{0};
        std::array<u64, 2> written_out{};
        u8 written_emit_mask{0};
        u8 written_addr{0}; // bit 0=a0.x, bit 1=a0.y, bit 2=aL
        u8 written_cmp{0};  // bit 0=cmp.x, bit 1=cmp.y
        BankParity bank{BankParity::Zero};
        bool emit_state_known{false};
        u8 emit_vertex_id{0};
        bool emit_prim{false};
        bool emit_winding{false};
        bool always_ended{false};
    };

    struct RangeOutcome {
        bool ok{true};
        const char* reject_reason{nullptr};
        AbstractGSState exit_state{};   // State falling off end of range (or hitting END if always_ended)
        AbstractGSState return_state{}; // Merged early-return (JMP to sub_end) + fallthrough
        AbstractGSState break_state{};  // Merged early-break states inside loop
        bool has_break{false};
        bool has_return{false};
        u64 max_prims{0};
    };

    Instruction FetchInstruction(u32 offset) const {
        Instruction instr{};
        if (offset < MAX_PROGRAM_CODE_LENGTH - 1) {
            instr.hex = program_code[offset];
        } else {
            instr.opcode.Assign(OpCode::Id::END);
        }
        return instr;
    }

    SwizzlePattern FetchSwizzle(u32 desc_id) const {
        SwizzlePattern swizzle{};
        swizzle.hex = swizzle_data[desc_id % MAX_SWIZZLE_DATA_LENGTH];
        return swizzle;
    }

    u32 FindEndOfMain(u32 start) const {
        u32 max_end = start;
        std::set<u32> visited;
        std::vector<u32> worklist{start};

        while (!worklist.empty()) {
            u32 pc = worklist.back();
            worklist.pop_back();

            while (pc < MAX_PROGRAM_CODE_LENGTH) {
                if (!visited.insert(pc).second) {
                    break;
                }
                max_end = std::max(max_end, pc + 1);
                const Instruction instr = FetchInstruction(pc);
                const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();

                if (op == OpCode::Id::END) {
                    break;
                }
                if (op == OpCode::Id::IFU || op == OpCode::Id::IFC) {
                    const u32 else_addr = instr.flow_control.dest_offset;
                    const u32 end_addr = else_addr + instr.flow_control.num_instructions;
                    if (else_addr < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(else_addr);
                    }
                    if (end_addr < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(end_addr);
                    }
                    ++pc;
                    continue;
                }
                if (op == OpCode::Id::LOOP) {
                    const u32 after_loop = instr.flow_control.dest_offset + 1;
                    if (after_loop < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(after_loop);
                    }
                    ++pc;
                    continue;
                }
                if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                    const u32 dest = instr.flow_control.dest_offset;
                    if (dest < MAX_PROGRAM_CODE_LENGTH) {
                        worklist.push_back(dest);
                    }
                    ++pc;
                    continue;
                }
                ++pc;
            }
        }
        return std::clamp<u32>(max_end, start + 1, MAX_PROGRAM_CODE_LENGTH);
    }

    static AbstractGSState DeadState() {
        AbstractGSState s{};
        s.always_ended = true;
        return s;
    }

    static AbstractGSState Merge(const AbstractGSState& a, const AbstractGSState& b) {
        if (a.always_ended && b.always_ended) {
            return DeadState();
        }
        if (a.always_ended) {
            return b;
        }
        if (b.always_ended) {
            return a;
        }

        AbstractGSState out{};
        out.written_tmp = a.written_tmp & b.written_tmp;
        out.b15_seed_tmp = a.b15_seed_tmp | b.b15_seed_tmp;
        out.written_out[0] = a.written_out[0] & b.written_out[0];
        out.written_out[1] = a.written_out[1] & b.written_out[1];
        out.written_emit_mask = a.written_emit_mask & b.written_emit_mask;
        out.written_addr = a.written_addr & b.written_addr;
        out.written_cmp = a.written_cmp & b.written_cmp;
        out.bank = (a.bank == b.bank) ? a.bank : BankParity::Unknown;
        if (a.emit_state_known && b.emit_state_known &&
            a.emit_vertex_id == b.emit_vertex_id && a.emit_prim == b.emit_prim &&
            a.emit_winding == b.emit_winding) {
            out.emit_state_known = true;
            out.emit_vertex_id = a.emit_vertex_id;
            out.emit_prim = a.emit_prim;
            out.emit_winding = a.emit_winding;
        }
        out.always_ended = false;
        return out;
    }

    static u32 DestMaskBits(SwizzlePattern swizzle) {
        u32 mask = 0;
        for (u32 i = 0; i < 4; ++i) {
            if (swizzle.DestComponentEnabled(i)) {
                mask |= (1u << i);
            }
        }
        return mask;
    }

    static u32 SourceReadCompMask(SwizzlePattern swizzle, u32 src_idx, u32 active_lanes) {
        u32 comp_mask = 0;
        for (u32 i = 0; i < 4; ++i) {
            if ((active_lanes & (1u << i)) == 0) {
                continue;
            }
            SwizzlePattern::Selector sel{};
            if (src_idx == 1) {
                sel = swizzle.GetSelectorSrc1(i);
            } else if (src_idx == 2) {
                sel = swizzle.GetSelectorSrc2(i);
            } else {
                sel = swizzle.GetSelectorSrc3(i);
            }
            comp_mask |= (1u << static_cast<u32>(sel));
        }
        return comp_mask;
    }

    const char* CheckSourceRead(SourceRegister src, u32 addr_idx, u32 comp_mask,
                                const AbstractGSState& state, bool inside_b15_init) const {
        const int idx = src.GetIndex();
        if (src.GetRegisterType() == RegisterType::Temporary && idx >= 0 && idx < 16) {
            max_used_tmp_reg = std::max(max_used_tmp_reg, static_cast<u32>(idx));
        }
        if (comp_mask == 0) {
            return nullptr;
        }
        switch (src.GetRegisterType()) {
        case RegisterType::Input:
            if (inside_b15_init) {
                return "GS b15 init reads per-invocation input register";
            }
            if (!allow_input_regs || idx < 0 || idx >= 16 ||
                (valid_input_reg_mask & (1u << static_cast<u32>(idx))) == 0) {
                return "Reads unpopulated GS input register";
            }
            return nullptr;
        case RegisterType::Temporary: {
            if (idx < 0 || idx >= 16) {
                return "Out-of-range temporary register read";
            }
            const u32 written =
                static_cast<u32>((state.written_tmp >> (static_cast<u32>(idx) * 4u)) & 0xFu);
            if ((written & comp_mask) != comp_mask) {
                return "Reads temporary register before definite write";
            }
            if (!inside_b15_init) {
                const u64 read_bits =
                    static_cast<u64>(comp_mask & 0xFu) << (static_cast<u32>(idx) * 4u);
                b15_live_consts |= (state.b15_seed_tmp & read_bits);
            }
            return nullptr;
        }
        case RegisterType::FloatUniform:
            if (inside_b15_init) {
                if (addr_idx != 0) {
                    return "GS b15 init uses dynamic uniform indexing";
                }
                if (check_gs_input_window && idx >= static_cast<int>(gs_input_start) &&
                    idx < static_cast<int>(gs_input_start + gs_input_count)) {
                    return "GS b15 init reads per-invocation gs_in uniform window";
                }
            }
            if (addr_idx != 0) {
                const u32 bit = 1u << (addr_idx - 1u);
                if ((state.written_addr & bit) == 0) {
                    return "Uses uninitialized address register for uniform lookup";
                }
            }
            return nullptr;
        default:
            return nullptr;
        }
    }

    static const char* CheckConditionRead(Instruction::FlowControlType flow,
                                          const AbstractGSState& state) {
        using Op = Instruction::FlowControlType::Op;
        u32 req = 0;
        switch (flow.op.Value()) {
        case Op::Or:
        case Op::And:
            req = 0b11u;
            break;
        case Op::JustX:
            req = 0b01u;
            break;
        case Op::JustY:
            req = 0b10u;
            break;
        default:
            return "Unknown conditional op";
        }
        if ((state.written_cmp & req) != req) {
            return "Branches on uninitialized conditional_code";
        }
        return nullptr;
    }

    const char* MarkDestWrite(DestRegister dst, u32 dest_mask, AbstractGSState& state,
                              bool inside_b15_init) const {
        const int idx = dst.GetIndex();
        if (dst.GetRegisterType() == RegisterType::Temporary && idx >= 0 && idx < 16) {
            max_used_tmp_reg = std::max(max_used_tmp_reg, static_cast<u32>(idx));
        }
        if (dest_mask == 0) {
            return nullptr;
        }
        if (idx < 0 || idx >= 16) {
            return nullptr;
        }
        const u64 bits = static_cast<u64>(dest_mask & 0xFu) << (static_cast<u32>(idx) * 4u);
        switch (dst.GetRegisterType()) {
        case RegisterType::Temporary:
            state.written_tmp |= bits;
            if (inside_b15_init) {
                state.b15_seed_tmp |= bits;
            } else {
                state.b15_seed_tmp &= ~bits;
                outer_written_tmp |= bits;
            }
            break;
        case RegisterType::Output:
            if (inside_b15_init) {
                return "GS b15 init writes banked output register";
            }
            if (state.bank == BankParity::Zero) {
                state.written_out[0] |= bits;
            } else if (state.bank == BankParity::One) {
                state.written_out[1] |= bits;
            }
            break;
        default:
            break;
        }
        return nullptr;
    }

    const char* StepInstruction(Instruction instr, AbstractGSState& state,
                                bool inside_b15_init) const {
        const OpCode opcode = instr.opcode.Value();
        const OpCode::Id eff_op = opcode.EffectiveOpCode();

        if (opcode.GetInfo().type == OpCode::Type::Arithmetic) {
            const SwizzlePattern swizzle = FetchSwizzle(instr.common.operand_desc_id);
            const bool is_inverted = (opcode.GetInfo().subtype & OpCode::Info::SrcInversed) != 0;
            const u32 addr_idx = instr.common.address_register_index;
            const u32 dest_mask = DestMaskBits(swizzle);

            u32 active1 = 0;
            u32 active2 = 0;
            switch (eff_op) {
            case OpCode::Id::ADD:
            case OpCode::Id::MUL:
            case OpCode::Id::MAX:
            case OpCode::Id::MIN:
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI:
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI:
                active1 = dest_mask;
                active2 = dest_mask;
                break;
            case OpCode::Id::FLR:
            case OpCode::Id::MOV:
                active1 = dest_mask;
                break;
            case OpCode::Id::DP3:
                if (dest_mask != 0) {
                    active1 = 0b0111u;
                    active2 = 0b0111u;
                }
                break;
            case OpCode::Id::DP4:
                if (dest_mask != 0) {
                    active1 = 0b1111u;
                    active2 = 0b1111u;
                }
                break;
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI:
                if (dest_mask != 0) {
                    active1 = 0b0111u;
                    active2 = 0b1111u;
                }
                break;
            case OpCode::Id::DST:
            case OpCode::Id::DSTI:
                active1 = dest_mask & 0b0110u;
                active2 = dest_mask & 0b1010u;
                break;
            case OpCode::Id::RCP:
            case OpCode::Id::RSQ:
            case OpCode::Id::EX2:
            case OpCode::Id::LG2:
                if (dest_mask != 0) {
                    active1 = 0b0001u;
                }
                break;
            case OpCode::Id::MOVA:
                active1 = dest_mask & 0b0011u;
                break;
            case OpCode::Id::CMP:
                active1 = 0b0011u;
                active2 = 0b0011u;
                break;
            default:
                return "Unsupported arithmetic opcode in GS";
            }

            if (const char* err = CheckSourceRead(
                    instr.common.GetSrc1(is_inverted), !is_inverted ? addr_idx : 0u,
                    SourceReadCompMask(swizzle, 1, active1), state, inside_b15_init)) {
                return err;
            }
            if (const char* err = CheckSourceRead(
                    instr.common.GetSrc2(is_inverted), is_inverted ? addr_idx : 0u,
                    SourceReadCompMask(swizzle, 2, active2), state, inside_b15_init)) {
                return err;
            }

            if (eff_op == OpCode::Id::MOVA) {
                if (swizzle.DestComponentEnabled(0)) {
                    state.written_addr |= 0b001u;
                }
                if (swizzle.DestComponentEnabled(1)) {
                    state.written_addr |= 0b010u;
                }
            } else if (eff_op == OpCode::Id::CMP) {
                using CompareOp = Instruction::Common::CompareOpType::Op;
                const auto op_x = instr.common.compare_op.x.Value();
                const auto op_y = instr.common.compare_op.y.Value();
                if (op_x > CompareOp::GreaterEqual || op_y > CompareOp::GreaterEqual) {
                    return "Unknown CMP compare mode in GS";
                }
                state.written_cmp |= 0b11u;
            } else {
                if (const char* err =
                        MarkDestWrite(instr.common.dest.Value(), dest_mask, state, inside_b15_init)) {
                    return err;
                }
            }
            return nullptr;
        }

        if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
            if (eff_op != OpCode::Id::MAD && eff_op != OpCode::Id::MADI) {
                return "Unsupported MAD opcode in GS";
            }
            const SwizzlePattern swizzle = FetchSwizzle(instr.mad.operand_desc_id);
            const bool is_inverted = (eff_op == OpCode::Id::MADI);
            const u32 addr_idx = instr.mad.address_register_index;
            const u32 dest_mask = DestMaskBits(swizzle);

            if (const char* err = CheckSourceRead(instr.mad.GetSrc1(is_inverted), 0u,
                                                  SourceReadCompMask(swizzle, 1, dest_mask), state,
                                                  inside_b15_init)) {
                return err;
            }
            if (const char* err = CheckSourceRead(instr.mad.GetSrc2(is_inverted),
                                                  !is_inverted ? addr_idx : 0u,
                                                  SourceReadCompMask(swizzle, 2, dest_mask), state,
                                                  inside_b15_init)) {
                return err;
            }
            if (const char* err = CheckSourceRead(instr.mad.GetSrc3(is_inverted),
                                                  is_inverted ? addr_idx : 0u,
                                                  SourceReadCompMask(swizzle, 3, dest_mask), state,
                                                  inside_b15_init)) {
                return err;
            }

            if (const char* err =
                    MarkDestWrite(instr.mad.dest.Value(), dest_mask, state, inside_b15_init)) {
                return err;
            }
            return nullptr;
        }

        return "Unexpected non-arithmetic instruction in StepInstruction";
    }

    bool IsRangeOnlyNops(u32 begin, u32 end) const {
        for (u32 pc = begin; pc < end && pc < MAX_PROGRAM_CODE_LENGTH; ++pc) {
            if (FetchInstruction(pc).opcode.Value().EffectiveOpCode() != OpCode::Id::NOP) {
                return false;
            }
        }
        return true;
    }

    RangeOutcome AnalyzeRange(u32 begin, u32 end, u32 sub_end, int loop_depth, int call_depth,
                              bool inside_b15_init, const AbstractGSState& initial_state) {
        RangeOutcome res{};
        AbstractGSState state = initial_state;
        res.return_state = DeadState();
        res.break_state = DeadState();

        u32 pc = begin;
        while (pc < end && pc < MAX_PROGRAM_CODE_LENGTH && !state.always_ended) {
            const Instruction instr = FetchInstruction(pc);
            const OpCode opcode = instr.opcode.Value();
            const OpCode::Id eff_op = opcode.EffectiveOpCode();

            if (opcode.GetInfo().type == OpCode::Type::Arithmetic ||
                opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
                if (const char* err = StepInstruction(instr, state, inside_b15_init)) {
                    res.ok = false;
                    res.reject_reason = err;
                    return res;
                }
                ++pc;
                continue;
            }

            switch (eff_op) {
            case OpCode::Id::NOP:
                ++pc;
                break;
            case OpCode::Id::END:
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot terminate with END";
                    return res;
                }
                state.always_ended = true;
                ++pc;
                break;
            case OpCode::Id::SETEMIT:
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot use SETEMIT";
                    return res;
                }
                saw_emit_or_setemit = true;
                state.emit_state_known = true;
                state.emit_vertex_id = static_cast<u8>(instr.setemit.vertex_id.Value());
                state.emit_prim = instr.setemit.prim_emit.Value() != 0;
                state.emit_winding = instr.setemit.winding.Value() != 0;
                ++pc;
                break;
            case OpCode::Id::EMIT: {
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot EMIT";
                    return res;
                }
                saw_emit_or_setemit = true;
                if (!state.emit_state_known) {
                    res.ok = false;
                    res.reject_reason = "EMIT before SETEMIT in GS";
                    return res;
                }
                if (state.emit_vertex_id >= 3) {
                    res.ok = false;
                    res.reject_reason = "Invalid EMIT vertex_id >= 3";
                    return res;
                }
                if (state.bank == BankParity::Unknown) {
                    res.ok = false;
                    res.reject_reason = "Ambiguous output_bank parity at EMIT";
                    return res;
                }
                const u64 bank_written = state.written_out[static_cast<u32>(state.bank)];
                for (u32 reg : Common::BitSet<u32>(gs_output_mask)) {
                    const u32 req = required_out_comp_mask[reg] & 0xFu;
                    if (req == 0) {
                        continue;
                    }
                    const u32 got = static_cast<u32>((bank_written >> (reg * 4u)) & 0xFu);
                    if ((got & req) != req) {
                        res.ok = false;
                        res.reject_reason = "EMIT reads unwritten GS output register component";
                        return res;
                    }
                }
                state.written_emit_mask |= static_cast<u8>(1u << state.emit_vertex_id);
                if (state.emit_prim) {
                    if (state.written_emit_mask != 0b111u) {
                        res.ok = false;
                        res.reject_reason = "Primitive EMIT relies on cross-invocation emit_buffer";
                        return res;
                    }
                    res.max_prims += 1;
                    if (res.max_prims > kMaxMeshPrimsPerInvocation) {
                        res.ok = false;
                        res.reject_reason = "GS exceeds 1024 primitives per invocation";
                        return res;
                    }
                }
                state.bank = (state.bank == BankParity::Zero) ? BankParity::One : BankParity::Zero;
                ++pc;
                break;
            }
            case OpCode::Id::CALL:
            case OpCode::Id::CALLU:
            case OpCode::Id::CALLC: {
                if (call_depth >= 4) {
                    res.ok = false;
                    res.reject_reason = "GS CALL nesting exceeds hardware depth 4";
                    return res;
                }
                if (eff_op == OpCode::Id::CALLU) {
                    const u32 bool_id = instr.flow_control.bool_uniform_id.Value();
                    if (bool_id == 15u) {
                        res.ok = false;
                        res.reject_reason = "GS branches on cross-invocation b15";
                        return res;
                    }
                } else if (eff_op == OpCode::Id::CALLC) {
                    if (const char* err = CheckConditionRead(instr.flow_control, state)) {
                        res.ok = false;
                        res.reject_reason = err;
                        return res;
                    }
                }

                const u32 target_begin = instr.flow_control.dest_offset.Value();
                const u32 num_instr = instr.flow_control.num_instructions.Value();
                const u32 target_end = target_begin + num_instr;
                if (num_instr == 0 || target_end > MAX_PROGRAM_CODE_LENGTH) {
                    res.ok = false;
                    res.reject_reason = "Malformed GS CALL target range";
                    return res;
                }
                const Subroutine callee{target_begin, target_end};
                if (!active_calls.insert(callee).second) {
                    res.ok = false;
                    res.reject_reason = "Recursive CALL in GS";
                    return res;
                }
                const RangeOutcome sub_res = AnalyzeRange(
                    target_begin, target_end, target_end, loop_depth, call_depth + 1,
                    inside_b15_init, state);
                active_calls.erase(callee);
                if (!sub_res.ok) {
                    return sub_res;
                }
                if (sub_res.has_break) {
                    res.ok = false;
                    res.reject_reason = "BREAK inside CALL subroutine not supported";
                    return res;
                }
                res.max_prims += sub_res.max_prims;
                if (res.max_prims > kMaxMeshPrimsPerInvocation) {
                    res.ok = false;
                    res.reject_reason = "GS exceeds 1024 primitives per invocation";
                    return res;
                }

                const AbstractGSState after_call =
                    sub_res.has_return ? Merge(sub_res.exit_state, sub_res.return_state)
                                       : sub_res.exit_state;
                if (eff_op == OpCode::Id::CALL) {
                    state = after_call;
                } else {
                    state = Merge(after_call, state);
                }
                ++pc;
                break;
            }
            case OpCode::Id::IFU:
            case OpCode::Id::IFC: {
                const u32 else_addr = instr.flow_control.dest_offset.Value();
                const u32 end_addr = else_addr + instr.flow_control.num_instructions.Value();
                if (else_addr < pc + 1 || else_addr > end || end_addr < else_addr ||
                    end_addr > end) {
                    res.ok = false;
                    res.reject_reason = "Malformed GS IF range";
                    return res;
                }
                if (eff_op == OpCode::Id::IFU &&
                    instr.flow_control.bool_uniform_id.Value() == 15u) {
                    if (inside_b15_init || loop_depth != 0 || call_depth != 0 ||
                        saw_emit_or_setemit || end_addr <= else_addr ||
                        !IsRangeOnlyNops(pc + 1, else_addr)) {
                        res.ok = false;
                        res.reject_reason = "GS branches on cross-invocation b15";
                        return res;
                    }
                    const u8 pre_addr = state.written_addr;
                    const u8 pre_cmp = state.written_cmp;
                    const RangeOutcome init_res = AnalyzeRange(
                        else_addr, end_addr, sub_end, loop_depth, call_depth, true, state);
                    if (!init_res.ok) {
                        return init_res;
                    }
                    if (init_res.has_return || init_res.has_break ||
                        init_res.exit_state.always_ended || init_res.max_prims != 0) {
                        res.ok = false;
                        res.reject_reason = "GS b15 init must fall through uniformly";
                        return res;
                    }
                    state = init_res.exit_state;
                    state.written_addr = pre_addr;
                    state.written_cmp = pre_cmp;
                    uses_b15_init = true;
                    pc = end_addr;
                    break;
                }
                if (eff_op == OpCode::Id::IFC) {
                    if (const char* err = CheckConditionRead(instr.flow_control, state)) {
                        res.ok = false;
                        res.reject_reason = err;
                        return res;
                    }
                }
                const RangeOutcome then_res = AnalyzeRange(
                    pc + 1, else_addr, sub_end, loop_depth, call_depth, inside_b15_init, state);
                if (!then_res.ok) {
                    return then_res;
                }
                RangeOutcome else_res{};
                else_res.exit_state = state;
                if (end_addr > else_addr) {
                    else_res = AnalyzeRange(else_addr, end_addr, sub_end, loop_depth, call_depth,
                                            inside_b15_init, state);
                    if (!else_res.ok) {
                        return else_res;
                    }
                }
                res.max_prims += std::max(then_res.max_prims, else_res.max_prims);
                if (res.max_prims > kMaxMeshPrimsPerInvocation) {
                    res.ok = false;
                    res.reject_reason = "GS exceeds 1024 primitives per invocation";
                    return res;
                }
                if (then_res.has_return) {
                    res.has_return = true;
                    res.return_state = Merge(res.return_state, then_res.return_state);
                }
                if (else_res.has_return) {
                    res.has_return = true;
                    res.return_state = Merge(res.return_state, else_res.return_state);
                }
                if (then_res.has_break) {
                    res.has_break = true;
                    res.break_state = Merge(res.break_state, then_res.break_state);
                }
                if (else_res.has_break) {
                    res.has_break = true;
                    res.break_state = Merge(res.break_state, else_res.break_state);
                }
                state = Merge(then_res.exit_state, else_res.exit_state);
                pc = end_addr;
                break;
            }
            case OpCode::Id::LOOP: {
                const u32 body_begin = pc + 1;
                const u32 body_end = instr.flow_control.dest_offset.Value() + 1;
                if (body_end < body_begin || body_end > end) {
                    res.ok = false;
                    res.reject_reason = "Malformed GS LOOP range";
                    return res;
                }
                const u32 int_id = instr.flow_control.int_uniform_id.Value();
                const u32 iterations = static_cast<u32>(int_uniforms[int_id].x) + 1u;

                const u8 prev_al_written = state.written_addr & 0b100u;
                AbstractGSState iter_state = state;
                iter_state.written_addr |= 0b100u;

                // Simulate enough iterations to capture dual-bank parity and verify safety
                // across iterations (exact for <= 4, parity-preserving fixed point for > 4).
                const u32 sim_iters =
                    (iterations <= 4u) ? iterations : ((iterations & 1u) != 0u ? 3u : 4u);

                u64 per_iter_prims = 0;
                AbstractGSState break_merged = DeadState();
                bool any_break = false;
                for (u32 it = 0; it < sim_iters; ++it) {
                    const RangeOutcome body_res =
                        AnalyzeRange(body_begin, body_end, sub_end, loop_depth + 1, call_depth,
                                     inside_b15_init, iter_state);
                    if (!body_res.ok) {
                        return body_res;
                    }
                    if (body_res.has_return) {
                        res.has_return = true;
                        res.return_state = Merge(res.return_state, body_res.return_state);
                    }
                    per_iter_prims = std::max(per_iter_prims, body_res.max_prims);
                    if (body_res.has_break) {
                        any_break = true;
                        break_merged = Merge(break_merged, body_res.break_state);
                    }
                    iter_state = body_res.exit_state;
                    if (iter_state.always_ended) {
                        break;
                    }
                }

                const u64 loop_max_prims =
                    iter_state.always_ended && !any_break
                        ? per_iter_prims
                        : static_cast<u64>(iterations) * per_iter_prims;
                res.max_prims += loop_max_prims;
                if (res.max_prims > kMaxMeshPrimsPerInvocation) {
                    res.ok = false;
                    res.reject_reason = "GS LOOP exceeds 1024 primitives per invocation";
                    return res;
                }

                if (any_break) {
                    state = Merge(iter_state, break_merged);
                } else {
                    state = iter_state;
                }
                if (loop_depth > 0 && !state.always_ended) {
                    state.written_addr = static_cast<u8>((state.written_addr & ~0b100u) |
                                                         prev_al_written);
                }
                pc = body_end;
                break;
            }
            case OpCode::Id::BREAK:
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot BREAK";
                    return res;
                }
                res.has_break = true;
                res.break_state = Merge(res.break_state, state);
                state = DeadState();
                ++pc;
                break;
            case OpCode::Id::BREAKC:
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot BREAKC";
                    return res;
                }
                if (const char* err = CheckConditionRead(instr.flow_control, state)) {
                    res.ok = false;
                    res.reject_reason = err;
                    return res;
                }
                res.has_break = true;
                res.break_state = Merge(res.break_state, state);
                ++pc;
                break;
            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (inside_b15_init) {
                    res.ok = false;
                    res.reject_reason = "GS b15 init cannot JMP";
                    return res;
                }
                const u32 dest = instr.flow_control.dest_offset.Value();
                if (eff_op == OpCode::Id::JMPU &&
                    instr.flow_control.bool_uniform_id.Value() == 15u) {
                    const bool invert = (instr.flow_control.num_instructions.Value() & 1u) != 0u;
                    if (invert || dest <= pc + 1 || dest > end || loop_depth != 0 ||
                        call_depth != 0 || saw_emit_or_setemit) {
                        res.ok = false;
                        res.reject_reason = "GS branches on cross-invocation b15";
                        return res;
                    }
                    const u8 pre_addr = state.written_addr;
                    const u8 pre_cmp = state.written_cmp;
                    const RangeOutcome init_res =
                        AnalyzeRange(pc + 1, dest, sub_end, loop_depth, call_depth, true, state);
                    if (!init_res.ok) {
                        return init_res;
                    }
                    if (init_res.has_return || init_res.has_break ||
                        init_res.exit_state.always_ended || init_res.max_prims != 0) {
                        res.ok = false;
                        res.reject_reason = "GS b15 init must fall through uniformly";
                        return res;
                    }
                    state = init_res.exit_state;
                    state.written_addr = pre_addr;
                    state.written_cmp = pre_cmp;
                    uses_b15_init = true;
                    pc = dest;
                    break;
                }
                if (eff_op == OpCode::Id::JMPC) {
                    if (const char* err = CheckConditionRead(instr.flow_control, state)) {
                        res.ok = false;
                        res.reject_reason = err;
                        return res;
                    }
                }
                const bool target_is_end =
                    FetchInstruction(dest).opcode.Value().EffectiveOpCode() == OpCode::Id::END;
                if (target_is_end) {
                    // Taken path hits END immediately; fallthrough path continues unchanged
                    ++pc;
                } else if (dest == sub_end) {
                    res.has_return = true;
                    res.return_state = Merge(res.return_state, state);
                    ++pc;
                } else {
                    res.ok = false;
                    res.reject_reason = "Unstructured JMP in GS";
                    return res;
                }
                break;
            }
            default:
                res.ok = false;
                res.reject_reason = "Unsupported instruction in GS";
                return res;
            }
        }

        res.exit_state = state;
        return res;
    }

    const ProgramCode& program_code;
    const SwizzleData& swizzle_data;
    u32 main_offset;
    const std::array<Common::Vec4<u8>, 4>& int_uniforms;
    u32 gs_output_mask;
    const std::array<u32, 16>& required_out_comp_mask;
    u32 valid_input_reg_mask;
    bool allow_input_regs;
    u32 gs_input_start{0};
    u32 gs_input_count{0};
    bool check_gs_input_window{false};
    bool saw_emit_or_setemit{false};
    bool uses_b15_init{false};
    mutable u64 b15_live_consts{0};
    mutable u64 outer_written_tmp{0};
    mutable u32 max_used_tmp_reg{0};
    std::set<Subroutine> active_calls;
};

} // namespace

GSAnalysisResult AnalyzeGeometryShader(const ProgramCode& program_code,
                                       const SwizzleData& swizzle_data, u32 main_offset,
                                       const std::array<Common::Vec4<u8>, 4>& int_uniforms,
                                       u32 gs_output_mask,
                                       const std::array<u32, 16>& required_out_comp_mask,
                                       u32 valid_input_reg_mask, bool allow_input_regs,
                                       u32 gs_input_start, u32 gs_input_count,
                                       bool check_gs_input_window) {
    GSAnalyzer analyzer(program_code, swizzle_data, main_offset, int_uniforms, gs_output_mask,
                        required_out_comp_mask, valid_input_reg_mask, allow_input_regs,
                        gs_input_start, gs_input_count, check_gs_input_window);
    return analyzer.Analyze();
}

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul) {
    return DecompileProgram(program_code, swizzle_data, main_offset, output_map, sanitize_mul,
                            DecompileOptions{});
}

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul, const DecompileOptions& options) {
    MSLShaderCompiler compiler(program_code, swizzle_data, main_offset, output_map, sanitize_mul,
                               options);
    return compiler.Compile();
}

} // namespace Pica::Shader::Generator::MSL
