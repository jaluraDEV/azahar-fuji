// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <nihstro/shader_bytecode.h>
#include "common/assert.h"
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

    std::string GetName() const {
        return fmt::format("sub_{:04x}_{:04x}", begin, end);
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
                         u32 address_register_index) {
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
            base = idx < 96 ? fmt::format("state.uniforms->f[{}]", idx) : "float4(1.0f)";
        } else {
            base = fmt::format("read_uniform_indexed(state.uniforms, {}u, state.address_registers[{}])",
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

std::string FormatDest(DestRegister dst, const std::array<u32, 16>& output_map) {
    const int idx = dst.GetIndex();
    switch (dst.GetRegisterType()) {
    case RegisterType::Output:
        if (idx >= 0 && idx < 16) {
            const u32 mapped = output_map[idx];
            if (mapped < 7) {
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
                     const std::array<u32, 16>& output_map, SwizzlePattern swizzle,
                     const std::string& rhs, bool is_scalar_replicate = false) {
    const std::string dest_name = FormatDest(dst, output_map);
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
                      u32 main_offset_, const std::array<u32, 16>& output_map_, bool sanitize_mul_)
        : program_code(program_code_), swizzle_data(swizzle_data_), main_offset(main_offset_),
          output_map(output_map_), sanitize_mul(sanitize_mul_) {}

    std::string Compile() {
        const u32 main_end = FindEndOfMain(main_offset);
        main_sub = Subroutine{main_offset, main_end};
        DiscoverSubroutines(main_sub);

        std::string code;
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

        for (const auto& sub : subroutines) {
            code += fmt::format("void {}(thread VSState& state);\n", sub.GetName());
        }
        code += '\n';

        for (const auto& sub : subroutines) {
            code += fmt::format("void {}(thread VSState& state) {{\n", sub.GetName());
            if (HasUnstructuredJump(sub)) {
                CompileStateMachine(sub, code, 1);
            } else {
                CompileStructuredRange(sub.begin, sub.end, 0, code, 1);
            }
            code += "}\n\n";
        }

        code += fmt::format("inline void exec_shader(thread VSState& state) {{\n    {}(state);\n}}\n",
                            main_sub.GetName());
        return code;
    }

private:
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

    void DiscoverSubroutines(const Subroutine& root) {
        if (!subroutines.insert(root).second) {
            return;
        }
        for (u32 pc = root.begin; pc < root.end && pc < MAX_PROGRAM_CODE_LENGTH; ++pc) {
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
                const u32 dest = instr.flow_control.dest_offset;
                // A jump strictly to the subroutine end or an END instruction is a clean early return
                const Instruction target_instr = FetchInstruction(dest);
                if (dest != sub.end &&
                    target_instr.opcode.Value().EffectiveOpCode() != OpCode::Id::END) {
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
                swizzle.negate_src1.Value() != 0, !is_inverted ? addr_idx : 0u);
            const std::string src2 = FormatSource(
                instr.common.GetSrc2(is_inverted), SelectorToString(swizzle, 2),
                swizzle.negate_src2.Value() != 0, is_inverted ? addr_idx : 0u);
            const DestRegister dest = instr.common.dest.Value();

            switch (eff_op) {
            case OpCode::Id::ADD:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("(({}) + ({}))", src1, src2));
                break;
            case OpCode::Id::MUL:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle, MulExpr(src1, src2));
                break;
            case OpCode::Id::FLR:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("floor({})", src1));
                break;
            case OpCode::Id::MAX:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("select({}, {}, ({}) > ({}))", src2, src1, src1, src2));
                break;
            case OpCode::Id::MIN:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("select({}, {}, ({}) < ({}))", src2, src1, src1, src2));
                break;
            case OpCode::Id::DP3:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("dot(({}).xyz, float3(1.0f))", MulExpr(src1, src2)),
                                true);
                break;
            case OpCode::Id::DP4:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("dot({}, float4(1.0f))", MulExpr(src1, src2)), true);
                break;
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, swizzle,
                    fmt::format("dot({}, float4(1.0f))",
                                MulExpr(fmt::format("float4(({}).xyz, 1.0f)", src1), src2)),
                    true);
                break;
            case OpCode::Id::DST:
            case OpCode::Id::DSTI:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("float4(1.0f, ({}).y * ({}).y, ({}).z, ({}).w)",
                                            src1, src2, src1, src2));
                break;
            case OpCode::Id::RCP:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("(1.0f / ({}).x)", src1), true);
                break;
            case OpCode::Id::RSQ:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("rsqrt(({}).x)", src1), true);
                break;
            case OpCode::Id::EX2:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
                                fmt::format("exp2(({}).x)", src1), true);
                break;
            case OpCode::Id::LG2:
                EmitMaskedWrite(out, indent, dest, output_map, swizzle,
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
                EmitMaskedWrite(out, indent, dest, output_map, swizzle, src1);
                break;
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, swizzle,
                    fmt::format("select(float4(0.0f), float4(1.0f), ({}) >= ({}))", src1, src2));
                break;
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI:
                EmitMaskedWrite(
                    out, indent, dest, output_map, swizzle,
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
                                                  swizzle.negate_src1.Value() != 0, 0u);
            const std::string src2 = FormatSource(
                instr.mad.GetSrc2(is_inverted), SelectorToString(swizzle, 2),
                swizzle.negate_src2.Value() != 0, !is_inverted ? addr_idx : 0u);
            const std::string src3 = FormatSource(
                instr.mad.GetSrc3(is_inverted), SelectorToString(swizzle, 3),
                swizzle.negate_src3.Value() != 0, is_inverted ? addr_idx : 0u);

            const std::string expr = fmt::format("(({}) + ({}))", MulExpr(src1, src2), src3);
            EmitMaskedWrite(out, indent, instr.mad.dest.Value(), output_map, swizzle, expr);
            return;
        }
    }

    void CompileStructuredRange(u32 begin, u32 end, int loop_depth, std::string& out, int indent) const {
        u32 pc = begin;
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
            case OpCode::Id::END:
                Indent(out, indent);
                out += "return;\n";
                ++pc;
                break;
            case OpCode::Id::CALL:
            case OpCode::Id::CALLU:
            case OpCode::Id::CALLC: {
                const u32 target_begin = instr.flow_control.dest_offset;
                const u32 target_end = std::min<u32>(
                    target_begin + instr.flow_control.num_instructions, MAX_PROGRAM_CODE_LENGTH);
                const std::string callee = Subroutine{target_begin, target_end}.GetName();
                if (eff_op == OpCode::Id::CALLU) {
                    Indent(out, indent);
                    out += fmt::format("if ((state.uniforms->b & (1u << {}u)) != 0u) {{\n",
                                       instr.flow_control.bool_uniform_id.Value());
                    Indent(out, indent + 1);
                    out += fmt::format("{}(state);\n", callee);
                    Indent(out, indent);
                    out += "}\n";
                } else if (eff_op == OpCode::Id::CALLC) {
                    Indent(out, indent);
                    out += fmt::format("if ({}) {{\n", FormatCondition(instr.flow_control));
                    Indent(out, indent + 1);
                    out += fmt::format("{}(state);\n", callee);
                    Indent(out, indent);
                    out += "}\n";
                } else {
                    Indent(out, indent);
                    out += fmt::format("{}(state);\n", callee);
                }
                ++pc;
                break;
            }
            case OpCode::Id::IFU:
            case OpCode::Id::IFC: {
                const std::string cond =
                    eff_op == OpCode::Id::IFU
                        ? fmt::format("(state.uniforms->b & (1u << {}u)) != 0u",
                                      instr.flow_control.bool_uniform_id.Value())
                        : FormatCondition(instr.flow_control);
                const u32 else_addr = std::min(instr.flow_control.dest_offset.Value(), end);
                const u32 end_addr =
                    std::min(else_addr + instr.flow_control.num_instructions.Value(), end);

                Indent(out, indent);
                out += fmt::format("if ({}) {{\n", cond);
                CompileStructuredRange(pc + 1, else_addr, loop_depth, out, indent + 1);
                Indent(out, indent);
                out += "}\n";
                if (end_addr > else_addr) {
                    Indent(out, indent);
                    out += "else {\n";
                    CompileStructuredRange(else_addr, end_addr, loop_depth, out, indent + 1);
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
                CompileStructuredRange(body_begin, body_end, loop_depth + 1, out, indent + 2);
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
                Indent(out, indent);
                out += fmt::format("if ({}) {{ return; }}\n", FormatCondition(instr.flow_control));
                ++pc;
                break;
            case OpCode::Id::JMPU: {
                const bool invert = (instr.flow_control.num_instructions.Value() & 1u) != 0;
                const std::string cond =
                    fmt::format("(state.uniforms->b & (1u << {}u)) {} 0u",
                                instr.flow_control.bool_uniform_id.Value(), invert ? "==" : "!=");
                Indent(out, indent);
                out += fmt::format("if ({}) {{ return; }}\n", cond);
                ++pc;
                break;
            }
            default:
                LOG_ERROR(Render_Metal, "Unhandled PICA VS instruction: 0x{:02x}",
                          static_cast<u32>(eff_op));
                ++pc;
                break;
            }
        }
    }

    void CompileStateMachine(const Subroutine& sub, std::string& out, int indent) const {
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
        out += fmt::format("while (pc < {}u) {{\n", sub.end);
        Indent(out, indent + 1);
        out += "bool is_break = false;\n";
        Indent(out, indent + 1);
        out += "switch (pc) {\n";

        for (u32 pc = sub.begin; pc < sub.end && pc < MAX_PROGRAM_CODE_LENGTH; ++pc) {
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
                case OpCode::Id::EMIT:
                case OpCode::Id::SETEMIT:
                    break;
                case OpCode::Id::END:
                    Indent(out, indent + 2);
                    out += "return;\n";
                    break;
                case OpCode::Id::JMPC:
                    Indent(out, indent + 2);
                    out += fmt::format("if ({}) {{ pc = {}u; }}\n",
                                       FormatCondition(instr.flow_control),
                                       instr.flow_control.dest_offset.Value() - 1u);
                    break;
                case OpCode::Id::JMPU: {
                    const bool invert = (instr.flow_control.num_instructions.Value() & 1u) != 0;
                    const std::string cond = fmt::format(
                        "(state.uniforms->b & (1u << {}u)) {} 0u",
                        instr.flow_control.bool_uniform_id.Value(), invert ? "==" : "!=");
                    Indent(out, indent + 2);
                    out += fmt::format("if ({}) {{ pc = {}u; }}\n", cond,
                                       instr.flow_control.dest_offset.Value() - 1u);
                    break;
                }
                case OpCode::Id::CALL:
                case OpCode::Id::CALLU:
                case OpCode::Id::CALLC: {
                    const u32 target_begin = instr.flow_control.dest_offset;
                    const u32 target_end = std::min<u32>(
                        target_begin + instr.flow_control.num_instructions, MAX_PROGRAM_CODE_LENGTH);
                    const std::string callee = Subroutine{target_begin, target_end}.GetName();
                    if (eff_op == OpCode::Id::CALLU) {
                        Indent(out, indent + 2);
                        out += fmt::format("if ((state.uniforms->b & (1u << {}u)) != 0u) {{\n",
                                           instr.flow_control.bool_uniform_id.Value());
                        Indent(out, indent + 3);
                        out += fmt::format("{}(state);\n", callee);
                        Indent(out, indent + 2);
                        out += "}\n";
                    } else if (eff_op == OpCode::Id::CALLC) {
                        Indent(out, indent + 2);
                        out += fmt::format("if ({}) {{\n", FormatCondition(instr.flow_control));
                        Indent(out, indent + 3);
                        out += fmt::format("{}(state);\n", callee);
                        Indent(out, indent + 2);
                        out += "}\n";
                    } else {
                        Indent(out, indent + 2);
                        out += fmt::format("{}(state);\n", callee);
                    }
                    break;
                }
                case OpCode::Id::IFU:
                case OpCode::Id::IFC: {
                    const std::string cond =
                        eff_op == OpCode::Id::IFU
                            ? fmt::format("(state.uniforms->b & (1u << {}u)) != 0u",
                                          instr.flow_control.bool_uniform_id.Value())
                            : FormatCondition(instr.flow_control);
                    const u32 else_addr = instr.flow_control.dest_offset;
                    const u32 end_addr = else_addr + instr.flow_control.num_instructions;
                    Indent(out, indent + 2);
                    out += fmt::format(
                        "if ({}) {{ if_stack[if_sp++] = uint2({}u, {}u); }} else {{ pc = {}u; }}\n",
                        cond, else_addr, end_addr, else_addr - 1u);
                    break;
                }
                case OpCode::Id::LOOP: {
                    const u32 int_id = instr.flow_control.int_uniform_id.Value();
                    const u32 end_addr = instr.flow_control.dest_offset.Value() + 1u;
                    Indent(out, indent + 2);
                    out += fmt::format("const uint4 lu = state.uniforms->i[{}u];\n", int_id);
                    Indent(out, indent + 2);
                    out += "loop_prev_al[loop_sp] = uint(state.address_registers.z);\n";
                    Indent(out, indent + 2);
                    out += fmt::format(
                        "loop_stack[loop_sp++] = uint4({}u, {}u, lu.x, lu.z);\n", pc + 1u,
                        end_addr);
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
        out += "default: return;\n";
        Indent(out, indent + 1);
        out += "}\n";
        Indent(out, indent + 1);
        out += "++pc;\n";
        Indent(out, indent + 1);
        out += R"(while (if_sp > 0u && if_stack[if_sp - 1u].x == pc) {
            pc = if_stack[if_sp - 1u].y;
            --if_sp;
        }
        while (loop_sp > 0u && (loop_stack[loop_sp - 1u].y == pc || is_break)) {
            state.address_registers.z = int(uint(state.address_registers.z) + loop_stack[loop_sp - 1u].w);
            if (!is_break && loop_stack[loop_sp - 1u].z > 0u) {
                loop_stack[loop_sp - 1u].z -= 1u;
                pc = loop_stack[loop_sp - 1u].x;
                is_break = false;
            } else {
                pc = loop_stack[loop_sp - 1u].y;
                --loop_sp;
                is_break = false;
                if (loop_sp > 0u) {
                    state.address_registers.z = int(loop_prev_al[loop_sp]);
                }
            }
        }
    }
)";
    }

    const ProgramCode& program_code;
    const SwizzleData& swizzle_data;
    u32 main_offset;
    const std::array<u32, 16>& output_map;
    bool sanitize_mul;
    Subroutine main_sub{};
    std::set<Subroutine> subroutines;
};

} // namespace

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul) {
    MSLShaderCompiler compiler(program_code, swizzle_data, main_offset, output_map, sanitize_mul);
    return compiler.Compile();
}

} // namespace Pica::Shader::Generator::MSL
