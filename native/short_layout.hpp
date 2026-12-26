#pragma once

#include <algorithm>
#include <any>
#include <map>
#include <stdexcept>
#include <vector>
#include <op_fuser/fuse_types.hpp>

// STX SDMHA with valid_seq_mask needs 1024-row Q/K/V buffers. The mixed
// encoder shortens only the row-wise work after attention. Its caller must
// restrict requests to 2..575 tokens and initialize the entire input tensor.
inline void verify_short(const OpsFusion::Metadata& plan) {
    using Shape = std::vector<int>;
    struct Life {
        const OpsFusion::Metadata::OffsetInfo& t;
        size_t written, first, last;
    };
    constexpr size_t full = 1024 * 2048, cut = 576 * 2048;
    std::map<std::string, Life> live;
    size_t index = 0, masks = 0;
    auto require = [](bool ok, const std::string& name) {
        if (!ok) throw std::runtime_error("Invalid short DD layout for " + name);
    };
    auto produce = [&](const std::string& name, size_t bytes, const char* group) {
        const auto& t = plan.tensor_map.at(name);
        const auto& bo = plan.fused_tensors.at(group);
        require(t.parent_name == group && t.arg_idx == bo.arg_idx &&
                t.dtype == (name == "valid" ? "int32" : "bfloat16") &&
                t.offset <= bo.size && t.size_in_bytes <= bo.size - t.offset &&
                live.emplace(name, Life{t, bytes, index, index}).second, name);
    };
    produce("x", full, "in");
    produce("valid", 16, "in");
    std::map<std::string, size_t> reads;
    for (const auto& op : plan.op_list) {
        if (op.type == "PM_LOAD" || op.type == "RECORD_TIMER") continue;
        ++index;
        auto attr = [&](const char* key) -> const Shape& {
            return std::any_cast<const Shape&>(op.attr.at(key));
        };
        auto bytes = [&](const Shape& s) -> size_t {
            require(s.size() == 3 && s[0] == 1 && (s[1] == 576 || s[1] == 1024) &&
                    (s[2] == 1024 || s[2] == 4096), op.name);
            return 2u * s[1] * s[2];
        };
        std::vector<size_t> inputs;
        size_t output = full;
        if (op.type == "SDMHA") {
            require(attr("input_shape") == Shape{1,1024,64,1024} && attr("num_heads") == Shape{16} &&
                    attr("valid_seq_mask") == Shape{1} && op.in_args.at(3) == "valid", op.name);
            inputs = {full, full, full, 16};
            ++masks;
        } else if (op.type == "SDAdd") {
            require(attr("a_shape") == attr("b_shape") && attr("a_shape") == attr("c_shape"), op.name);
            output = bytes(attr("c_shape"));
            inputs = {output, output};
        } else {
            const auto& x = attr("input_shape");
            const auto& y = attr("output_shape");
            inputs = {bytes(x)};
            output = bytes(y);
            if (op.type == "SDGemm")
                require(x[1] == y[1] && attr("weight_shape") == Shape{x[2],y[2]}, op.name);
            else require(op.type == "SDLayerNorm" && x == y, op.name);
        }
        require(op.in_args.size() == inputs.size() && op.out_args.size() == 1, op.name);
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& name = op.in_args[i];
            auto& src = live.at(name);
            src.last = index;
            reads[name] = std::max(reads[name], inputs[i]);
            if (inputs[i] <= src.written) continue;
            // Padded QKV can only access BF16 bytes written earlier during this invocation.
            require(op.type == "SDGemm" && attr("trans_head") == Shape{1} &&
                    src.written == cut && inputs[i] == full && src.t.parent_name == "scratch" &&
                    src.t.size_in_bytes >= full && std::any_of(live.begin(), live.end(), [&](const auto& entry) {
                        const auto& prev = entry.second;
                        return prev.t.parent_name == "scratch" && prev.t.offset <= src.t.offset + cut &&
                               prev.t.offset + prev.written >= src.t.offset + full;
                    }), name);
        }
        const auto& out = op.out_args[0];
        produce(out, output, out == "y" ? "out" : "scratch");
    }
    require(index == 264 && masks == 24 && live.at("y").written == cut, "encoder");
    for (const auto& [name, a] : live) {
        const auto need = std::max(a.written, reads[name]);
        require(a.t.size_in_bytes >= need && a.t.op_tensor_size >= need, name);
        for (const auto& [other, b] : live) {
            if (&a == &b || a.t.parent_name != b.t.parent_name || a.last < b.first || b.last < a.first) continue;
            require(a.t.offset + a.t.size_in_bytes <= b.t.offset || b.t.offset + b.t.size_in_bytes <= a.t.offset,
                    name + " and " + other);
        }
    }
}
