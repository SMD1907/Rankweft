// The AMD SDK exposes OpsFusion as a C++ interface. Keep SDK objects on this side of the ABI.
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>
#include <op_fuser/fusion_rt.hpp>
#include <xclbin_container.hpp>
#include "short_layout.hpp"

namespace {
constexpr auto image_id = "stx_SD_unified_fastpm_2x4x4";
// The return value of rw_run must match the Rust Route discriminant.
static_assert(sizeof(int) == sizeof(int32_t));
enum Route : int { Masked = 0, Full = 1, Mixed = 2, Plain576 = 3 };
constexpr std::array metadata{"meta.json", "full.json", "mixed.json", "plain576.json"};

// In Ryzen AI 1.9 get_meta() is unavailable before init(), while init()
// releases op attributes. Use the protected compile result for the first check.
struct CheckedRuntime final : OpsFusion::FusionRuntime {
    using FusionRuntime::FusionRuntime;

    const OpsFusion::Metadata& compiled() const {
        if (compiled_meta_map_.size() != 1 || !compiled_meta_map_.begin()->second.meta)
            throw std::runtime_error("Expected one compiled DD plan");
        return *compiled_meta_map_.begin()->second.meta;
    }
};

// Keep the checked shapes for the duration of init. Verify the actual runtime
// buffer assignments with those shapes again before permitting any inference.
void verify_initialized(OpsFusion::Metadata& before, const OpsFusion::Metadata& plan) {
    if (before.op_list.size() != plan.op_list.size())
        throw std::runtime_error("Mixed plan length changed during initialization");
    for (size_t i = 0; i < plan.op_list.size(); ++i) {
        const auto& a = before.op_list[i];
        const auto& b = plan.op_list[i];
        if (a.name != b.name || a.type != b.type || a.in_args != b.in_args ||
            a.const_args != b.const_args || a.out_args != b.out_args)
            throw std::runtime_error("Mixed plan changed during initialization at " + a.name);
    }
    before.tensor_map = plan.tensor_map;
    before.fused_tensors = plan.fused_tensors;
    verify_short(before);
}

struct Session {
    const int route;
    std::vector<char> image;
    OpsFusion::Metadata meta;
    OpsFusion::DDConfig config;
    std::unique_ptr<CheckedRuntime> runtime;
    std::vector<Tensor> inputs, outputs;
    int32_t length[4]{};

    void bind(const OpsFusion::Metadata& graph, const std::string& kind, std::vector<Tensor>& tensors) {
        const auto& bo = graph.fused_tensors.at(kind);
        const auto& names = bo.packed_tensors;
        const bool mask = kind == "in" && (route == Mixed || route == Masked);
        const size_t rows = route == Plain576 || (route == Mixed && kind == "out") ? 576 : 1024;
        if (names.size() != (mask ? 2 : 1))
            throw std::runtime_error("Invalid number of graph inputs or outputs");
        tensors.clear();
        for (auto& name : names) {
            const auto& desc = graph.tensor_map.at(name);
            if (desc.parent_name != kind || desc.arg_idx != bo.arg_idx ||
                desc.offset > bo.size || desc.size_in_bytes > bo.size - desc.offset)
                throw std::runtime_error("Graph tensor outside its buffer");
            const bool valid = !tensors.empty();
            if (valid) {
                if (name != "valid" || desc.size_in_bytes != sizeof(length) || desc.dtype != "int32" ||
                    desc.shape != std::vector<size_t>{4} || desc.offset < rows * 1024 * sizeof(uint16_t))
                    throw std::runtime_error("Invalid sequence length input");
            } else if (name != (kind == "in" ? "x" : "y") || desc.offset != 0 ||
                       desc.size_in_bytes != rows * 1024 * sizeof(uint16_t) || desc.dtype != "bfloat16" ||
                       desc.shape != std::vector<size_t>{1,rows,1024}) {
                throw std::runtime_error("Unexpected BF16 tensor layout");
            }
            tensors.push_back({valid ? length : nullptr, desc.shape, desc.dtype});
        }
    }

    Session(const char *folder, int kind)
        : route(kind), image(XclbinContainer::getInstance().get_xclbin_content(image_id)),
          meta(OpsFusion::load_meta_json((std::filesystem::path(folder) / metadata.at(kind)).string())) {
        if (image.empty()) throw std::runtime_error("AMD STX image unavailable");
        bind(meta, "in", inputs);
        bind(meta, "out", outputs);
        config.enable_preemption = false;
        config.xclbin_content = &image;
        config.cache_dir = folder;
        // These plans have identical packed weights. Each worker owns only one model.
        config.en_lazy_constbo = true;
        config.constbo_sharing_key = std::string(folder) + "/" + image_id;
        runtime = std::make_unique<CheckedRuntime>(image_id, image);
        runtime->compile(meta, "", config);
        OpsFusion::Metadata checked;
        if (route == Mixed) {
            const auto& compiled = runtime->compiled();
            verify_short(compiled);
            checked.op_list = compiled.op_list;
        }
        runtime->init(meta, "", config);
        const auto& plan = runtime->get_meta();
        if (route == Mixed) verify_initialized(checked, plan);
        bind(plan, "in", inputs);
        bind(plan, "out", outputs);
        if (plan.partitions.empty() || meta.op_list.size() != 24 * 11)
            throw std::runtime_error("Expected a complete 24-layer BGE-M3 encoder");
        for (auto& part : plan.partitions) {
            if (part.is_cpu) throw std::runtime_error("Unexpected CPU partition");
        }
        std::fprintf(stderr, "Dynamic Dispatch %s: %zu ops, %zu NPU partitions, mask=%d\n",
                     metadata.at(kind), meta.op_list.size(), plan.partitions.size(), int(inputs.size() == 2));
    }
};
}

extern "C" Session* rw_open(const char* root, int kind, int* mask) noexcept {
    try {
        if (!root || !mask || kind < Masked || kind > Plain576)
            throw std::runtime_error("Invalid XDNA plan request");
        auto s = std::make_unique<Session>(root, kind);
        *mask = int(s->inputs.size() == 2);
        return s.release();
    } catch (const std::exception& e) { std::fprintf(stderr, "DD init: %s\n", e.what()); }
    catch (...) { std::fprintf(stderr, "Unknown DD init error\n"); }
    return nullptr;
}

extern "C" int rw_run(Session* s, int valid, uint16_t* input, uint16_t* output) noexcept {
    try {
        // valid is the inclusive last key index, including BOS and EOS.
        // RWD1 uses Masked for every length below 1024, including short inputs.
        if (!s || !input || !output || !(
                (s->route == Mixed && valid >= 1 && valid <= 574) ||
                (s->route == Plain576 && valid == 575) ||
                (s->route == Masked && valid >= 1 && valid <= 1022) ||
                (s->route == Full && valid == 1023)))
            throw std::runtime_error("Wrong sequence length for selected plan");
        s->length[0] = valid;
        s->inputs[0].data = input;
        s->outputs[0].data = output;
        s->runtime->execute(s->inputs, s->outputs);
        return s->route;
    } catch (const std::exception& e) { std::fprintf(stderr, "DD run: %s\n", e.what()); }
    catch (...) { std::fprintf(stderr, "Unknown DD execution error\n"); }
    return -1;
}

extern "C" void rw_close(Session* s) noexcept { delete s; }
