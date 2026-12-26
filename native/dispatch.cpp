// The AMD SDK exposes OpsFusion as a C++ interface. Keep SDK objects on this side of the ABI.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <filesystem>
#include <memory>
#include <vector>
#include <op_fuser/fusion_rt.hpp>
#include <xclbin_container.hpp>

namespace {
constexpr auto image_id = "stx_SD_unified_fastpm_2x4x4";
constexpr size_t matrix_bytes = 1024 * 1024 * sizeof(uint16_t);

struct Session {
    std::vector<char> image;
    OpsFusion::Metadata meta;
    OpsFusion::DDConfig config;
    std::unique_ptr<OpsFusion::FusionRuntime> runtime;
    std::vector<Tensor> inputs, outputs;
    int32_t length[4]{};

    void bind(const std::string& kind, std::vector<Tensor>& tensors, void *matrix = nullptr) {
        const auto& names = meta.fused_tensors.at(kind).packed_tensors;
        if (names.empty() || names.size() > (kind == "in" ? 2 : 1))
            throw std::runtime_error("Invalid number of graph inputs or outputs");
        for (auto& name : names) {
            auto& desc = meta.tensor_map.at(name);
            const bool valid = !tensors.empty();
            if (valid) {
                if (name != "valid" || desc.size_in_bytes != sizeof(length) || desc.dtype != "int32")
                    throw std::runtime_error("Invalid sequence length input");
            } else if (desc.size_in_bytes != matrix_bytes || desc.dtype != "bfloat16" ||
                       desc.shape != std::vector<size_t>{1,1024,1024}) {
                throw std::runtime_error("Expected a bfloat16 tensor [1,1024,1024]");
            }
            tensors.push_back({valid ? length : matrix, desc.shape, desc.dtype});
        }
    }

    Session(const char *folder, bool full)
        : image(XclbinContainer::getInstance().get_xclbin_content(image_id)),
          meta(OpsFusion::load_meta_json((std::filesystem::path(folder) / (full ? "full.json" : "meta.json")).string())) {
        if (image.empty()) throw std::runtime_error("AMD STX image unavailable");
        bind("in", inputs);
        bind("out", outputs);
        config.enable_preemption = false;
        config.xclbin_content = &image;
        config.cache_dir = folder;
        // These plans have identical packed weights. Each worker owns only one model.
        config.en_lazy_constbo = true;
        config.constbo_sharing_key = std::string(folder) + "/" + image_id;
        runtime = std::make_unique<OpsFusion::FusionRuntime>(image_id, image);
        runtime->compile(meta, "", config);
        runtime->init(meta, "", config);
        const auto& plan = runtime->get_meta();
        if (plan.partitions.empty() || meta.op_list.size() != 24 * 11)
            throw std::runtime_error("Expected a complete 24-layer BGE-M3 encoder");
        for (auto& part : plan.partitions) {
            if (part.is_cpu) throw std::runtime_error("Unexpected CPU partition");
        }
        std::fprintf(stderr, "Dynamic Dispatch: %zu ops, %zu NPU partitions, mask=%d\n",
                     meta.op_list.size(), plan.partitions.size(), int(inputs.size() == 2));
    }
};
}

extern "C" Session* rw_open(const char* root, int full, int* mask) noexcept {
    try {
        auto s = std::make_unique<Session>(root, full != 0);
        *mask = int(s->inputs.size() == 2);
        return s.release();
    } catch (const std::exception& e) { std::fprintf(stderr, "DD init: %s\n", e.what()); }
    catch (...) { std::fprintf(stderr, "Unknown DD init error\n"); }
    return nullptr;
}

extern "C" int rw_run(Session* s, int valid, uint16_t* input, uint16_t* output) noexcept {
    try {
        s->length[0] = valid;
        s->inputs[0].data = input;
        s->outputs[0].data = output;
        s->runtime->execute(s->inputs, s->outputs);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "DD run: %s\n", e.what()); }
    catch (...) { std::fprintf(stderr, "Unknown DD execution error\n"); }
    return -1;
}

extern "C" void rw_close(Session* s) noexcept { delete s; }
