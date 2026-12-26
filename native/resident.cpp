// C ABI for the single, fixed-size AIE2P program. Rust owns each handle exclusively.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
namespace fs = std::filesystem;
constexpr size_t hidden = 1024, rows = 1024, row_bytes = hidden * sizeof(uint16_t);
constexpr size_t a_bytes = 8388608, b_bytes = 350355456, c_bytes = 35153920;
constexpr size_t instruction_bytes = 3496656;

void read_exact(const fs::path& path, void* dest, size_t length) {
    std::ifstream file(path, std::ios::binary);
    if (fs::file_size(path) != length || !file.read(static_cast<char*>(dest), length))
        throw std::runtime_error("Invalid resident file: " + path.filename().string());
}

struct Resident {
    xrt::device device;
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo a, b, c, instructions;
    xrt::run call;

    explicit Resident(const fs::path& root) {
        std::vector<uint32_t> code(instruction_bytes / sizeof(uint32_t));
        read_exact(root / "bge_1024.bin", code.data(), instruction_bytes);
        if (code[3] != instruction_bytes || (code[1] & 255) != 8)
            throw std::runtime_error("Expected the eight-column BGE transaction");
        auto image = xrt::xclbin((root / "bge_1024.xclbin").string());
        auto kernels = image.get_kernels();
        if (kernels.size() != 1 || kernels.at(0).get_name() != "MLIR_AIE")
            throw std::runtime_error("Unexpected kernel");
        auto args = kernels.at(0).get_args();
        // The XRT wrapper declares five BO slots. This transaction references bo0..bo2.
        constexpr std::array names{"opcode", "instr", "ninstr", "bo0", "bo1", "bo2", "bo3", "bo4"};
        if (args.size() != names.size()) throw std::runtime_error("Unexpected XRT argument count");
        for (size_t i = 0; i < names.size(); ++i)
            if (args.at(i).get_name() != names[i]) throw std::runtime_error("Unexpected XRT argument");

        device = xrt::device(0);
        context = xrt::hw_context(device, device.register_xclbin(image));
        kernel = xrt::kernel(context, "MLIR_AIE");
        instructions = xrt::bo(device, instruction_bytes, xrt::bo::flags::cacheable, kernel.group_id(1));
        a = xrt::bo(device, a_bytes, xrt::bo::flags::host_only, kernel.group_id(3));
        b = xrt::bo(device, b_bytes, xrt::bo::flags::host_only, kernel.group_id(4));
        c = xrt::bo(device, c_bytes, xrt::bo::flags::host_only, kernel.group_id(5));
        std::memcpy(instructions.map<void*>(), code.data(), instruction_bytes);
        std::memset(a.map<void*>(), 0, a_bytes);
        read_exact(root / "blocks.bin", b.map<void*>(), b_bytes);
        read_exact(root / "params.bin", c.map<void*>(), c_bytes);
        for (auto* bo : {&instructions, &a, &b, &c}) bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);

        call = xrt::run(kernel);
        call.set_arg(0, uint64_t{3});
        call.set_arg(1, instructions);
        call.set_arg(2, static_cast<uint32_t>(code.size()));
        call.set_arg(3, a);
        call.set_arg(4, b);
        call.set_arg(5, c);
    }

    void execute(int last, const uint16_t* input, uint16_t* output) {
        // AIE consumes 32 keys per block and masks the partial final block.
        c.map<int32_t*>()[15] = last + 1;
        c.sync(XCL_BO_SYNC_BO_TO_DEVICE, 64, 0);
        // Each row is [residual | projection]. Clear the latter before the first block.
        auto* x = a.map<uint16_t*>();
        for (size_t row = 0; row < rows; ++row) {
            std::memcpy(x + 2 * hidden * row, input + hidden * row, row_bytes);
            std::memset(x + 2 * hidden * row + hidden, 0, row_bytes);
        }
        a.sync(XCL_BO_SYNC_BO_TO_DEVICE, rows * 2 * row_bytes, 0);
        call.start();
        const auto status = call.wait(std::chrono::milliseconds(5000));
        if (status != ERT_CMD_STATE_COMPLETED) {
            if (status == ERT_CMD_STATE_TIMEOUT) call.abort();
            throw std::runtime_error("XRT status " + std::to_string(int(status)));
        }
        // The last post-residual LayerNorm writes the first CLS row back into A.
        a.sync(XCL_BO_SYNC_BO_FROM_DEVICE, row_bytes, 0);
        std::memcpy(output, x, row_bytes);
    }
};
}

extern "C" Resident* rw_resident_open(const char* root) noexcept {
    try {
        return new Resident(root);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Resident init: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "Unknown resident init error\n");
    }
    return nullptr;
}

extern "C" int rw_resident_run(Resident* session, int last, uint16_t* input, uint16_t* output) noexcept {
    if (last < 576 || last > 1023 || !session || !input || !output) return -1;
    try {
        session->execute(last, input, output);
        return last == 1023 ? 1 : 4; // Full or ResidentMasked
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Resident run: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "Unknown resident execution error\n");
    }
    return -1;
}

extern "C" void rw_resident_close(Resident* session) noexcept { delete session; }
