// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef ENABLE_METAL

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/sink_details.h"
#include "common/common_types.h"
#include "common/file_util.h"
#include "common/logging/backend.h"
#include "common/logging/log.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/frontend/applets/default_applets.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/hle/service/service.h"
#include "core/loader/loader.h"
#include "input_common/main.h"
#include "video_core/gpu.h"
#include "video_core/pica/regs_external.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"

namespace {

class HeadlessMetalEmuWindow final : public Frontend::EmuWindow {
public:
    explicit HeadlessMetalEmuWindow(u32 width = 1600, u32 height = 1920, float scale = 2.0f) {
        window_info.type = Frontend::WindowSystemType::MacOS;
        window_info.display_connection = nullptr;
        window_info.render_surface = nullptr;
        window_info.render_surface_scale = scale;
        UpdateCurrentFramebufferLayout(width, height);
    }

    ~HeadlessMetalEmuWindow() override = default;

    void PollEvents() override {}

    std::unique_ptr<Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Frontend::GraphicsContext>();
    }
};

bool WritePPM(const std::filesystem::path& path, u32 width, u32 height,
              const std::vector<u8>& bgra_pixels, bool invert_y) {
    if (width == 0 || height == 0 ||
        bgra_pixels.size() < static_cast<std::size_t>(width) * height * 4u) {
        return false;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    std::vector<u8> row_rgb(static_cast<std::size_t>(width) * 3u);
    for (u32 y = 0; y < height; ++y) {
        const u32 src_y = invert_y ? (height - 1u - y) : y;
        const u8* src = bgra_pixels.data() + static_cast<std::size_t>(src_y) * width * 4u;
        for (u32 x = 0; x < width; ++x) {
            row_rgb[x * 3u + 0u] = src[x * 4u + 2u];
            row_rgb[x * 3u + 1u] = src[x * 4u + 1u];
            row_rgb[x * 3u + 2u] = src[x * 4u + 0u];
        }
        out.write(reinterpret_cast<const char*>(row_rgb.data()),
                  static_cast<std::streamsize>(row_rgb.size()));
    }
    return out.good();
}

std::string EnsureTrailingSlash(const std::filesystem::path& p) {
    std::string s = p.string();
    if (!s.empty() && s.back() != '/') {
        s.push_back('/');
    }
    return s;
}

} // namespace

TEST_CASE("Headless Metal ROM benchmark harness", "[.headless]") {
    const char* rom_env = std::getenv("AZAHAR_HEADLESS_ROM");
    if (rom_env == nullptr || rom_env[0] == '\0') {
        SKIP("AZAHAR_HEADLESS_ROM is not set");
    }
    const std::string rom_path{rom_env};
    REQUIRE(FileUtil::Exists(rom_path));

    u64 target_frames = 180;
    if (const char* frames_env = std::getenv("AZAHAR_HEADLESS_FRAMES");
        frames_env != nullptr && frames_env[0] != '\0') {
        const long long parsed = std::atoll(frames_env);
        if (parsed > 0) {
            target_frames = static_cast<u64>(parsed);
        }
    }

    const bool preserve_cache = [&]() {
        const char* p = std::getenv("AZAHAR_HEADLESS_PRESERVE_CACHE");
        return p != nullptr && std::string_view{p} == "1";
    }();

    namespace fs = std::filesystem;
    fs::path out_dir;
    if (const char* out_env = std::getenv("AZAHAR_HEADLESS_OUT");
        out_env != nullptr && out_env[0] != '\0') {
        out_dir = fs::path(out_env);
    } else {
        out_dir = fs::path(fmt::format("/tmp/azahar_headless_{}", static_cast<long>(getpid())));
    }

    const fs::path temp_root =
        preserve_cache ? out_dir : fs::path(fmt::format("/tmp/azahar_headless_run_{}", getpid()));
    std::error_code ec;
    if (!preserve_cache) {
        fs::remove_all(temp_root, ec);
    }
    fs::create_directories(out_dir, ec);
    fs::create_directories(temp_root, ec);

    struct PathEntry {
        FileUtil::UserPath key;
        const char* subdir;
        std::string old_path;
    };
    std::array<PathEntry, 10> isolated_paths{{
        {FileUtil::UserPath::UserDir, "", {}},
        {FileUtil::UserPath::ShaderDir, "shaders", {}},
        {FileUtil::UserPath::LogDir, "log", {}},
        {FileUtil::UserPath::SDMCDir, "sdmc", {}},
        {FileUtil::UserPath::NANDDir, "nand", {}},
        {FileUtil::UserPath::ConfigDir, "config", {}},
        {FileUtil::UserPath::CacheDir, "cache", {}},
        {FileUtil::UserPath::StatesDir, "states", {}},
        {FileUtil::UserPath::SysDataDir, "sysdata", {}},
        {FileUtil::UserPath::CheatsDir, "cheats", {}},
    }};

    for (auto& entry : isolated_paths) {
        entry.old_path = FileUtil::GetUserPath(entry.key);
        const fs::path target_dir =
            (entry.subdir[0] == '\0') ? temp_root : (temp_root / entry.subdir);
        if (!preserve_cache &&
            (entry.key == FileUtil::UserPath::ShaderDir ||
             entry.key == FileUtil::UserPath::CacheDir ||
             entry.key == FileUtil::UserPath::LogDir)) {
            fs::remove_all(target_dir, ec);
        }
        fs::create_directories(target_dir, ec);
    }

    SCOPE_EXIT({
        for (const auto& entry : isolated_paths) {
            if (!entry.old_path.empty() && FileUtil::IsDirectory(entry.old_path)) {
                FileUtil::UpdateUserPath(entry.key, entry.old_path);
            }
        }
    });

    FileUtil::SetUserPath(EnsureTrailingSlash(temp_root));
    for (const auto& entry : isolated_paths) {
        const fs::path target_dir =
            (entry.subdir[0] == '\0') ? temp_root : (temp_root / entry.subdir);
        FileUtil::UpdateUserPath(entry.key, EnsureTrailingSlash(target_dir));
    }

    // Snapshot global settings to restore cleanly on exit
    const auto old_lle_modules = Settings::values.lle_modules;
    const auto old_battery_source = Settings::values.battery_state_source.GetValue();
    const auto old_graphics_api = Settings::values.graphics_api.GetValue();
    const auto old_output_type = Settings::values.output_type.GetValue();
    const auto old_frame_limit = Settings::values.frame_limit.GetValue();
    const auto old_use_vsync = Settings::values.use_vsync.GetValue();
    const auto old_res_factor = Settings::values.resolution_factor.GetValue();
    const auto old_async_shaders = Settings::values.async_shader_compilation.GetValue();
    const auto old_metal_async = Settings::values.metal_async_shader_compilation.GetValue();
    const auto old_disk_cache = Settings::values.use_disk_shader_cache.GetValue();
    SCOPE_EXIT({
        Settings::values.lle_modules = old_lle_modules;
        Settings::values.battery_state_source.SetValue(old_battery_source);
        Settings::values.graphics_api.SetValue(old_graphics_api);
        Settings::values.output_type.SetValue(old_output_type);
        Settings::values.frame_limit.SetValue(old_frame_limit);
        Settings::values.use_vsync.SetValue(old_use_vsync);
        Settings::values.resolution_factor.SetValue(old_res_factor);
        Settings::values.async_shader_compilation.SetValue(old_async_shaders);
        Settings::values.metal_async_shader_compilation.SetValue(old_metal_async);
        Settings::values.use_disk_shader_cache.SetValue(old_disk_cache);
    });

    for (const auto& service_module : Service::service_module_map) {
        Settings::values.lle_modules.emplace(service_module.name, false);
    }
    Settings::values.battery_state_source.SetValue(Settings::BatteryLevelSource::Fixed);
    Settings::values.graphics_api.SetValue(Settings::GraphicsAPI::Metal);
    Settings::values.output_type.SetValue(AudioCore::SinkType::Null);
    Settings::values.frame_limit.SetValue(0.0);
    Settings::values.use_vsync.SetValue(false);
    Settings::values.resolution_factor.SetValue(4);
    Settings::values.async_shader_compilation.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);

    Common::Log::Initialize();
    Common::Log::Start();

    InputCommon::Init();
    SCOPE_EXIT({ InputCommon::Shutdown(); });

    auto& system = Core::System::GetInstance();
    Frontend::RegisterDefaultApplets(system);
    system.ApplySettings();
    Settings::LogSettings();

    HeadlessMetalEmuWindow emu_window{1600, 1920, 2.0f};
    const auto load_status = system.Load(emu_window, rom_path, nullptr);
    REQUIRE(load_status == Core::System::ResultStatus::Success);

    bool system_active = true;
    SCOPE_EXIT({
        if (system_active) {
            system.Shutdown();
            system.EjectCartridge();
            system_active = false;
        }
        Common::Log::Stop();
    });

    u64 program_id = 0;
    system.GetAppLoader().ReadProgramId(program_id);
    system.GPU().ApplyPerProgramSettings(program_id);

    std::atomic_bool stop_loading{false};
    system.GPU().Renderer().Rasterizer()->LoadDefaultDiskResources(stop_loading, {});
    system.RegisterCoreLoopThreadId();

    const u32 res_scale = std::max<u32>(Settings::values.resolution_factor.GetValue(), 1u);
    const Layout::FramebufferLayout ss_layout =
        Layout::FrameLayoutFromResolutionScale(res_scale, false);
    const u32 ss_w = std::max(ss_layout.width, 1u);
    const u32 ss_h = std::max(ss_layout.height, 1u);
    std::vector<u8> ss_pixels(static_cast<std::size_t>(ss_w) * ss_h * 4u, 0);
    std::atomic<bool> screenshot_requested{false};
    std::atomic<bool> screenshot_done{false};
    bool screenshot_invert_y = false;

    const auto start_wall = std::chrono::steady_clock::now();
    constexpr auto kTimeout = std::chrono::seconds(120);
    auto& renderer = system.GPU().Renderer();
    u64 last_frame = 0;
    bool timed_out = false;

    while (true) {
        const auto run_res = system.RunLoop(true);
        if (run_res == Core::System::ResultStatus::ShutdownRequested) {
            break;
        }
        REQUIRE(run_res == Core::System::ResultStatus::Success);

        last_frame = renderer.GetCurrentFrame();
        if (!screenshot_requested.load(std::memory_order_acquire) &&
            last_frame + 1 >= target_frames) {
            screenshot_requested.store(true, std::memory_order_release);
            renderer.RequestScreenshot(
                ss_pixels.data(),
                [&screenshot_done, &screenshot_invert_y](bool invert_y) {
                    screenshot_invert_y = invert_y;
                    screenshot_done.store(true, std::memory_order_release);
                },
                ss_layout);
        }

        if (last_frame >= target_frames &&
            (screenshot_done.load(std::memory_order_acquire) || last_frame >= target_frames + 4)) {
            break;
        }

        if (std::chrono::steady_clock::now() - start_wall > kTimeout) {
            timed_out = true;
            break;
        }
    }

    const auto end_wall = std::chrono::steady_clock::now();
    const double elapsed_sec =
        std::chrono::duration<double>(end_wall - start_wall).count();
    const double avg_fps = (elapsed_sec > 0.0) ? (static_cast<double>(last_frame) / elapsed_sec) : 0.0;

    if (const auto* metal_rast = dynamic_cast<const Metal::RasterizerMetal*>(renderer.Rasterizer())) {
        const auto& pm = metal_rast->GetPerfMetrics();
        std::cout << fmt::format(
            "[headless] frames={} wall_s={:.3f} avg_fps={:.2f} timed_out={} "
            "draws_total={} hw_vs={} mesh={} mesh_gs={} cpu_fallback={} "
            "uber={} hw_bridge={} flush_region={} upload_va={}\n",
            last_frame, elapsed_sec, avg_fps, timed_out, pm.draws_total, pm.draws_hw_vs,
            pm.draws_mesh, pm.draws_mesh_gs, pm.draws_cpu_fallback, pm.draws_uber,
            pm.draws_hw_uber_bridge, pm.flush_region_calls, pm.flush_from_upload_va);
    } else {
        std::cout << fmt::format("[headless] frames={} wall_s={:.3f} avg_fps={:.2f} timed_out={}\n",
                                 last_frame, elapsed_sec, avg_fps, timed_out);
    }

    if (screenshot_done.load(std::memory_order_acquire)) {
        const fs::path ppm_path = out_dir / "screenshot.ppm";
        if (WritePPM(ppm_path, ss_w, ss_h, ss_pixels, screenshot_invert_y)) {
            std::cout << "[headless] screenshot=" << ppm_path.string() << "\n";
        }
    }

    // Shutdown before stopping logger so Metal ~RasterizerMetal/~PipelineCache/~Scheduler metrics flush cleanly.
    system.Shutdown();
    system.EjectCartridge();
    system_active = false;
    Common::Log::Stop();

    const fs::path src_log = temp_root / "log" / "azahar_log.txt";
    const fs::path dst_log = out_dir / "azahar_log.txt";
    if (fs::exists(src_log, ec) && src_log != dst_log) {
        fs::copy_file(src_log, dst_log, fs::copy_options::overwrite_existing, ec);
    }
    std::cout << "[headless] isolated_log=" << dst_log.string() << "\n";

    CHECK_FALSE(timed_out);
    CHECK(last_frame >= target_frames);
}

#endif // ENABLE_METAL
