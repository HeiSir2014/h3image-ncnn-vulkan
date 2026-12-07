// C ABI implementation for h3image-ncnn-vulkan (wire-compatible with qi_*).
// Built with NCNN_DISABLE_EXCEPTION=ON (no C++ exceptions).

#define H3IMAGE_C_API_EXPORTS
#include "c_api.h"
#include "filesystem_utils.h"
#include "image_io.h"
#include "pipeline.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#include <windows.h>
#endif

namespace
{

std::mutex g_log_mutex;
qi_log_cb g_log_cb = nullptr;
void* g_log_user_data = nullptr;

void emit_log(int32_t level, const char* tag, const std::string& msg)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log_cb)
        g_log_cb(level, tag, msg.c_str(), g_log_user_data);
}

void write_err(char* buf, size_t buf_size, const std::string& msg)
{
    if (!buf || buf_size == 0)
        return;
    std::snprintf(buf, buf_size, "%s", msg.c_str());
}

char* dup_cstr(const std::string& s)
{
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out)
        return nullptr;
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

std::string sanitize_ext(const char* fmt)
{
    if (!fmt || !fmt[0])
        return ".png";
    std::string f(fmt);
    for (char& c : f)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    if (f == "jpg" || f == "jpeg")
        return ".jpg";
    if (f == "webp")
        return ".webp";
    return ".png";
}

std::string sniff_image_ext(const uint8_t* data, size_t size)
{
    if (size >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47)
        return ".png";
    if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        return ".jpg";
    if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
        return ".webp";
    return ".png";
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return false;
    const auto end = in.tellg();
    if (end <= 0)
        return false;
    out.resize(static_cast<size_t>(end));
    in.seekg(0);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), end));
}

bool write_file_bytes(const std::string& path, const uint8_t* data, size_t size)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out)
        return false;
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(out);
}

#if defined(_WIN32)
// Run deep H3 graph planning/generation on a thread with 16 MiB stack so host processes
// with Windows' default 1 MiB stack (like bun.exe / node.exe) never stack-overflow.
template <typename Fn>
void run_with_large_stack(Fn&& fn)
{
    struct Thunk
    {
        Fn* fn;
        static unsigned __stdcall entry(void* arg)
        {
            (*static_cast<Thunk*>(arg)->fn)();
            return 0;
        }
    };
    Thunk thunk { &fn };
    uintptr_t h = _beginthreadex(nullptr, 16u * 1024u * 1024u, &Thunk::entry, &thunk, 0, nullptr);
    if (h)
    {
        WaitForSingleObject(reinterpret_cast<HANDLE>(h), INFINITE);
        CloseHandle(reinterpret_cast<HANDLE>(h));
    }
    else
    {
        fn();
    }
}
#else
template <typename Fn>
void run_with_large_stack(Fn&& fn)
{
    fn();
}
#endif

std::atomic<uint64_t> g_req_counter { 1 };

} // namespace

struct qi_engine
{
    std::mutex mutex;
    std::string model_dir;
    h3image::RuntimeConfig runtime_cfg;
    std::unique_ptr<h3image::GpuInstance> gpu_instance;
    std::unique_ptr<h3image::H3ImagePipeline> pipeline;
    bool loaded = false;
    std::atomic<bool> cancel_requested { false };
};

extern "C" {

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_cb = cb;
    g_log_user_data = user_data;
}

QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* config, char* err_buf, size_t err_buf_size)
{
    if (!config || !config->model_dir || !config->model_dir[0])
    {
        write_err(err_buf, err_buf_size, "model_dir is required");
        return nullptr;
    }

    auto* engine = new (std::nothrow) qi_engine();
    if (!engine)
    {
        write_err(err_buf, err_buf_size, "out of memory creating h3image engine");
        return nullptr;
    }

    engine->model_dir = config->model_dir;
    engine->runtime_cfg.gpu = (config->gpu_id == 233) ? 0 : config->gpu_id;
    engine->runtime_cfg.threads = config->num_threads > 0 ? config->num_threads : 4;
    engine->runtime_cfg.steps = 6;
    engine->runtime_cfg.fixed_modulations = true;
    engine->runtime_cfg.prefix_cache = true;
    int rough_mode = 2;
    if (const char* env_rm = std::getenv("H3IMAGE_ROUGH_MODE"))
    {
        const int parsed = std::atoi(env_rm);
        if (parsed >= 0 && parsed <= 3)
            rough_mode = parsed;
    }
    engine->runtime_cfg.rough_mode = rough_mode;

    std::string gpu_err;
    engine->gpu_instance = std::make_unique<h3image::GpuInstance>(gpu_err, engine->runtime_cfg.gpu >= 0);
    if (!gpu_err.empty())
    {
        write_err(err_buf, err_buf_size, gpu_err);
        delete engine;
        return nullptr;
    }

    engine->pipeline = std::make_unique<h3image::H3ImagePipeline>();
    std::string load_err;
    bool ok = false;
    run_with_large_stack([&]() {
        ok = engine->pipeline->load(engine->model_dir, engine->runtime_cfg, &load_err);
    });
    if (!ok)
    {
        write_err(err_buf, err_buf_size, load_err.empty() ? "failed to load h3image models" : load_err);
        delete engine;
        return nullptr;
    }

    engine->loaded = true;
    emit_log(QI_LOG_INFO, "h3image", "loaded h3image engine from " + engine->model_dir);
    return engine;
}

QI_API void qi_engine_destroy(qi_engine_t* engine)
{
    if (!engine)
        return;
    {
        std::lock_guard<std::mutex> lock(engine->mutex);
        engine->pipeline.reset();
        engine->gpu_instance.reset();
        engine->loaded = false;
    }
    delete engine;
}

QI_API void qi_engine_unload(qi_engine_t* engine)
{
    if (!engine)
        return;
    std::lock_guard<std::mutex> lock(engine->mutex);
    engine->pipeline.reset();
    engine->loaded = false;
}

QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine)
{
    if (!engine)
        return 0;
    std::lock_guard<std::mutex> lock(engine->mutex);
    return engine->loaded && engine->pipeline ? 1 : 0;
}

QI_API void qi_engine_cancel(qi_engine_t* engine)
{
    if (!engine)
        return;
    engine->cancel_requested.store(true);
}

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_progress_cb progress_cb,
    void* user_data,
    qi_generate_result_t* out_result
)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    if (!engine || !request || !request->prompt || !request->prompt[0])
    {
        out_result->status_code = -1;
        out_result->error_message = dup_cstr("invalid h3image generate request");
        return -1;
    }

    std::lock_guard<std::mutex> lock(engine->mutex);
    engine->cancel_requested.store(false);

    if (!engine->loaded || !engine->pipeline)
    {
        engine->pipeline = std::make_unique<h3image::H3ImagePipeline>();
        std::string load_err;
        bool ok = false;
        run_with_large_stack([&]() {
            ok = engine->pipeline->load(engine->model_dir, engine->runtime_cfg, &load_err);
        });
        if (!ok)
        {
            out_result->status_code = -2;
            out_result->error_message = dup_cstr(load_err.empty() ? "failed to reload h3image" : load_err);
            return -2;
        }
        engine->loaded = true;
    }

    std::string tmp_err;
    const auto tmp_root = h3image::fsutil::temp_directory_path(tmp_err);
    if (!tmp_err.empty())
    {
        out_result->status_code = -3;
        out_result->error_message = dup_cstr(tmp_err);
        return -3;
    }

    const uint64_t req_id = g_req_counter.fetch_add(1);
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto work_dir = tmp_root / ("h3image-c-" + std::to_string(now_ns) + "-" + std::to_string(req_id));
    h3image::fsutil::create_directories(tmp_err, work_dir);
    if (!tmp_err.empty())
    {
        out_result->status_code = -3;
        out_result->error_message = dup_cstr(tmp_err);
        return -3;
    }

    auto cleanup_workdir = [&]() {
        std::error_code ec;
        std::filesystem::remove_all(work_dir, ec);
    };

    h3image::GenerateRequest req;
    req.prompt = request->prompt;
    req.width = request->width > 0 ? request->width : 1024;
    req.height = request->height > 0 ? request->height : 1024;
    req.width_set = request->width > 0;
    req.height_set = request->height > 0;
    req.batch = request->batch > 0 ? request->batch : 1;
    req.seed = request->seed;
    if (const char* env_scale = std::getenv("H3IMAGE_DRAFT_SCALE"))
    {
        char* end = nullptr;
        const float v = std::strtof(env_scale, &end);
        if (end && end != env_scale && v > 0.f && v < 1.f)
            req.draft_scale = v;
    }
    if (const char* env_steps = std::getenv("H3IMAGE_DRAFT_STEPS"))
    {
        const int v = std::atoi(env_steps);
        if (v > 0)
            req.draft_steps = v;
    }
    if (const char* env_up = std::getenv("H3IMAGE_LATENT_UPSCALER"))
    {
        if (env_up[0])
            req.latent_upscaler = env_up;
    }

    const std::string ext = sanitize_ext(request->output_format);
    req.output_image = (work_dir / ("out" + ext)).string();

    if (request->ref_images && request->ref_image_count > 0)
    {
        for (int32_t i = 0; i < request->ref_image_count; i++)
        {
            if (request->ref_images[i] && request->ref_images[i][0])
                req.reference_images.emplace_back(request->ref_images[i]);
        }
    }
    if (request->ref_image_buffers && request->ref_image_buffer_count > 0)
    {
        for (int32_t i = 0; i < request->ref_image_buffer_count; i++)
        {
            const auto& bv = request->ref_image_buffers[i];
            if (!bv.data || bv.size == 0)
                continue;
            const std::string ref_ext = sniff_image_ext(bv.data, bv.size);
            const std::string ref_path = (work_dir / ("ref_" + std::to_string(i) + ref_ext)).string();
            if (!write_file_bytes(ref_path, bv.data, bv.size))
            {
                cleanup_workdir();
                out_result->status_code = -4;
                out_result->error_message = dup_cstr("failed to write temporary reference image");
                return -4;
            }
            req.reference_images.push_back(ref_path);
        }
    }

    if (progress_cb)
        progress_cb(0, engine->runtime_cfg.steps, user_data);

    h3image::GenerateTimings timings;
    bool ok = false;
    run_with_large_stack([&]() {
        ok = engine->pipeline->generate(req, &timings);
    });

    if (!ok && engine->runtime_cfg.rough_mode > 0)
    {
        emit_log(QI_LOG_WARN, "h3image", "rough_mode=" + std::to_string(engine->runtime_cfg.rough_mode) + " exceeded live tensor capacity; retrying with rough_mode=0 (CoopMat SDPA still active)");
        h3image::RuntimeConfig fallback_cfg = engine->runtime_cfg;
        fallback_cfg.rough_mode = 0;
        engine->pipeline = std::make_unique<h3image::H3ImagePipeline>();
        std::string reload_err;
        bool reloaded = false;
        run_with_large_stack([&]() {
            reloaded = engine->pipeline->load(engine->model_dir, fallback_cfg, &reload_err);
        });
        if (reloaded)
        {
            engine->runtime_cfg = fallback_cfg;
            run_with_large_stack([&]() {
                ok = engine->pipeline->generate(req, &timings);
            });
        }
    }

    if (!ok)
    {
        cleanup_workdir();
        out_result->status_code = -5;
        out_result->error_message = dup_cstr("h3image generation failed");
        return -5;
    }

    if (progress_cb)
        progress_cb(engine->runtime_cfg.steps, engine->runtime_cfg.steps, user_data);

    char timing_buf[256];
    std::snprintf(
        timing_buf,
        sizeof(timing_buf),
        "done size=%dx%d refs=%d rough=%d te=%.1fs vae_enc=%.1fs dit=%.1fs vae_dec=%.1fs total=%.1fs",
        req.width,
        req.height,
        static_cast<int>(req.reference_images.size()),
        engine->runtime_cfg.rough_mode,
        timings.text_encoder_ms / 1000.0,
        timings.vae_encoder_ms / 1000.0,
        timings.transformer_ms / 1000.0,
        timings.vae_decoder_ms / 1000.0,
        timings.total_ms / 1000.0
    );
    emit_log(QI_LOG_INFO, "h3image", timing_buf);

    auto* items = static_cast<qi_image_item_t*>(std::calloc(static_cast<size_t>(req.batch), sizeof(qi_image_item_t)));
    if (!items)
    {
        cleanup_workdir();
        out_result->status_code = -6;
        out_result->error_message = dup_cstr("out of memory allocating image results");
        return -6;
    }

    int32_t produced = 0;
    for (int32_t b = 0; b < req.batch; b++)
    {
        const std::string out_path = h3image::make_batch_output_path(req.output_image, b, req.batch);
        std::vector<uint8_t> bytes;
        if (!read_file_bytes(out_path, bytes))
        {
            for (int32_t k = 0; k < produced; k++)
                std::free(items[k].data);
            std::free(items);
            cleanup_workdir();
            out_result->status_code = -7;
            out_result->error_message = dup_cstr("failed to read generated image: " + out_path);
            return -7;
        }
        int img_w = req.width, img_h = req.height;
        h3image::image_size(out_path, img_w, img_h);

        uint8_t* raw = static_cast<uint8_t*>(std::malloc(bytes.size()));
        if (!raw)
        {
            for (int32_t k = 0; k < produced; k++)
                std::free(items[k].data);
            std::free(items);
            cleanup_workdir();
            out_result->status_code = -6;
            out_result->error_message = dup_cstr("out of memory copying image bytes");
            return -6;
        }
        std::memcpy(raw, bytes.data(), bytes.size());
        items[b].data = raw;
        items[b].size = bytes.size();
        items[b].width = img_w;
        items[b].height = img_h;
        items[b].seed = req.seed + static_cast<uint64_t>(b);
        produced++;
    }

    cleanup_workdir();

    out_result->status_code = 0;
    out_result->images = items;
    out_result->image_count = produced;
    out_result->timings.vision_ms = 0.0;
    out_result->timings.text_encoder_ms = timings.text_encoder_ms;
    out_result->timings.vae_encoder_ms = timings.vae_encoder_ms;
    out_result->timings.transformer_ms = timings.transformer_ms;
    out_result->timings.vae_decoder_ms = timings.vae_decoder_ms;
    out_result->timings.total_ms = timings.total_ms;
    return 0;
}

QI_API void qi_result_free(qi_generate_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->images)
    {
        for (int32_t i = 0; i < result->image_count; i++)
            std::free(result->images[i].data);
        std::free(result->images);
        result->images = nullptr;
    }
    result->image_count = 0;
}

} // extern "C"
