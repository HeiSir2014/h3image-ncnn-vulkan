// SPDX-License-Identifier: Apache-2.0
#include "latent_upscaler.h"
#include "h3_config.h"

#include <gpu.h>
#include <net.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

namespace h3image
{
namespace
{
ncnn::Mat resize_spatial_3d(const ncnn::Mat& src, int dst_w, int dst_h)
{
    if (src.empty() || (src.w == dst_w && src.h == dst_h))
        return src.clone();
    ncnn::Mat dst(dst_w, dst_h, src.c);
    if (dst.empty())
        return {};
    const float scale_x = (float)src.w / (float)dst_w;
    const float scale_y = (float)src.h / (float)dst_h;
    for (int c = 0; c < src.c; c++)
    {
        const float* sp = src.channel(c);
        float* dp = dst.channel(c);
        for (int y = 0; y < dst_h; y++)
        {
            const float sy = std::clamp((y + 0.5f) * scale_y - 0.5f, 0.f, (float)(src.h - 1));
            const int y0 = (int)std::floor(sy);
            const int y1 = std::min(y0 + 1, src.h - 1);
            const float wy = sy - (float)y0;
            const float* row0 = sp + (size_t)y0 * src.w;
            const float* row1 = sp + (size_t)y1 * src.w;
            float* drow = dp + (size_t)y * dst_w;
            for (int x = 0; x < dst_w; x++)
            {
                const float sx = std::clamp((x + 0.5f) * scale_x - 0.5f, 0.f, (float)(src.w - 1));
                const int x0 = (int)std::floor(sx);
                const int x1 = std::min(x0 + 1, src.w - 1);
                const float wx = sx - (float)x0;
                const float v0 = row0[x0] + wx * (row0[x1] - row0[x0]);
                const float v1 = row1[x0] + wx * (row1[x1] - row1[x0]);
                drow[x] = v0 + wy * (v1 - v0);
            }
        }
    }
    return dst;
}

bool run_stage(std::string& error, const ncnn::VulkanDevice* device, const std::string& base_path,
    const ncnn::Mat& input, float scale_val, ncnn::Mat& output)
{
    const bool use_gpu = (device != nullptr);

    ncnn::Net net;
#if NCNN_VULKAN
    if (use_gpu)
        net.set_vulkan_device(device);
    net.opt.use_vulkan_compute = use_gpu;
    const bool fp16 = use_gpu && device->info.support_fp16_storage() && device->info.support_fp16_packed();
    const bool bf16 = use_gpu && !fp16 && device->info.support_bf16_storage();
    net.opt.use_fp16_packed = fp16;
    net.opt.use_fp16_storage = fp16;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = bf16;
    net.opt.use_bf16_storage = bf16;
    net.opt.use_cooperative_matrix = fp16;
    net.opt.use_winograd_convolution = false;
#endif

    const std::string param_path = base_path + ".ncnn.param";
    const std::string bin_path = base_path + ".ncnn.bin";
    if (net.load_param(param_path.c_str()) != 0 || net.load_model(bin_path.c_str()) != 0)
    {
        error = "failed to load 2D latent upscaler model: " + base_path;
        return false;
    }

    ncnn::Mat scale_in(1);
    scale_in[0] = scale_val - 1.f;

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", input) != 0 || ex.input("scale_in", scale_in) != 0)
    {
        error = "latent upscaler input failed: " + base_path;
        return false;
    }
    if (ex.extract("out0", output) != 0)
    {
        error = "latent upscaler inference failed: " + base_path;
        return false;
    }
    return !output.empty();
}
} // namespace

ncnn::Mat upscale_image_latent_3d(std::string& error, const ncnn::VulkanDevice* device,
    const std::string& upscaler_dir, const ncnn::Mat& latent, int target_w, int target_h)
{
    if (latent.empty() || latent.dims != 3 || latent.c != kLatentChannels)
    {
        error = "invalid image latent for 2D/3D upscaler";
        return {};
    }
    if (latent.w == target_w && latent.h == target_h)
        return latent.clone();

    const auto t0 = std::chrono::steady_clock::now();
    const float effective_scale = 0.5f * ((float)target_w / (float)latent.w + (float)target_h / (float)latent.h);

    // Apply the second normalization expected by the MiniMax H3 latent upscaler.
    ncnn::Mat norm_in(latent.w, latent.h, kLatentChannels);
    if (norm_in.empty())
    {
        error = "cannot allocate normalized image latent for upscaler";
        return {};
    }
    const size_t hw_in = (size_t)latent.w * latent.h;
    for (int c = 0; c < kLatentChannels; c++)
    {
        const float* src = latent.channel(c);
        float* dst = norm_in.channel(c);
        const float mean = kLatentMean[c];
        const float inv_std = 1.f / kLatentStd[c];
        for (size_t i = 0; i < hw_in; i++)
            dst[i] = (src[i] - mean) * inv_std;
    }

    ncnn::Mat mid, out3d;
    if (!run_stage(error, device, upscaler_dir + "/upscaler_in_2d", norm_in, effective_scale, mid))
        return {};
    norm_in.release();

    ncnn::Mat mid_up = resize_spatial_3d(mid, target_w, target_h);
    mid.release();
    if (mid_up.empty())
    {
        error = "failed to spatially interpolate upscaler features";
        return {};
    }
    if (!run_stage(error, device, upscaler_dir + "/upscaler_out_2d", mid_up, effective_scale, out3d))
        return {};
    mid_up.release();

    const size_t hw_out = (size_t)target_w * target_h;
    for (int c = 0; c < kLatentChannels; c++)
    {
        float* dst = out3d.channel(c);
        const float mean = kLatentMean[c];
        const float std = kLatentStd[c];
        for (size_t i = 0; i < hw_out; i++)
            dst[i] = dst[i] * std + mean;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "image latent upscaler 2D(T=1): %dx%d -> %dx%d (scale=%.3f) done in %.2f s\n",
        latent.w, latent.h, target_w, target_h, effective_scale, sec);
    return out3d;
}
} // namespace h3image
