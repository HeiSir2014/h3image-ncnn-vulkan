// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>

#include <string>

namespace ncnn
{
class VulkanDevice;
}

namespace h3image
{
// Upscale a normalized 3D image latent Mat(w, h, 24) to (target_w, target_h, 24)
// using the converted MiniMax H3 3D Latent Upscaler (upscaler_in / upscaler_out) at T=1.
ncnn::Mat upscale_image_latent_3d(std::string& error, const ncnn::VulkanDevice* device,
    const std::string& upscaler_dir, const ncnn::Mat& latent, int target_w, int target_h);
} // namespace h3image
