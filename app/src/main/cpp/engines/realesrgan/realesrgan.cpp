// HDify Real-ESRGAN engine implementation
#include "realesrgan.h"
#include "tile_planner.h"
#include "../../log/native_log.h"
#include "../../log/breadcrumbs.h"

#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

#include <ncnn/cpu.h>

#if NCNN_VULKAN
#include <ncnn/command.h>
#endif

// SPIR-V shader sources embedded from GLSL compute shaders
#include "realesrgan_preproc.comp.hex.h"
#include "realesrgan_postproc.comp.hex.h"
#include "realesrgan_preproc_tta.comp.hex.h"
#include "realesrgan_postproc_tta.comp.hex.h"

RealESRGAN::RealESRGAN(int _gpuid, bool _tta_mode, int num_threads)
    : scale(4),
      target_scale(4),
      tilesize(0),
      prepadding(10),
      use_fp16(true),
      hybrid_cpu_gpu(false),
      hybrid_cpu_threads(0),
      vkdev(nullptr),
      realesrgan_preproc(nullptr),
      realesrgan_postproc(nullptr),
      bicubic_2x(nullptr),
      bicubic_3x(nullptr),
      bicubic_4x(nullptr),
      tta_mode(_tta_mode),
      gpuid(_gpuid),
      cpu_net_loaded(false),
      bicubic_cpu(nullptr),
      cancel_flag(nullptr),
      progress_callback(nullptr)
{
    net.opt.use_vulkan_compute = (gpuid >= 0);
    net.opt.use_fp16_packed = true;
    net.opt.use_fp16_storage = true;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = false;
    net.opt.use_int8_arithmetic = false;
    net.opt.num_threads = num_threads;

#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute)
    {
        vkdev = ncnn::get_gpu_device(gpuid);
        net.set_vulkan_device(vkdev);
    }
#endif
}

RealESRGAN::~RealESRGAN()
{
    if (bicubic_cpu)
    {
        bicubic_cpu->destroy_pipeline(cpu_net.opt);
        delete bicubic_cpu;
        bicubic_cpu = nullptr;
    }
#if NCNN_VULKAN
    if (vkdev)
    {
        ncnn::vkDeviceWaitIdle(vkdev->vkdevice());
    }
    delete realesrgan_preproc;
    delete realesrgan_postproc;

    if (bicubic_2x)
    {
        bicubic_2x->destroy_pipeline(net.opt);
        delete bicubic_2x;
    }
    if (bicubic_3x)
    {
        bicubic_3x->destroy_pipeline(net.opt);
        delete bicubic_3x;
    }
    if (bicubic_4x)
    {
        bicubic_4x->destroy_pipeline(net.opt);
        delete bicubic_4x;
    }
#endif
}

void RealESRGAN::set_cancel_flag(const std::atomic<bool>* flag)
{
    cancel_flag = flag;
}

void RealESRGAN::set_progress_callback(std::function<void(int current, int total)> cb)
{
    progress_callback = cb;
}

bool RealESRGAN::is_canceled() const
{
    return cancel_flag && cancel_flag->load(std::memory_order_relaxed);
}

void RealESRGAN::report_progress(int current, int total) const
{
    if (progress_callback)
    {
        progress_callback(current, total);
    }
}

int RealESRGAN::load(AAssetManager* mgr, const std::string& parampath, const std::string& modelpath)
{
    if (!mgr) return -1;

    net.opt.use_vulkan_compute = vkdev ? true : false;
    net.opt.use_fp16_packed = (vkdev && use_fp16);
    net.opt.use_fp16_storage = (vkdev && use_fp16);
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = true;

    net.set_vulkan_device(vkdev);

    int r1 = net.load_param(mgr, parampath.c_str());
    int r2 = net.load_model(mgr, modelpath.c_str());

    // Memory buffer fallback if direct Android asset mmap/streaming failed
    if (r2 != 0 && mgr)
    {
        AAsset* asset = AAssetManager_open(mgr, modelpath.c_str(), AASSET_MODE_BUFFER);
        if (asset)
        {
            off_t file_len = AAsset_getLength(asset);
            if (file_len > 0)
            {
                model_bin_buf.resize(file_len);
                off_t total_read = 0;
                while (total_read < file_len)
                {
                    int n = AAsset_read(asset, model_bin_buf.data() + total_read, file_len - total_read);
                    if (n <= 0) break;
                    total_read += n;
                }
                if (total_read == file_len)
                {
                    size_t consumed = net.load_model(model_bin_buf.data());
                    if (consumed > 0)
                    {
                        r2 = 0;
                        hdify::NativeLogger::getInstance().log(hdify::LogLevel::INFO, "RealESRGAN", "",
                            "RealESRGAN::load model loaded via memory buffer (%zu bytes)", consumed);
                    }
                }
            }
            AAsset_close(asset);
        }
    }

    if (r1 != 0 || r2 != 0)
    {
        hdify::NativeLogger::getInstance().log(hdify::LogLevel::ERROR, "RealESRGAN", "",
            "Gagal load_param/load_model untuk %s (r1=%d, r2=%d)", parampath.c_str(), r1, r2);
        return -1;
    }

    // Determine native scale from model path name
    if (modelpath.find("-x2") != std::string::npos) scale = 2;
    else if (modelpath.find("-x3") != std::string::npos) scale = 3;
    else scale = 4;

    int r = init_pipelines();
    if (r == 0 && hybrid_cpu_gpu && vkdev)
    {
        // Hybrid is best-effort: a CPU-net failure must not fail the load,
        // process() simply stays on the pure-GPU path.
        if (load_cpu_net(mgr, parampath, modelpath) != 0)
        {
            hdify::NativeLogger::getInstance().log(hdify::LogLevel::WARN, "RealESRGAN", "",
                "hybrid CPU+GPU: CPU net load failed, falling back to pure GPU");
        }
    }
    return r;
}

int RealESRGAN::load(const std::string& parampath, const std::string& modelpath)
{
    net.opt.use_vulkan_compute = vkdev ? true : false;
    net.opt.use_fp16_packed = (vkdev && use_fp16);
    net.opt.use_fp16_storage = (vkdev && use_fp16);
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = true;

    net.set_vulkan_device(vkdev);

    if (net.load_param(parampath.c_str()) != 0) return -1;
    if (net.load_model(modelpath.c_str()) != 0) return -2;

    if (modelpath.find("-x2") != std::string::npos) scale = 2;
    else if (modelpath.find("-x3") != std::string::npos) scale = 3;
    else scale = 4;

    int r = init_pipelines();
    if (r == 0 && hybrid_cpu_gpu && vkdev)
    {
        if (load_cpu_net(parampath, modelpath) != 0)
        {
            hdify::NativeLogger::getInstance().log(hdify::LogLevel::WARN, "RealESRGAN", "",
                "hybrid CPU+GPU: CPU net load failed, falling back to pure GPU");
        }
    }
    return r;
}

void RealESRGAN::configure_cpu_net()
{
    int threads = hybrid_cpu_threads;
    if (threads <= 0)
    {
        threads = ncnn::get_big_cpu_count();
        if (threads <= 0) threads = ncnn::get_cpu_count() / 2;
        // Cap so the CPU net does not starve the GPU submission thread / UI.
        threads = std::clamp(threads, 1, 4);
    }
    cpu_net.opt.use_vulkan_compute = false;
    cpu_net.opt.use_fp16_packed = false;
    cpu_net.opt.use_fp16_storage = false;
    cpu_net.opt.use_fp16_arithmetic = false;
    cpu_net.opt.use_bf16_storage = false;
    cpu_net.opt.use_int8_storage = false;
    cpu_net.opt.use_int8_arithmetic = false;
    cpu_net.opt.num_threads = threads;
}

int RealESRGAN::load_cpu_net(AAssetManager* mgr, const std::string& parampath, const std::string& modelpath)
{
    configure_cpu_net();
    cpu_net_loaded = false;
    if (bicubic_cpu)
    {
        bicubic_cpu->destroy_pipeline(cpu_net.opt);
        delete bicubic_cpu;
        bicubic_cpu = nullptr;
    }
    cpu_net.clear();

    int r1 = cpu_net.load_param(mgr, parampath.c_str());
    int r2 = (r1 == 0) ? cpu_net.load_model(mgr, modelpath.c_str()) : -1;

    // Same memory-buffer fallback as the GPU net load.
    if (r1 == 0 && r2 != 0 && mgr)
    {
        AAsset* asset = AAssetManager_open(mgr, modelpath.c_str(), AASSET_MODE_BUFFER);
        if (asset)
        {
            off_t file_len = AAsset_getLength(asset);
            if (file_len > 0)
            {
                cpu_model_bin_buf.resize(file_len);
                off_t total_read = 0;
                while (total_read < file_len)
                {
                    int n = AAsset_read(asset, cpu_model_bin_buf.data() + total_read, file_len - total_read);
                    if (n <= 0) break;
                    total_read += n;
                }
                if (total_read == file_len && cpu_net.load_model(cpu_model_bin_buf.data()) > 0)
                {
                    r2 = 0;
                }
            }
            AAsset_close(asset);
        }
    }
    if (r1 != 0 || r2 != 0) return -1;

    // Alpha bicubic on CPU: same Interp layer/config as the GPU alpha path.
    bicubic_cpu = ncnn::create_layer("Interp");
    if (bicubic_cpu)
    {
        ncnn::ParamDict pd;
        pd.set(0, 3); pd.set(1, (float)scale); pd.set(2, (float)scale);
        bicubic_cpu->load_param(pd);
        bicubic_cpu->create_pipeline(cpu_net.opt);
    }

    cpu_net_loaded = true;
    hdify::NativeLogger::getInstance().log(hdify::LogLevel::INFO, "RealESRGAN", "",
        "hybrid CPU+GPU: CPU net ready (threads=%d, scale=%d)", cpu_net.opt.num_threads, scale);
    return 0;
}

int RealESRGAN::load_cpu_net(const std::string& parampath, const std::string& modelpath)
{
    configure_cpu_net();
    cpu_net_loaded = false;
    if (bicubic_cpu)
    {
        bicubic_cpu->destroy_pipeline(cpu_net.opt);
        delete bicubic_cpu;
        bicubic_cpu = nullptr;
    }
    cpu_net.clear();
    if (cpu_net.load_param(parampath.c_str()) != 0) return -1;
    if (cpu_net.load_model(modelpath.c_str()) != 0) return -2;

    bicubic_cpu = ncnn::create_layer("Interp");
    if (bicubic_cpu)
    {
        ncnn::ParamDict pd;
        pd.set(0, 3); pd.set(1, (float)scale); pd.set(2, (float)scale);
        bicubic_cpu->load_param(pd);
        bicubic_cpu->create_pipeline(cpu_net.opt);
    }
    cpu_net_loaded = true;
    return 0;
}

int RealESRGAN::init_pipelines()
{
#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute && vkdev)
    {
        std::vector<ncnn::vk_specialization_type> specializations(1);
        specializations[0].i = 0; // bgr = 0 (Android RGBA standard)

        std::vector<uint32_t> spirv_preproc;
        if (tta_mode)
            ncnn::compile_spirv_module(realesrgan_preproc_tta_comp_data, sizeof(realesrgan_preproc_tta_comp_data), net.opt, spirv_preproc);
        else
            ncnn::compile_spirv_module(realesrgan_preproc_comp_data, sizeof(realesrgan_preproc_comp_data), net.opt, spirv_preproc);

        realesrgan_preproc = new ncnn::Pipeline(vkdev);
        realesrgan_preproc->set_optimal_local_size_xyz(8, 8, 3);
        realesrgan_preproc->create(spirv_preproc.data(), spirv_preproc.size() * 4, specializations);

        std::vector<uint32_t> spirv_postproc;
        if (tta_mode)
            ncnn::compile_spirv_module(realesrgan_postproc_tta_comp_data, sizeof(realesrgan_postproc_tta_comp_data), net.opt, spirv_postproc);
        else
            ncnn::compile_spirv_module(realesrgan_postproc_comp_data, sizeof(realesrgan_postproc_comp_data), net.opt, spirv_postproc);

        realesrgan_postproc = new ncnn::Pipeline(vkdev);
        realesrgan_postproc->set_optimal_local_size_xyz(8, 8, 3);
        realesrgan_postproc->create(spirv_postproc.data(), spirv_postproc.size() * 4, specializations);

        // Alpha channel bicubic layers
        auto* mutable_vkdev = const_cast<ncnn::VulkanDevice*>(vkdev);

        bicubic_2x = ncnn::create_layer("Interp");
        bicubic_2x->vkdev = mutable_vkdev;
        ncnn::ParamDict pd2;
        pd2.set(0, 3); pd2.set(1, 2.f); pd2.set(2, 2.f);
        bicubic_2x->load_param(pd2);
        bicubic_2x->create_pipeline(net.opt);

        bicubic_3x = ncnn::create_layer("Interp");
        bicubic_3x->vkdev = mutable_vkdev;
        ncnn::ParamDict pd3;
        pd3.set(0, 3); pd3.set(1, 3.f); pd3.set(2, 3.f);
        bicubic_3x->load_param(pd3);
        bicubic_3x->create_pipeline(net.opt);

        bicubic_4x = ncnn::create_layer("Interp");
        bicubic_4x->vkdev = mutable_vkdev;
        ncnn::ParamDict pd4;
        pd4.set(0, 3); pd4.set(1, 4.f); pd4.set(2, 4.f);
        bicubic_4x->load_param(pd4);
        bicubic_4x->create_pipeline(net.opt);
    }
#endif
    return 0;
}

static bool downscale_box(const unsigned char* src, int sw, int sh, unsigned char* dst, int dw, int dh, int channels, const std::atomic<bool>* cancel_flag)
{
    if (sw == dw && sh == dh)
    {
        memcpy(dst, src, (size_t)dw * dh * channels);
        return true;
    }

    // High-precision area-weighted downscaling to preserve all AI neural details
    float x_ratio = (float)sw / (float)dw;
    float y_ratio = (float)sh / (float)dh;

    for (int dy = 0; dy < dh; dy++)
    {
        if (cancel_flag && (dy & 15) == 0 && cancel_flag->load(std::memory_order_relaxed))
        {
            return false;
        }

        float sy_start = dy * y_ratio;
        float sy_end = (dy + 1) * y_ratio;
        int y0 = (int)sy_start;
        int y1 = std::min((int)std::ceil(sy_end), sh);

        for (int dx = 0; dx < dw; dx++)
        {
            float sx_start = dx * x_ratio;
            float sx_end = (dx + 1) * x_ratio;
            int x0 = (int)sx_start;
            int x1 = std::min((int)std::ceil(sx_end), sw);

            float total_weight = 0.f;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};

            for (int sy = y0; sy < y1; sy++)
            {
                float y_weight = 1.f;
                if (sy < sy_start) y_weight -= (sy_start - sy);
                if (sy + 1 > sy_end) y_weight -= (sy + 1 - sy_end);
                y_weight = std::max(0.f, y_weight);

                const unsigned char* src_row = src + (sy * sw) * channels;
                for (int sx = x0; sx < x1; sx++)
                {
                    float x_weight = 1.f;
                    if (sx < sx_start) x_weight -= (sx_start - sx);
                    if (sx + 1 > sx_end) x_weight -= (sx + 1 - sx_end);
                    x_weight = std::max(0.f, x_weight);

                    float w_pixel = x_weight * y_weight;
                    total_weight += w_pixel;

                    const unsigned char* p = src_row + sx * channels;
                    for (int c = 0; c < channels; c++)
                    {
                        acc[c] += p[c] * w_pixel;
                    }
                }
            }

            unsigned char* out = dst + (dy * dw + dx) * channels;
            float inv_w = (total_weight > 0.0001f) ? (1.f / total_weight) : 1.f;
            for (int c = 0; c < channels; c++)
            {
                int val = (int)std::round(acc[c] * inv_w);
                out[c] = (unsigned char)std::clamp(val, 0, 255);
            }
        }
    }
    return true;
}

int RealESRGAN::process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const
{
#if NCNN_VULKAN
    if (!net.opt.use_vulkan_compute || !vkdev)
    {
        return process_cpu(inimage, outimage);
    }

    if (is_canceled()) return -2;

    const unsigned char* pixeldata = (const unsigned char*)inimage.data;
    const int w = inimage.w;
    const int h = inimage.h;
    const int channels = (inimage.elempack > 1) ? inimage.elempack : (inimage.elemsize == 4 ? 4 : 3);

    int tile_size = tilesize;
    if (tile_size <= 0)
    {
        uint32_t heap_budget_mb = vkdev ? vkdev->get_heap_budget() : 1024;
        tile_size = hdify::plan_realesrgan_tile_size(heap_budget_mb, scale, 0);
    }
    const int TILE_SIZE_X = tile_size;
    const int TILE_SIZE_Y = tile_size;

    auto* mutable_vkdev = const_cast<ncnn::VulkanDevice*>(vkdev);
    ncnn::VkAllocator* blob_vkallocator = mutable_vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = mutable_vkdev->acquire_staging_allocator();

    ncnn::Option opt = net.opt;
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    const int xtiles = (w + TILE_SIZE_X - 1) / TILE_SIZE_X;
    const int ytiles = (h + TILE_SIZE_Y - 1) / TILE_SIZE_Y;
    const int total_tiles = xtiles * ytiles;

    // Buffer output native model scale
    ncnn::Mat out_native;
    out_native.create(w * scale, h * scale, (size_t)channels, 1);

    // Shared with the hybrid CPU worker: it only increments this counter.
    // The progress callback itself is bound to the calling (JNI) thread and
    // must never be invoked from the CPU worker thread.
    std::atomic<int> tile_count{0};
    report_progress(0, total_tiles);

    const size_t in_out_tile_elemsize = opt.use_fp16_storage ? 2u : 4u;

    // One GPU tile band (row yi), writing into out_native. Returns 0 or -2.
    // Allocator reclaim / device idle happen once, after all bands, below.
    auto process_gpu_band = [&](int yi) -> int
    {
        if (is_canceled())
        {
            return -2;
        }

        const int in_tile_y0 = std::max(yi * TILE_SIZE_Y - prepadding, 0);
        const int in_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y + prepadding, h);

        ncnn::Mat in;
        if (opt.use_fp16_storage && opt.use_int8_storage)
        {
            in = ncnn::Mat(w, (in_tile_y1 - in_tile_y0), (unsigned char*)pixeldata + in_tile_y0 * w * channels, (size_t)channels, 1);
        }
        else
        {
            if (channels == 3)
            {
                in = ncnn::Mat::from_pixels(pixeldata + in_tile_y0 * w * channels, ncnn::Mat::PIXEL_RGB, w, in_tile_y1 - in_tile_y0);
            }
            else
            {
                in = ncnn::Mat::from_pixels(pixeldata + in_tile_y0 * w * channels, ncnn::Mat::PIXEL_RGBA, w, in_tile_y1 - in_tile_y0);
            }
        }

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat in_gpu;
        cmd.record_clone(in, in_gpu, opt);

        const int out_tile_y0 = yi * TILE_SIZE_Y;
        const int out_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h);

        ncnn::VkMat out_gpu;
        if (opt.use_fp16_storage && opt.use_int8_storage)
        {
            out_gpu.create(w * scale, (out_tile_y1 - out_tile_y0) * scale, (size_t)channels, 1, blob_vkallocator);
        }
        else
        {
            out_gpu.create(w * scale, (out_tile_y1 - out_tile_y0) * scale, channels, (size_t)4u, 1, blob_vkallocator);
        }

        for (int xi = 0; xi < xtiles; xi++)
        {
            if (is_canceled())
            {
                cmd.reset();
                out_gpu.release();
                in_gpu.release();
                return -2;
            }

            const int tile_w_nopad = std::min((xi + 1) * TILE_SIZE_X, w) - xi * TILE_SIZE_X;
            const int tile_h_nopad = std::min((yi + 1) * TILE_SIZE_Y, h) - yi * TILE_SIZE_Y;

            int tile_x0 = xi * TILE_SIZE_X - prepadding;
            int tile_x1 = std::min((xi + 1) * TILE_SIZE_X, w) + prepadding;
            int tile_y0 = yi * TILE_SIZE_Y - prepadding;
            int tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h) + prepadding;

            ncnn::VkMat in_tile_gpu;
            in_tile_gpu.create(tile_x1 - tile_x0, tile_y1 - tile_y0, 3, in_out_tile_elemsize, 1, blob_vkallocator);

            ncnn::VkMat in_alpha_tile_gpu;
            if (channels == 4)
            {
                in_alpha_tile_gpu.create(tile_w_nopad, tile_h_nopad, 1, in_out_tile_elemsize, 1, blob_vkallocator);
            }

            std::vector<ncnn::VkMat> pre_bindings = { in_gpu, in_tile_gpu, in_alpha_tile_gpu };
            std::vector<ncnn::vk_constant_type> pre_constants(13);
            pre_constants[0].i = in_gpu.w;
            pre_constants[1].i = in_gpu.h;
            pre_constants[2].i = in_gpu.cstep;
            pre_constants[3].i = in_tile_gpu.w;
            pre_constants[4].i = in_tile_gpu.h;
            pre_constants[5].i = in_tile_gpu.cstep;
            pre_constants[6].i = prepadding;
            pre_constants[7].i = prepadding;
            pre_constants[8].i = xi * TILE_SIZE_X;
            pre_constants[9].i = std::min(yi * TILE_SIZE_Y, prepadding);
            pre_constants[10].i = channels;
            pre_constants[11].i = in_alpha_tile_gpu.w;
            pre_constants[12].i = in_alpha_tile_gpu.h;

            ncnn::VkMat dispatcher;
            dispatcher.w = in_tile_gpu.w;
            dispatcher.h = in_tile_gpu.h;
            dispatcher.c = channels;
            cmd.record_pipeline(realesrgan_preproc, pre_bindings, pre_constants, dispatcher);

            ncnn::VkMat out_tile_gpu;
            ncnn::Extractor ex = net.create_extractor();
            ex.set_blob_vkallocator(blob_vkallocator);
            ex.set_workspace_vkallocator(blob_vkallocator);
            ex.set_staging_vkallocator(staging_vkallocator);

            ex.input("data", in_tile_gpu);
            ex.extract("output", out_tile_gpu, cmd);

            cmd.submit_and_wait();
            cmd.reset();

            if (is_canceled())
            {
                in_tile_gpu.release();
                out_tile_gpu.release();
                in_alpha_tile_gpu.release();
                out_gpu.release();
                in_gpu.release();
                return -2;
            }

            ncnn::VkMat out_alpha_tile_gpu;
            if (channels == 4)
            {
                if (scale == 2 && bicubic_2x) bicubic_2x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                else if (scale == 3 && bicubic_3x) bicubic_3x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                else if (scale == 4 && bicubic_4x) bicubic_4x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                else out_alpha_tile_gpu = in_alpha_tile_gpu;
            }

            int out_crop_w = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);

            std::vector<ncnn::VkMat> post_bindings = { out_tile_gpu, out_alpha_tile_gpu, out_gpu };
            std::vector<ncnn::vk_constant_type> post_constants(13);
            post_constants[0].i = out_tile_gpu.w;
            post_constants[1].i = out_tile_gpu.h;
            post_constants[2].i = out_tile_gpu.cstep;
            post_constants[3].i = out_gpu.w;
            post_constants[4].i = out_gpu.h;
            post_constants[5].i = out_gpu.cstep;
            post_constants[6].i = xi * TILE_SIZE_X * scale;
            post_constants[7].i = out_crop_w;
            post_constants[8].i = prepadding * scale;
            post_constants[9].i = prepadding * scale;
            post_constants[10].i = channels;
            post_constants[11].i = out_alpha_tile_gpu.w;
            post_constants[12].i = out_alpha_tile_gpu.h;

            dispatcher.w = out_crop_w;
            dispatcher.h = out_gpu.h;
            dispatcher.c = channels;
            cmd.record_pipeline(realesrgan_postproc, post_bindings, post_constants, dispatcher);

            cmd.submit_and_wait();
            cmd.reset();

            report_progress(std::min(tile_count.fetch_add(1) + 1, total_tiles), total_tiles);

            if (is_canceled())
            {
                in_tile_gpu.release();
                out_tile_gpu.release();
                in_alpha_tile_gpu.release();
                out_alpha_tile_gpu.release();
                out_gpu.release();
                in_gpu.release();
                return -2;
            }
        }

        if (is_canceled())
        {
            out_gpu.release();
            in_gpu.release();
            return -2;
        }

        // Download slice to native output
        unsigned char* dst_slice = (unsigned char*)out_native.data + (out_tile_y0 * scale * w * scale * channels);

        if (opt.use_fp16_storage && opt.use_int8_storage)
        {
            ncnn::Mat out_slice(out_gpu.w, out_gpu.h, dst_slice, (size_t)channels, 1);
            cmd.record_clone(out_gpu, out_slice, opt);
            cmd.submit_and_wait();
            cmd.reset();
        }
        else
        {
            ncnn::Mat out_slice;
            cmd.record_clone(out_gpu, out_slice, opt);
            cmd.submit_and_wait();
            cmd.reset();

            if (channels == 3)
            {
                out_slice.to_pixels(dst_slice, ncnn::Mat::PIXEL_RGB);
            }
            else
            {
                out_slice.to_pixels(dst_slice, ncnn::Mat::PIXEL_RGBA);
            }
        }
        return 0;
    };

    // ---- Band scheduling -------------------------------------------------
    // Pure GPU (default): this thread claims every band in order, exactly as
    // before. Hybrid: a CPU worker thread claims bands from the same counter
    // and runs them on the CPU net while this thread runs GPU bands. The CPU
    // worker writes to its own band buffer and only copies into out_native
    // under band_mutex if the band is still its own, so there is never a
    // concurrent write to the same output rows. If the GPU runs out of bands
    // while the CPU is still busy (tail latency) or a CPU band failed, the
    // GPU redoes those bands itself and the CPU worker abandons its band at
    // the next tile boundary; worst case is one in-flight CPU tile of join
    // latency, never a whole CPU band.
    const size_t cpu_band_bytes = (size_t)w * scale * (size_t)TILE_SIZE_Y * scale * channels;
    const bool use_hybrid = hybrid_cpu_gpu && cpu_net_loaded && !tta_mode && ytiles >= 2
                            && cpu_band_bytes <= (size_t)96 * 1024 * 1024;
    if (hybrid_cpu_gpu && cpu_net_loaded && !use_hybrid)
    {
        hdify::NativeLogger::getInstance().log(hdify::LogLevel::INFO, "RealESRGAN", "",
            "hybrid CPU+GPU not used for this image (ytiles=%d, tta=%d, cpu_band=%zu bytes), pure GPU",
            ytiles, tta_mode ? 1 : 0, cpu_band_bytes);
    }

    std::atomic<int> next_band{0};
    std::atomic<bool> abandon_cpu{false};
    std::vector<std::atomic<int>> band_state(ytiles); // 0 unclaimed, 1 claimed, 2 done, 3 GPU redo
    for (auto& st : band_state) st.store(0);
    std::mutex band_mutex;
    int gpu_result = 0;

    std::thread cpu_thread;
    if (use_hybrid)
    {
        hdify::NativeLogger::getInstance().log(hdify::LogLevel::INFO, "RealESRGAN", "",
            "hybrid CPU+GPU: %d bands, cpu_threads=%d", ytiles, cpu_net.opt.num_threads);
        cpu_thread = std::thread([&]() {
            while (!is_canceled() && !abandon_cpu.load(std::memory_order_relaxed))
            {
                int yi = next_band.fetch_add(1);
                if (yi >= ytiles) break;
                {
                    std::lock_guard<std::mutex> lock(band_mutex);
                    if (band_state[yi].load() != 0) continue; // GPU already redoing it
                    band_state[yi].store(1);
                }
                const int band_h = std::min((yi + 1) * TILE_SIZE_Y, h) - yi * TILE_SIZE_Y;
                std::vector<unsigned char> band_buf((size_t)w * scale * band_h * scale * channels);
                int r = process_cpu_band(pixeldata, w, h, channels, yi, tile_size,
                                         band_buf.data(), &abandon_cpu, &tile_count);
                if (r == 0)
                {
                    std::lock_guard<std::mutex> lock(band_mutex);
                    if (band_state[yi].load() == 1)
                    {
                        unsigned char* dst = (unsigned char*)out_native.data
                            + (size_t)yi * TILE_SIZE_Y * scale * w * scale * channels;
                        memcpy(dst, band_buf.data(), band_buf.size());
                        band_state[yi].store(2);
                    }
                    // else: GPU redoes/redid this band; discard our copy.
                }
                else if (r == -3)
                {
                    hdify::NativeLogger::getInstance().log(hdify::LogLevel::WARN, "RealESRGAN", "",
                        "hybrid CPU+GPU: CPU band %d failed, GPU will redo it; CPU worker stops", yi);
                    break; // state stays 1 -> GPU redo scan below picks it up
                }
                else
                {
                    break; // canceled or abandoned
                }
            }
        });
    }

    while (!is_canceled())
    {
        int yi = next_band.fetch_add(1);
        if (yi >= ytiles) break;
        {
            std::lock_guard<std::mutex> lock(band_mutex);
            band_state[yi].store(1);
        }
        int r = process_gpu_band(yi);
        if (r != 0)
        {
            gpu_result = r;
            break;
        }
        std::lock_guard<std::mutex> lock(band_mutex);
        band_state[yi].store(2);
    }

    if (use_hybrid)
    {
        if (gpu_result == 0 && !is_canceled())
        {
            // Redo any band the CPU failed or is still working on.
            for (int yi = 0; yi < ytiles && !is_canceled(); yi++)
            {
                {
                    std::lock_guard<std::mutex> lock(band_mutex);
                    if (band_state[yi].load() == 2) continue;
                    band_state[yi].store(3);
                }
                abandon_cpu.store(true, std::memory_order_relaxed);
                int r = process_gpu_band(yi);
                if (r != 0)
                {
                    gpu_result = r;
                    break;
                }
                std::lock_guard<std::mutex> lock(band_mutex);
                band_state[yi].store(2);
            }
        }
        abandon_cpu.store(true, std::memory_order_relaxed);
        if (cpu_thread.joinable()) cpu_thread.join();
        if (gpu_result == 0 && !is_canceled())
        {
            report_progress(total_tiles, total_tiles);
        }
    }

    if (vkdev) ncnn::vkDeviceWaitIdle(vkdev->vkdevice());
    mutable_vkdev->reclaim_blob_allocator(blob_vkallocator);
    mutable_vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (is_canceled())
    {
        return -2;
    }
    if (gpu_result != 0)
    {
        return gpu_result;
    }

    // Check if downscale is needed (e.g. model scale = 4, requested scale = 2 or 3)
    if (target_scale > 0 && target_scale < scale)
    {
        int target_w = w * target_scale;
        int target_h = h * target_scale;
        outimage.create(target_w, target_h, (size_t)channels, 1);

        if (!downscale_box((const unsigned char*)out_native.data, w * scale, h * scale,
                           (unsigned char*)outimage.data, target_w, target_h, channels, cancel_flag))
        {
            return -2;
        }
    }
    else
    {
        if (outimage.data && outimage.data != out_native.data)
        {
            memcpy(outimage.data, out_native.data, (size_t)w * scale * h * scale * channels);
        }
        else
        {
            outimage = out_native;
        }
    }

    return 0;
#else
    return process_cpu(inimage, outimage);
#endif
}

// Mirror of the preproc shader's border handling: single reflection.
// The extra clamp only matters when prepadding >= image size, where the
// shader itself would read out of bounds.
static int reflect_index(int i, int n)
{
    if (n <= 1) return 0;
    i = std::abs(i);
    i = (n - 1) - std::abs(i - (n - 1));
    return std::clamp(i, 0, n - 1);
}

int RealESRGAN::process_cpu_band(const unsigned char* pixeldata, int w, int h, int channels,
                                 int yi, int tile_size, unsigned char* dst_band,
                                 const std::atomic<bool>* abandon,
                                 std::atomic<int>* tiles_done) const
{
    if (!cpu_net_loaded) return -3;
    if (channels == 4 && !bicubic_cpu) return -3;

    const int xtiles = (w + tile_size - 1) / tile_size;
    const int band_h_nopad = std::min((yi + 1) * tile_size, h) - yi * tile_size;
    const int dst_stride = w * scale * channels;

    for (int xi = 0; xi < xtiles; xi++)
    {
        if (is_canceled() || (abandon && abandon->load(std::memory_order_relaxed)))
        {
            return -2;
        }

        const int tile_w_nopad = std::min((xi + 1) * tile_size, w) - xi * tile_size;
        // Same padded tile geometry as the GPU path (may start negative).
        const int tile_x0 = xi * tile_size - prepadding;
        const int tile_x1 = std::min((xi + 1) * tile_size, w) + prepadding;
        const int tile_y0 = yi * tile_size - prepadding;
        const int tile_y1 = std::min((yi + 1) * tile_size, h) + prepadding;
        const int tile_w = tile_x1 - tile_x0;
        const int tile_h = tile_y1 - tile_y0;

        // Preproc (CPU mirror of realesrgan_preproc.comp): reflect-pad crop,
        // RGB / 255 into planar float tile; alpha kept raw and unpadded.
        ncnn::Mat in_tile;
        in_tile.create(tile_w, tile_h, 3);
        for (int c = 0; c < 3; c++)
        {
            float* plane = (float*)in_tile.channel(c).data;
            for (int ty = 0; ty < tile_h; ty++)
            {
                const int sy = reflect_index(tile_y0 + ty, h);
                const unsigned char* src_row = pixeldata + (size_t)sy * w * channels + c;
                float* dst_row = plane + ty * tile_w;
                for (int tx = 0; tx < tile_w; tx++)
                {
                    const int sx = reflect_index(tile_x0 + tx, w);
                    dst_row[tx] = src_row[(size_t)sx * channels] * (1.f / 255.f);
                }
            }
        }

        ncnn::Mat out_alpha;
        if (channels == 4)
        {
            ncnn::Mat in_alpha;
            in_alpha.create(tile_w_nopad, band_h_nopad, 1);
            float* alpha_plane = (float*)in_alpha.channel(0).data;
            for (int ty = 0; ty < band_h_nopad; ty++)
            {
                const unsigned char* src_row = pixeldata
                    + ((size_t)(yi * tile_size + ty) * w + xi * tile_size) * channels + 3;
                float* dst_row = alpha_plane + ty * tile_w_nopad;
                for (int tx = 0; tx < tile_w_nopad; tx++)
                {
                    dst_row[tx] = (float)src_row[(size_t)tx * channels];
                }
            }
            // Same Interp bicubic layer as the GPU alpha path, CPU forward.
            if (bicubic_cpu->forward(in_alpha, out_alpha, cpu_net.opt) != 0)
            {
                return -3;
            }
            if (out_alpha.elempack != 1)
            {
                ncnn::Mat unpacked;
                ncnn::convert_packing(out_alpha, unpacked, 1, cpu_net.opt);
                out_alpha = unpacked;
            }
            if (out_alpha.w != tile_w_nopad * scale || out_alpha.h != band_h_nopad * scale)
            {
                return -3;
            }
        }

        ncnn::Extractor ex = cpu_net.create_extractor();
        ex.input("data", in_tile);
        ncnn::Mat out_tile;
        if (ex.extract("output", out_tile) != 0)
        {
            return -3;
        }
        if (is_canceled() || (abandon && abandon->load(std::memory_order_relaxed)))
        {
            return -2;
        }
        if (out_tile.elempack != 1)
        {
            ncnn::Mat unpacked;
            ncnn::convert_packing(out_tile, unpacked, 1, cpu_net.opt);
            out_tile = unpacked;
        }
        if (out_tile.w != tile_w * scale || out_tile.h != tile_h * scale || out_tile.c < 3)
        {
            hdify::NativeLogger::getInstance().log(hdify::LogLevel::WARN, "RealESRGAN", "",
                "hybrid CPU+GPU: unexpected CPU output %dx%dx%d for tile %dx%d scale %d",
                out_tile.w, out_tile.h, out_tile.c, tile_w, tile_h, scale);
            return -3;
        }

        // Postproc (CPU mirror of realesrgan_postproc.comp): crop the padded
        // border, *255 + 0.5, floor, clamp; alpha from bicubic, same rounding.
        const int crop = prepadding * scale;
        const int out_w = tile_w_nopad * scale;
        const int out_h = band_h_nopad * scale;
        const float* planes[3] = { (const float*)out_tile.channel(0).data, (const float*)out_tile.channel(1).data, (const float*)out_tile.channel(2).data };
        const float* alpha_plane = (channels == 4) ? (const float*)out_alpha.channel(0).data : nullptr;

        for (int oy = 0; oy < out_h; oy++)
        {
            unsigned char* dst_row = dst_band + (size_t)oy * dst_stride
                + (size_t)xi * tile_size * scale * channels;
            const int src_y = oy + crop;
            for (int ox = 0; ox < out_w; ox++)
            {
                const int src_x = ox + crop;
                unsigned char* px = dst_row + (size_t)ox * channels;
                for (int c = 0; c < 3; c++)
                {
                    float v = planes[c][(size_t)src_y * out_tile.w + src_x] * 255.f + 0.5f;
                    px[c] = (unsigned char)std::clamp((int)std::floor(v), 0, 255);
                }
                if (channels == 4)
                {
                    float v = alpha_plane[(size_t)oy * out_alpha.w + ox] + 0.5f;
                    px[3] = (unsigned char)std::clamp((int)std::floor(v), 0, 255);
                }
            }
        }

        if (tiles_done) tiles_done->fetch_add(1, std::memory_order_relaxed);
    }
    return 0;
}

int RealESRGAN::process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage) const
{
    hdify::NativeLogger::getInstance().log(hdify::LogLevel::ERROR, "RealESRGAN", "",
        "CPU fallback tidak diaktifkan (PRD Aturan 3)");
    return -101; // HD-HW-101
}
