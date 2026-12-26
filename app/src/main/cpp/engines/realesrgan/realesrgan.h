// HDify Real-ESRGAN engine wrapper based on xinntao/Real-ESRGAN-ncnn-vulkan
#ifndef REALESRGAN_H
#define REALESRGAN_H

#include <string>
#include <vector>
#include <atomic>
#include <functional>
#include <android/asset_manager.h>

#include <ncnn/net.h>
#include <ncnn/gpu.h>
#include <ncnn/layer.h>

class RealESRGAN
{
public:
    RealESRGAN(int gpuid, bool tta_mode = false, int num_threads = 1);
    ~RealESRGAN();

    int load(AAssetManager* mgr, const std::string& parampath, const std::string& modelpath);
    int load(const std::string& parampath, const std::string& modelpath);

    int process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage) const;

    void set_cancel_flag(const std::atomic<bool>* flag);
    void set_progress_callback(std::function<void(int current, int total)> cb);

public:
    int scale;          // Model native scale (2, 3, or 4)
    int target_scale;   // User requested scale (2, 3, 4). If < scale, downscale
    int tilesize;       // Tile size (0 = auto-tuned)
    int prepadding;     // Padding for border continuity (default 10)
    bool use_fp16;      // Enable FP16 compute if supported
    bool hybrid_cpu_gpu; // CPU+GPU hybrid: CPU net takes some tile bands in parallel (default off)
    int hybrid_cpu_threads; // CPU net threads when hybrid (0 = auto: big cores, capped)

private:
    int init_pipelines();
    // Load a second, CPU-only copy of the same model for hybrid mode.
    // Returns 0 on success; on failure hybrid stays disabled and GPU-only continues.
    int load_cpu_net(AAssetManager* mgr, const std::string& parampath, const std::string& modelpath);
    int load_cpu_net(const std::string& parampath, const std::string& modelpath);
    void configure_cpu_net();
    // Process one tile band (row yi) on the CPU net into dst_band
    // (band_h*scale rows of w*scale*channels bytes). Mirrors the GPU
    // preproc/postproc shader semantics. Returns 0, -2 (canceled/abandoned)
    // or -3 (inference failure; caller redoes the band on GPU).
    // Never invokes the progress callback (it is bound to the JNI thread);
    // it only increments tiles_done.
    int process_cpu_band(const unsigned char* pixeldata, int w, int h, int channels,
                         int yi, int tile_size, unsigned char* dst_band,
                         const std::atomic<bool>* abandon,
                         std::atomic<int>* tiles_done) const;
    bool is_canceled() const;
    void report_progress(int current, int total) const;

    ncnn::Net net;
    const ncnn::VulkanDevice* vkdev;
    ncnn::Pipeline* realesrgan_preproc;
    ncnn::Pipeline* realesrgan_postproc;
    ncnn::Layer* bicubic_2x;
    ncnn::Layer* bicubic_3x;
    ncnn::Layer* bicubic_4x;

    bool tta_mode;
    int gpuid;
    ncnn::Net cpu_net;          // Second model copy, CPU only (hybrid mode)
    bool cpu_net_loaded;
    ncnn::Layer* bicubic_cpu;   // Alpha bicubic on CPU (same Interp layer as GPU path)
    std::vector<unsigned char> cpu_model_bin_buf;
    const std::atomic<bool>* cancel_flag;
    std::function<void(int current, int total)> progress_callback;
    std::vector<unsigned char> model_bin_buf;
};

#endif // REALESRGAN_H
