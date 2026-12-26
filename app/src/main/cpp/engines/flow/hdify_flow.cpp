// hdify_flow.cpp -- HDify 自研 CPU 双向光流补帧内核实现。
//
// 算法概览（自研实现，纯 C++17，无第三方依赖）：
//   RGB888 -> 亮度平面 -> 金字塔（主解算层按档位降采样）
//   -> 每层 patch 网格块匹配（最粗层穷举搜索，细层以粗层流为初值
//      做局部模式搜索）-> patch 级逆向组合 LK 亚像素精修
//   -> 置信度加权 splat 稠密化 + 边缘感知平滑
//   -> 前后向一致性误差图（遮挡感知）
//   -> t 时刻双向 warp，按时间距离与一致性误差加权混合三通道。
// 特殊情形：两帧逐像素相同直接复制；近静止帧交叉淡化避免流噪声
// 抖动；疑似硬切（平均差大且大面积变化）复制时间上更近的一帧，
// 避免鬼影混合帧。
//
// 三档参数为本模块自定（见 kTierParams），语义上 Lite 快、
// Standard 均衡、Pro 质量优先，数值不对应任何外部档位表。

#include "hdify_flow.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 自研档位参数。字段含义：
//   downscale_steps  主解算层相对全分辨率的 2 倍降采样次数
//                    （2 = 1/4 分辨率解算，1 = 1/2 分辨率解算）
//   max_levels       金字塔层数上限（含主解算层）
//   patch_size       块匹配 patch 边长（主解算层像素）
//   patch_stride     patch 网格步长（越小网格越密、越慢）
//   coarse_radius    最粗层穷举搜索半径
//   lk_iterations    最细层 LK 精修轮数（粗层取其半数，下限 2）
//   smooth_iterations 稠密流边缘感知平滑轮数
//   use_gradient     块匹配代价是否加入梯度恒常项
//   use_census       高残差 patch 是否用 Census 项门控重搜
//   synth_mode       0=双线性，1=流梯度门控双三次/双线性，2=双三次
//   detail_strength  合成后限幅高频补偿强度（0=关）
// ---------------------------------------------------------------------------
struct TierParams {
    int downscale_steps;
    int max_levels;
    int patch_size;
    int patch_stride;
    int coarse_radius;
    int lk_iterations;
    int smooth_iterations;
    bool use_gradient;
    bool use_census;
    int synth_mode;
    float detail_strength;
};

// 数值由本模块按速度/质量取舍自定：Lite 在 1/4 分辨率稀疏解算、
// 纯 SAD 代价、双线性合成；Standard 升到 1/2 分辨率并加梯度项与
// 门控双三次；Pro 再加密 patch 网格、加深 LK 与平滑、启用 Census
// 门控重搜、双三次合成与轻度高频补偿。
constexpr TierParams kTierParams[3] = {
    // Lite
    {2, 5, 8, 4, 3, 2, 2, false, false, 0, 0.0f},
    // Standard
    {1, 5, 8, 3, 4, 5, 4, true, false, 1, 0.0f},
    // Pro
    {1, 6, 8, 2, 5, 8, 6, true, true, 2, 0.12f},
};

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------
float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// 分行并行：把 [0,n) 切成至多 threads 段，各段写互不重叠的行，结果确定。
template <typename F>
void parallel_rows(int n, int threads, const F& fn) {
    if (n <= 0) return;
    if (threads <= 1 || n < 8) { fn(0, n); return; }
    int t = std::min(threads, n);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(t - 1));
    int chunk = (n + t - 1) / t;
    for (int i = 1; i < t; ++i) {
        int b = i * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        pool.emplace_back([&fn, b, e] { fn(b, e); });
    }
    fn(0, std::min(n, chunk));
    for (auto& th : pool) th.join();
}

inline float sample_bilinear(const uint8_t* img, int w, int h, float x, float y) {
    x = clampf(x, 0.f, static_cast<float>(w - 1));
    y = clampf(y, 0.f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = img[y0 * w + x0], b = img[y0 * w + x1];
    float c = img[y1 * w + x0], d = img[y1 * w + x1];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}

inline float sample_bilinear_f(const float* img, int w, int h, float x, float y) {
    x = clampf(x, 0.f, static_cast<float>(w - 1));
    y = clampf(y, 0.f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = img[y0 * w + x0], b = img[y0 * w + x1];
    float c = img[y1 * w + x0], d = img[y1 * w + x1];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}

// exp 查表：平滑权重与遮挡权重每像素多次调用。
inline float exp_neg_smooth(int gray_diff) {  // exp(-d/14), d in [0,255]
    static float lut[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 256; ++i) lut[i] = std::exp(-i / 14.f);
    });
    return lut[std::min(gray_diff, 255)];
}
inline float exp_neg_err(float e) {  // exp(-e/1.2), e in [0,16]，步长 1/128
    static float lut[2049];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i <= 2048; ++i) lut[i] = std::exp(-(i / 128.f) / 1.2f);
    });
    int idx = static_cast<int>(e * 128.f);
    return lut[std::min(std::max(idx, 0), 2048)];
}

// 同坐标采样 4 个同尺寸 float 平面（双向流 fx/fy 共用索引计算）。
inline void sample4_f(const float* a, const float* b, const float* c, const float* d,
                      int w, int h, float x, float y,
                      float& oa, float& ob, float& oc, float& od) {
    x = clampf(x, 0.f, static_cast<float>(w - 1));
    y = clampf(y, 0.f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    size_t i00 = static_cast<size_t>(y0) * w + x0, i01 = static_cast<size_t>(y0) * w + x1;
    size_t i10 = static_cast<size_t>(y1) * w + x0, i11 = static_cast<size_t>(y1) * w + x1;
    auto mix = [&](const float* p) {
        float top = p[i00] + (p[i01] - p[i00]) * fx;
        float bot = p[i10] + (p[i11] - p[i10]) * fx;
        return top + (bot - top) * fy;
    };
    oa = mix(a); ob = mix(b); oc = mix(c); od = mix(d);
}

// Catmull-Rom 双三次采样（Standard/Pro 合成用，比双线性更锐）。
inline float cubic_weight(float t) {
    t = std::fabs(t);
    if (t < 1.f) return 1.5f * t * t * t - 2.5f * t * t + 1.f;
    if (t < 2.f) return -0.5f * t * t * t + 2.5f * t * t - 4.f * t + 2.f;
    return 0.f;
}

// 在 RGB888（带 stride）上采样单个通道。
inline float sample_rgb_bilinear(const uint8_t* img, int w, int h, int stride,
                                 int channel, float x, float y) {
    x = clampf(x, 0.f, static_cast<float>(w - 1));
    y = clampf(y, 0.f, static_cast<float>(h - 1));
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = img[static_cast<size_t>(y0) * stride + x0 * 3 + channel];
    float b = img[static_cast<size_t>(y0) * stride + x1 * 3 + channel];
    float c = img[static_cast<size_t>(y1) * stride + x0 * 3 + channel];
    float d = img[static_cast<size_t>(y1) * stride + x1 * 3 + channel];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}
inline float sample_rgb_catmull(const uint8_t* img, int w, int h, int stride,
                                int channel, float x, float y) {
    int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
    float fx = x - xi, fy = y - yi;
    float sum = 0.f;
    for (int j = -1; j <= 2; ++j) {
        int yy = std::min(std::max(yi + j, 0), h - 1);
        float wy = cubic_weight(fy - j);
        float row = 0.f;
        for (int i = -1; i <= 2; ++i) {
            int xx = std::min(std::max(xi + i, 0), w - 1);
            row += cubic_weight(fx - i) *
                   img[static_cast<size_t>(yy) * stride + xx * 3 + channel];
        }
        sum += wy * row;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// 数据结构
// ---------------------------------------------------------------------------
struct Image {
    std::vector<uint8_t> px;
    int w = 0, h = 0;
};
struct Flow {
    std::vector<float> fx, fy;
    int w = 0, h = 0;
    void resize(int w_, int h_) {
        w = w_; h = h_;
        fx.assign(static_cast<size_t>(w) * h, 0.f);
        fy.assign(static_cast<size_t>(w) * h, 0.f);
    }
};

// 一个方向金字塔解算所需的全部 scratch（context 内复用）。
struct DirScratch {
    std::vector<Image> pyr_a, pyr_b;                    // [0]=主解算层，往后更粗
    std::vector<std::vector<int16_t>> grad_a, grad_b;   // 每层 gx,gy 交错
    std::vector<std::vector<uint16_t>> census_a, census_b;  // 每层 14-bit census
    Flow dense, dense_tmp;
    std::vector<float> patch_fx, patch_fy, patch_cost;
    std::vector<int> centers_x, centers_y;
    std::vector<float> acc_x, acc_y, acc_w;
};

}  // namespace

struct HdifyFlowContext {
    HdifyFlowConfig config{1, 0};
    int threads = 1;
    DirScratch dir01, dir10;
    std::vector<float> err01, err10;   // 主解算层前后向一致性误差图
    std::vector<uint8_t> luma0, luma1; // 全分辨率亮度平面
    std::vector<uint8_t> blur_tmp;     // Pro 高频补偿用（紧凑 RGB）

    const TierParams& params() const { return kTierParams[config.tier]; }
};

namespace {

// ---------------------------------------------------------------------------
// 金字塔构建：全分辨率亮度 -> 主解算层（downscale_steps 次 2x2 box
// 降采样）-> 继续降采样至 max_levels 或 min(w,h)<16。pyr[0] 为主解算层。
// ---------------------------------------------------------------------------
void downsample2(const uint8_t* src, int sw, int sh, Image& dst) {
    dst.w = std::max(1, sw / 2);
    dst.h = std::max(1, sh / 2);
    dst.px.resize(static_cast<size_t>(dst.w) * dst.h);
    for (int y = 0; y < dst.h; ++y) {
        const uint8_t* r0 = src + static_cast<size_t>(std::min(2 * y, sh - 1)) * sw;
        const uint8_t* r1 = src + static_cast<size_t>(std::min(2 * y + 1, sh - 1)) * sw;
        uint8_t* d = dst.px.data() + static_cast<size_t>(y) * dst.w;
        for (int x = 0; x < dst.w; ++x) {
            int x0 = std::min(2 * x, sw - 1), x1 = std::min(2 * x + 1, sw - 1);
            d[x] = static_cast<uint8_t>((r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2) >> 2);
        }
    }
}

void build_pyramid(const uint8_t* y, int w, int h, const TierParams& tp,
                   std::vector<Image>& pyr) {
    pyr.clear();
    Image cur;
    if (tp.downscale_steps == 0) {
        cur.w = w; cur.h = h;
        cur.px.assign(y, y + static_cast<size_t>(w) * h);
    } else {
        downsample2(y, w, h, cur);
        for (int i = 1; i < tp.downscale_steps; ++i) {
            Image nxt;
            downsample2(cur.px.data(), cur.w, cur.h, nxt);
            cur = std::move(nxt);
        }
    }
    pyr.push_back(std::move(cur));
    int max_levels = std::min(std::max(tp.max_levels, 2), 7);
    while (static_cast<int>(pyr.size()) < max_levels) {
        const Image& top = pyr.back();
        if (std::min(top.w, top.h) < 16) break;
        Image nxt;
        downsample2(top.px.data(), top.w, top.h, nxt);
        if (nxt.w < 4 || nxt.h < 4) break;
        pyr.push_back(std::move(nxt));
    }
}

void build_gradients(const Image& img, std::vector<int16_t>& g) {
    int w = img.w, h = img.h;
    g.resize(static_cast<size_t>(w) * h * 2);
    for (int y = 0; y < h; ++y) {
        int yu = std::max(y - 1, 0), yd = std::min(y + 1, h - 1);
        for (int x = 0; x < w; ++x) {
            int xl = std::max(x - 1, 0), xr = std::min(x + 1, w - 1);
            size_t i = static_cast<size_t>(y) * w + x;
            g[2 * i]     = static_cast<int16_t>(
                static_cast<int>(img.px[y * w + xr]) - img.px[y * w + xl]);
            g[2 * i + 1] = static_cast<int16_t>(
                static_cast<int>(img.px[yd * w + x]) - img.px[yu * w + x]);
        }
    }
}

// 5x3 邻域（去中心）= 14 bit census。
void build_census(const Image& img, std::vector<uint16_t>& c) {
    int w = img.w, h = img.h;
    c.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int center = img.px[y * w + x];
            uint16_t bits = 0;
            int bit = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = std::min(std::max(y + dy, 0), h - 1);
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int xx = std::min(std::max(x + dx, 0), w - 1);
                    if (img.px[yy * w + xx] < center)
                        bits |= static_cast<uint16_t>(1u << bit);
                    ++bit;
                }
            }
            c[static_cast<size_t>(y) * w + x] = bits;
        }
    }
}

// ---------------------------------------------------------------------------
// patch 块匹配代价：SAD + 可选梯度项 + 可选 Census 项。
// 候选为整数位移；亚像素由后续 LK 精修。early-exit 于 best。
// ---------------------------------------------------------------------------
struct MatchCtx {
    const Image* a;
    const Image* b;
    const int16_t* ga;    // 可为 nullptr
    const int16_t* gb;
    const uint16_t* ca;   // 可为 nullptr
    const uint16_t* cb;
    int patch;            // patch 边长
    int sample_step;      // patch 内抽样步长
    bool use_gradient;
    bool use_census;
};

inline int popcount14(unsigned v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(v & 0x3fffu);
#else
    v &= 0x3fffu;
    int n = 0;
    while (v) { n += static_cast<int>(v & 1u); v >>= 1; }
    return n;
#endif
}

// 整数代价（定点）：SAD + 约 0.35*梯度SAD + 2*Census汉明距。
int patch_cost(const MatchCtx& m, int cx, int cy, int dx, int dy, int best) {
    const int w = m.a->w, h = m.a->h, half = m.patch / 2;
    int cost = 0;
    for (int py = cy - half; py < cy - half + m.patch; py += m.sample_step) {
        int ay = std::min(std::max(py, 0), h - 1);
        int by = std::min(std::max(py + dy, 0), h - 1);
        const uint8_t* ra = m.a->px.data() + static_cast<size_t>(ay) * w;
        const uint8_t* rb = m.b->px.data() + static_cast<size_t>(by) * w;
        for (int px = cx - half; px < cx - half + m.patch; px += m.sample_step) {
            int ax = std::min(std::max(px, 0), w - 1);
            int bx = std::min(std::max(px + dx, 0), w - 1);
            cost += std::abs(static_cast<int>(ra[ax]) - static_cast<int>(rb[bx]));
            if (m.use_gradient && ((px + py) & 1) == 0) {
                size_t ia = static_cast<size_t>(ay) * w + ax;
                size_t ib = static_cast<size_t>(by) * w + bx;
                cost += (std::abs(static_cast<int>(m.ga[2 * ia]) - m.gb[2 * ib]) +
                         std::abs(static_cast<int>(m.ga[2 * ia + 1]) - m.gb[2 * ib + 1]))
                        * 90 >> 8;
            }
            if (m.use_census) {
                size_t ia = static_cast<size_t>(ay) * w + ax;
                size_t ib = static_cast<size_t>(by) * w + bx;
                cost += 2 * popcount14(
                    static_cast<unsigned>(m.ca[ia] ^ m.cb[ib]));
            }
        }
        if (cost >= best) return cost;  // early exit（未算满，仅作比较用）
    }
    // 轻微的位移幅度惩罚，抑制均匀区乱跳。
    cost += (std::abs(dx) + std::abs(dy)) / 8;
    return cost;
}

// 整数位移搜索。最粗层（exhaustive=true）在半径 rad 内穷举；细层以
// 粗层流为初值做模式搜索（步长 2->1 的 8 邻域爬山，可连续移动）。
void search_patch(const MatchCtx& m, int cx, int cy, float init_x, float init_y,
                  int rad, bool exhaustive,
                  int& out_dx, int& out_dy, float& out_cost) {
    int bx = static_cast<int>(std::lround(init_x));
    int by = static_cast<int>(std::lround(init_y));
    if (exhaustive) {
        int best = INT32_MAX, best_dx = bx, best_dy = by;
        for (int dy = by - rad; dy <= by + rad; ++dy)
            for (int dx = bx - rad; dx <= bx + rad; ++dx) {
                int c = patch_cost(m, cx, cy, dx, dy, best);
                if (c < best) { best = c; best_dx = dx; best_dy = dy; }
            }
        out_dx = best_dx; out_dy = best_dy; out_cost = static_cast<float>(best);
        return;
    }
    int cur_dx = bx, cur_dy = by;
    int cur = patch_cost(m, cx, cy, cur_dx, cur_dy, INT32_MAX);
    for (int step = std::min(rad, 2); step >= 1; --step) {
        for (int move = 0; move < 2; ++move) {
            int best = cur, best_dx = cur_dx, best_dy = cur_dy;
            for (int oy = -1; oy <= 1; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    int dx = cur_dx + ox * step, dy = cur_dy + oy * step;
                    int c = patch_cost(m, cx, cy, dx, dy, best);
                    if (c < best) { best = c; best_dx = dx; best_dy = dy; }
                }
            if (best >= cur) break;
            cur = best; cur_dx = best_dx; cur_dy = best_dy;
        }
    }
    out_dx = cur_dx; out_dy = cur_dy; out_cost = static_cast<float>(cur);
}

// patch 级逆向组合 LK 亚像素精修：模板梯度与 Hessian 只算一次，
// 每轮仅采样残差（Huber 权重抗离群）。
void lk_refine(const Image& a, const Image& b, int cx, int cy, int patch,
               int sample_step, int iters, float& fx, float& fy) {
    const int w = a.w, h = a.h, half = patch / 2;
    int xs[64], ys[64];
    float tv[64], tgx[64], tgy[64];
    int n = 0;
    double sxx = 0, sxy = 0, syy = 0;
    for (int py = cy - half; py < cy - half + patch && n < 64; py += sample_step) {
        int ay = std::min(std::max(py, 0), h - 1);
        int yu = std::max(ay - 1, 0), yd = std::min(ay + 1, h - 1);
        for (int px = cx - half; px < cx - half + patch && n < 64; px += sample_step) {
            int ax = std::min(std::max(px, 0), w - 1);
            int xl = std::max(ax - 1, 0), xr = std::min(ax + 1, w - 1);
            float gx = 0.5f * (static_cast<float>(a.px[static_cast<size_t>(ay) * w + xr]) -
                               a.px[static_cast<size_t>(ay) * w + xl]);
            float gy = 0.5f * (static_cast<float>(a.px[static_cast<size_t>(yd) * w + ax]) -
                               a.px[static_cast<size_t>(yu) * w + ax]);
            xs[n] = px; ys[n] = py;
            tv[n] = a.px[static_cast<size_t>(ay) * w + ax];
            tgx[n] = gx; tgy[n] = gy;
            ++n;
            sxx += gx * gx; sxy += gx * gy; syy += gy * gy;
        }
    }
    double lam = 1.0 + 0.01 * (sxx + syy);
    double det = (sxx + lam) * (syy + lam) - sxy * sxy;
    if (std::fabs(det) < 1e-9) return;
    double inv00 = (syy + lam) / det, inv01 = -sxy / det, inv11 = (sxx + lam) / det;
    for (int it = 0; it < iters; ++it) {
        double sxr = 0, syr = 0;
        for (int i = 0; i < n; ++i) {
            float bv = sample_bilinear(b.px.data(), w, h, xs[i] + fx, ys[i] + fy);
            float r = tv[i] - bv;
            float wr = 1.f / (1.f + std::fabs(r) / 24.f);
            sxr += wr * tgx[i] * r;
            syr += wr * tgy[i] * r;
        }
        double dx = clampf(static_cast<float>(inv00 * sxr + inv01 * syr), -2.f, 2.f);
        double dy = clampf(static_cast<float>(inv01 * sxr + inv11 * syr), -2.f, 2.f);
        fx += static_cast<float>(dx); fy += static_cast<float>(dy);
        if (std::fabs(dx) < 0.01 && std::fabs(dy) < 0.01) break;
    }
}

// patch 网格中心：0, stride, 2*stride, ..., 并保证包含末像素以覆盖边缘。
std::vector<int> grid_centers(int dim, int stride) {
    std::vector<int> c;
    for (int v = 0; v < dim; v += stride) c.push_back(v);
    if (!c.empty() && c.back() != dim - 1) c.push_back(dim - 1);
    return c;
}

// ---------------------------------------------------------------------------
// 单方向光流：金字塔粗->细 patch 匹配 + LK，稠密化 + 边缘感知平滑。
// 结果写入 s.dense（主解算层分辨率）。
// ---------------------------------------------------------------------------
void compute_flow(HdifyFlowContext* ctx, DirScratch& s,
                  const uint8_t* ya, const uint8_t* yb, int width, int height) {
    const TierParams& tp = ctx->params();

    build_pyramid(ya, width, height, tp, s.pyr_a);
    build_pyramid(yb, width, height, tp, s.pyr_b);
    const int nlev = static_cast<int>(s.pyr_a.size());
    s.grad_a.assign(nlev, {}); s.grad_b.assign(nlev, {});
    s.census_a.assign(nlev, {}); s.census_b.assign(nlev, {});
    for (int l = 0; l < nlev; ++l) {
        if (tp.use_gradient) {
            build_gradients(s.pyr_a[l], s.grad_a[l]);
            build_gradients(s.pyr_b[l], s.grad_b[l]);
        }
        if (tp.use_census) {
            build_census(s.pyr_a[l], s.census_a[l]);
            build_census(s.pyr_b[l], s.census_b[l]);
        }
    }

    // patch 内抽样步长 2（8x8 patch 取 16 点）：重叠网格下全采样冗余
    // 很高；档位区分由网格步长/LK 轮数/代价项/合成方式承担。
    const int sample_step = 2;
    Flow parent;  // 更粗一层的稠密流，用于细层初值
    bool have_parent = false;

    for (int lev = nlev - 1; lev >= 0; --lev) {
        const Image& a = s.pyr_a[lev];
        const Image& b = s.pyr_b[lev];
        const bool coarsest = (lev == nlev - 1);
        const bool finest = (lev == 0);
        s.centers_x = grid_centers(a.w, tp.patch_stride);
        s.centers_y = grid_centers(a.h, tp.patch_stride);
        const int gw = static_cast<int>(s.centers_x.size());
        const int gh = static_cast<int>(s.centers_y.size());
        s.patch_fx.assign(static_cast<size_t>(gw) * gh, 0.f);
        s.patch_fy.assign(static_cast<size_t>(gw) * gh, 0.f);
        s.patch_cost.assign(static_cast<size_t>(gw) * gh, 0.f);
        const int rad = coarsest ? tp.coarse_radius
                                 : (ctx->config.tier == 2 ? 3 : 2);
        const int lk_iters = finest ? tp.lk_iterations
                                    : std::max(2, tp.lk_iterations / 2);

        MatchCtx m;
        m.a = &a; m.b = &b;
        m.ga = tp.use_gradient ? s.grad_a[lev].data() : nullptr;
        m.gb = tp.use_gradient ? s.grad_b[lev].data() : nullptr;
        m.ca = tp.use_census ? s.census_a[lev].data() : nullptr;
        m.cb = tp.use_census ? s.census_b[lev].data() : nullptr;
        m.patch = std::min(tp.patch_size, std::min(a.w, a.h));
        m.sample_step = sample_step;
        m.use_gradient = tp.use_gradient;
        m.use_census = false;  // Census 仅作高残差门控重搜（见下）

        parallel_rows(gh, ctx->threads, [&](int y0, int y1) {
            for (int gy = y0; gy < y1; ++gy) {
                int cy = s.centers_y[gy];
                for (int gx = 0; gx < gw; ++gx) {
                    int cx = s.centers_x[gx];
                    float init_x = 0.f, init_y = 0.f;
                    if (have_parent) {
                        float px = (cx + 0.5f) * parent.w / a.w - 0.5f;
                        float py = (cy + 0.5f) * parent.h / a.h - 0.5f;
                        init_x = 2.f * sample_bilinear_f(
                            parent.fx.data(), parent.w, parent.h, px, py);
                        init_y = 2.f * sample_bilinear_f(
                            parent.fy.data(), parent.w, parent.h, px, py);
                    }
                    int dx, dy; float cost;
                    search_patch(m, cx, cy, init_x, init_y, rad, coarsest,
                                 dx, dy, cost);
                    // Pro Census 门控：残差高（疑似遮挡/重复纹理）时
                    // 带 Census 项重搜一次。
                    if (tp.use_census && finest) {
                        int nsamp = (m.patch / sample_step) *
                                    (m.patch / sample_step);
                        if (cost / std::max(1, nsamp) > 20.f) {
                            MatchCtx mc = m; mc.use_census = true;
                            int dx2, dy2; float cost2;
                            search_patch(mc, cx, cy, init_x, init_y, rad,
                                         coarsest, dx2, dy2, cost2);
                            dx = dx2; dy = dy2; cost = cost2;
                        }
                    }
                    size_t idx = static_cast<size_t>(gy) * gw + gx;
                    s.patch_fx[idx] = static_cast<float>(dx);
                    s.patch_fy[idx] = static_cast<float>(dy);
                    s.patch_cost[idx] = cost;
                }
            }
        });

        // LK 亚像素精修（patch 级）
        parallel_rows(gh, ctx->threads, [&](int y0, int y1) {
            for (int gy = y0; gy < y1; ++gy) {
                for (int gx = 0; gx < gw; ++gx) {
                    size_t idx = static_cast<size_t>(gy) * gw + gx;
                    float fx = s.patch_fx[idx], fy = s.patch_fy[idx];
                    lk_refine(a, b, s.centers_x[gx], s.centers_y[gy],
                              m.patch, sample_step, lk_iters, fx, fy);
                    if (!std::isfinite(fx) || !std::isfinite(fy) ||
                        std::fabs(fx) > a.w || std::fabs(fy) > a.h) {
                        fx = s.patch_fx[idx]; fy = s.patch_fy[idx];
                    }
                    s.patch_fx[idx] = fx;
                    s.patch_fy[idx] = fy;
                }
            }
        });

        // 稠密化：置信度加权 splat（权重随 patch 残差与空间距离衰减）。
        // splat 写重叠区，单线程执行；归一化与平滑按行并行。
        s.dense.resize(a.w, a.h);
        s.acc_x.assign(static_cast<size_t>(a.w) * a.h, 0.f);
        s.acc_y.assign(static_cast<size_t>(a.w) * a.h, 0.f);
        s.acc_w.assign(static_cast<size_t>(a.w) * a.h, 0.f);
        const int half = m.patch / 2;
        for (int gy = 0; gy < gh; ++gy) {
            int cy = s.centers_y[gy];
            for (int gx = 0; gx < gw; ++gx) {
                int cx = s.centers_x[gx];
                size_t idx = static_cast<size_t>(gy) * gw + gx;
                int nsamp = (m.patch / sample_step) * (m.patch / sample_step);
                float mean_cost = s.patch_cost[idx] / std::max(1, nsamp);
                float conf = 1.f / (1.f + mean_cost / 10.f);
                float fx = s.patch_fx[idx], fy = s.patch_fy[idx];
                for (int py = cy - half; py < cy - half + m.patch; ++py) {
                    if (py < 0 || py >= a.h) continue;
                    float wy = 1.f - std::fabs(static_cast<float>(py - cy)) / (half + 1.f);
                    for (int px = cx - half; px < cx - half + m.patch; ++px) {
                        if (px < 0 || px >= a.w) continue;
                        float wx = 1.f - std::fabs(static_cast<float>(px - cx)) / (half + 1.f);
                        float wgt = conf * wx * wy;
                        size_t i = static_cast<size_t>(py) * a.w + px;
                        s.acc_x[i] += wgt * fx;
                        s.acc_y[i] += wgt * fy;
                        s.acc_w[i] += wgt;
                    }
                }
            }
        }
        parallel_rows(a.h, ctx->threads, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < a.w; ++x) {
                    size_t i = static_cast<size_t>(y) * a.w + x;
                    float wgt = s.acc_w[i];
                    if (wgt > 1e-6f) {
                        s.dense.fx[i] = s.acc_x[i] / wgt;
                        s.dense.fy[i] = s.acc_y[i] / wgt;
                    } else {
                        s.dense.fx[i] = 0.f; s.dense.fy[i] = 0.f;
                    }
                }
            }
        });

        // 边缘感知平滑：邻域权重由引导图灰度差决定，保运动边缘。
        s.dense_tmp.resize(a.w, a.h);
        for (int it = 0; it < tp.smooth_iterations; ++it) {
            parallel_rows(a.h, ctx->threads, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    for (int x = 0; x < a.w; ++x) {
                        size_t i = static_cast<size_t>(y) * a.w + x;
                        float center = a.px[i];
                        float sum_w = 1.f;
                        float sum_x = s.dense.fx[i], sum_y = s.dense.fy[i];
                        const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                        for (const auto& d : nb) {
                            int nx = x + d[0], ny = y + d[1];
                            if (nx < 0 || nx >= a.w || ny < 0 || ny >= a.h) continue;
                            size_t j = static_cast<size_t>(ny) * a.w + nx;
                            float wgt = 0.45f * exp_neg_smooth(
                                std::abs(static_cast<int>(center) -
                                         static_cast<int>(a.px[j])));
                            sum_w += wgt;
                            sum_x += wgt * s.dense.fx[j];
                            sum_y += wgt * s.dense.fy[j];
                        }
                        s.dense_tmp.fx[i] = sum_x / sum_w;
                        s.dense_tmp.fy[i] = sum_y / sum_w;
                    }
                }
            });
            s.dense.fx.swap(s.dense_tmp.fx);
            s.dense.fy.swap(s.dense_tmp.fy);
        }

        parent = s.dense;  // 作为下一（更细）层初值
        have_parent = true;
    }
}

// 前后向一致性误差图：err(x) = |F_ab(x) + F_ba(x + F_ab(x))|。
void fb_error(const Flow& fab, const Flow& fba, std::vector<float>& err) {
    err.resize(static_cast<size_t>(fab.w) * fab.h);
    for (int y = 0; y < fab.h; ++y) {
        for (int x = 0; x < fab.w; ++x) {
            size_t i = static_cast<size_t>(y) * fab.w + x;
            float fx = fab.fx[i], fy = fab.fy[i];
            float bx = sample_bilinear_f(fba.fx.data(), fba.w, fba.h, x + fx, y + fy);
            float by = sample_bilinear_f(fba.fy.data(), fba.w, fba.h, x + fx, y + fy);
            err[i] = std::hypot(fx + bx, fy + by);
        }
    }
}

// ---------------------------------------------------------------------------
// 帧级工具（RGB888，stride 感知）
// ---------------------------------------------------------------------------
void extract_luma(const uint8_t* rgb, int w, int h, int stride,
                  std::vector<uint8_t>& luma) {
    luma.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * stride;
        uint8_t* dst = luma.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = row + x * 3;
            // BT.601 近似：(77R + 150G + 29B) >> 8
            dst[x] = static_cast<uint8_t>((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
        }
    }
}

bool frames_identical(const uint8_t* a, const uint8_t* b,
                      int w, int h, int stride) {
    const size_t row_bytes = static_cast<size_t>(w) * 3;
    for (int y = 0; y < h; ++y) {
        if (std::memcmp(a + static_cast<size_t>(y) * stride,
                        b + static_cast<size_t>(y) * stride, row_bytes) != 0)
            return false;
    }
    return true;
}

void copy_rgb(const uint8_t* in, int w, int h, int stride,
              uint8_t* out, int out_stride) {
    const size_t row_bytes = static_cast<size_t>(w) * 3;
    for (int y = 0; y < h; ++y) {
        std::memcpy(out + static_cast<size_t>(y) * out_stride,
                    in + static_cast<size_t>(y) * stride, row_bytes);
    }
}

void crossfade_rgb(const uint8_t* in0, const uint8_t* in1,
                   int w, int h, int stride, float t,
                   uint8_t* out, int out_stride) {
    const int row_bytes = w * 3;
    for (int y = 0; y < h; ++y) {
        const uint8_t* r0 = in0 + static_cast<size_t>(y) * stride;
        const uint8_t* r1 = in1 + static_cast<size_t>(y) * stride;
        uint8_t* ro = out + static_cast<size_t>(y) * out_stride;
        for (int i = 0; i < row_bytes; ++i) {
            float v = r0[i] * (1.f - t) + r1[i] * t;
            ro[i] = static_cast<uint8_t>(clampf(v + 0.5f, 0.f, 255.f));
        }
    }
}

// 亮度差异统计（抽样）：平均绝对差与大幅变化像素占比。
void luma_diff(const uint8_t* y0, const uint8_t* y1, int w, int h,
               float& mad, float& changed_frac) {
    const int step = (static_cast<long long>(w) * h > 200000) ? 4 : 1;
    double sum = 0;
    long cnt = 0, changed = 0;
    for (int y = 0; y < h; y += step) {
        const uint8_t* r0 = y0 + static_cast<size_t>(y) * w;
        const uint8_t* r1 = y1 + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; x += step) {
            int d = std::abs(static_cast<int>(r0[x]) - static_cast<int>(r1[x]));
            sum += d; ++cnt;
            if (d > 40) ++changed;
        }
    }
    mad = cnt ? static_cast<float>(sum / cnt) : 0.f;
    changed_frac = cnt ? static_cast<float>(changed) / static_cast<float>(cnt) : 0.f;
}

// ---------------------------------------------------------------------------
// 合成 t 时刻帧：双向 warp + 遮挡感知加权。流场在主解算层分辨率，
// 合成在全分辨率，流按比例缩放；三通道共用同一流场与权重。
// ---------------------------------------------------------------------------
void synth_rgb(HdifyFlowContext* ctx,
               const uint8_t* in0, const uint8_t* in1,
               int w, int h, int stride, float t,
               uint8_t* out, int out_stride) {
    const TierParams& tp = ctx->params();
    const Flow& f01 = ctx->dir01.dense;
    const Flow& f10 = ctx->dir10.dense;
    const float sx = static_cast<float>(w) / f01.w;  // work -> full 缩放
    const float sy = static_cast<float>(h) / f01.h;

    parallel_rows(h, ctx->threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            uint8_t* ro = out + static_cast<size_t>(y) * out_stride;
            for (int x = 0; x < w; ++x) {
                float wx = x / sx, wy = y / sy;
                float fx01, fy01, fx10, fy10;
                sample4_f(f01.fx.data(), f01.fy.data(),
                          f10.fx.data(), f10.fy.data(),
                          f01.w, f01.h, wx, wy, fx01, fy01, fx10, fy10);
                // 两向平均位移，符号统一为 0->1，换算到全分辨率像素
                float dx = 0.5f * (fx01 - fx10) * sx;
                float dy = 0.5f * (fy01 - fy10) * sy;
                float src0x = x - t * dx,       src0y = y - t * dy;
                float src1x = x + (1.f - t) * dx, src1y = y + (1.f - t) * dy;
                // 遮挡权重：一致性误差在各自源位置采样，误差大的一侧降权
                float e0 = sample_bilinear_f(ctx->err01.data(), f01.w, f01.h,
                                             src0x / sx, src0y / sy);
                float e1 = sample_bilinear_f(ctx->err10.data(), f01.w, f01.h,
                                             src1x / sx, src1y / sy);
                float w0 = (1.f - t) * exp_neg_err(e0) + 0.02f;
                float w1 = t * exp_neg_err(e1) + 0.02f;

                bool use_cubic = false;
                if (tp.synth_mode == 2) {
                    use_cubic = true;
                } else if (tp.synth_mode == 1) {
                    // Standard：流场局部梯度小（运动平滑）时双三次保锐，
                    // 梯度大（运动边缘）时退回双线性防振铃/鬼影。
                    float gx = sample_bilinear_f(f01.fx.data(), f01.w, f01.h,
                                                 wx + 1, wy) - fx01;
                    float gy = sample_bilinear_f(f01.fy.data(), f01.w, f01.h,
                                                 wx, wy + 1) - fy01;
                    use_cubic = std::fabs(gx) + std::fabs(gy) < 0.35f;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    float v0, v1;
                    if (use_cubic) {
                        v0 = sample_rgb_catmull(in0, w, h, stride, ch, src0x, src0y);
                        v1 = sample_rgb_catmull(in1, w, h, stride, ch, src1x, src1y);
                    } else {
                        v0 = sample_rgb_bilinear(in0, w, h, stride, ch, src0x, src0y);
                        v1 = sample_rgb_bilinear(in1, w, h, stride, ch, src1x, src1y);
                    }
                    float v = (v0 * w0 + v1 * w1) / (w0 + w1);
                    ro[x * 3 + ch] =
                        static_cast<uint8_t>(clampf(v + 0.5f, 0.f, 255.f));
                }
            }
        }
    });

    // Pro 高频补偿：高频量限幅后叠加，避免光晕。
    if (tp.detail_strength > 0.f) {
        const int row_bytes = w * 3;
        ctx->blur_tmp.resize(static_cast<size_t>(row_bytes) * h);
        for (int y = 0; y < h; ++y) {
            std::memcpy(ctx->blur_tmp.data() + static_cast<size_t>(y) * row_bytes,
                        out + static_cast<size_t>(y) * out_stride,
                        static_cast<size_t>(row_bytes));
        }
        const uint8_t* src = ctx->blur_tmp.data();
        parallel_rows(h, ctx->threads, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                int yu = std::max(y - 1, 0), yd = std::min(y + 1, h - 1);
                uint8_t* ro = out + static_cast<size_t>(y) * out_stride;
                for (int x = 0; x < w; ++x) {
                    int xl = std::max(x - 1, 0), xr = std::min(x + 1, w - 1);
                    for (int ch = 0; ch < 3; ++ch) {
                        auto px = [&](int xx, int yy) -> int {
                            return src[static_cast<size_t>(yy) * row_bytes +
                                       xx * 3 + ch];
                        };
                        int blur = (px(xl, yu) + 2 * px(x, yu) + px(xr, yu) +
                                    2 * px(xl, y) + 4 * px(x, y) + 2 * px(xr, y) +
                                    px(xl, yd) + 2 * px(x, yd) + px(xr, yd)) >> 4;
                        float hf = clampf(static_cast<float>(px(x, y) - blur),
                                          -18.f, 18.f);
                        ro[x * 3 + ch] = static_cast<uint8_t>(clampf(
                            px(x, y) + tp.detail_strength * hf + 0.5f, 0.f, 255.f));
                    }
                }
            }
        });
    }
}

int resolve_threads(int requested) {
    if (requested > 0) return std::min(requested, 64);
    unsigned cores = std::thread::hardware_concurrency();
    int auto_t = cores > 1 ? static_cast<int>(cores) - 1 : 1;
    return std::max(1, std::min(8, auto_t));
}

}  // namespace

// ---------------------------------------------------------------------------
// 公开 API
// ---------------------------------------------------------------------------
HdifyFlowContext* hdify_flow_create(const HdifyFlowConfig* config) {
    HdifyFlowConfig cfg{1, 0};
    if (config) cfg = *config;
    if (cfg.tier < 0 || cfg.tier > 2) return nullptr;
    HdifyFlowContext* ctx = new (std::nothrow) HdifyFlowContext();
    if (!ctx) return nullptr;
    ctx->config = cfg;
    ctx->threads = resolve_threads(cfg.threads);
    return ctx;
}

void hdify_flow_destroy(HdifyFlowContext* context) { delete context; }

int hdify_flow_interpolate(HdifyFlowContext* context,
                           const uint8_t* in0, const uint8_t* in1,
                           int width, int height, int stride,
                           float timestep,
                           uint8_t* out, int out_stride) {
    if (!context || !in0 || !in1 || !out) return -1;
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) return -2;
    if (stride < width * 3 || out_stride < width * 3) return -3;
    if (!std::isfinite(timestep)) return -4;
    const float t = clampf(timestep, 0.f, 1.f);

    // 边界时刻精确复制对应帧（不做任何重采样）。
    if (t <= 0.f) {
        copy_rgb(in0, width, height, stride, out, out_stride);
        return 0;
    }
    if (t >= 1.f) {
        copy_rgb(in1, width, height, stride, out, out_stride);
        return 0;
    }
    // 两帧逐像素相同：任意时刻都等于原帧。
    if (frames_identical(in0, in1, width, height, stride)) {
        copy_rgb(in0, width, height, stride, out, out_stride);
        return 0;
    }
    // 尺寸过小无法可靠估计光流：退化为交叉淡化。
    if (width < 16 || height < 16) {
        crossfade_rgb(in0, in1, width, height, stride, t, out, out_stride);
        return 0;
    }

    extract_luma(in0, width, height, stride, context->luma0);
    extract_luma(in1, width, height, stride, context->luma1);

    float mad, changed_frac;
    luma_diff(context->luma0.data(), context->luma1.data(),
              width, height, mad, changed_frac);

    // 疑似硬切：复制时间上更近的一帧，避免鬼影混合。
    if (mad > 28.f && changed_frac > 0.55f) {
        if (t <= 0.5f) copy_rgb(in0, width, height, stride, out, out_stride);
        else           copy_rgb(in1, width, height, stride, out, out_stride);
        return 0;
    }
    // 近静止/均匀淡变：交叉淡化，避免光流噪声抖动。
    if (mad < 0.75f) {
        crossfade_rgb(in0, in1, width, height, stride, t, out, out_stride);
        return 0;
    }

    compute_flow(context, context->dir01,
                 context->luma0.data(), context->luma1.data(), width, height);
    compute_flow(context, context->dir10,
                 context->luma1.data(), context->luma0.data(), width, height);
    fb_error(context->dir01.dense, context->dir10.dense, context->err01);
    fb_error(context->dir10.dense, context->dir01.dense, context->err10);
    synth_rgb(context, in0, in1, width, height, stride, t, out, out_stride);
    return 0;
}
