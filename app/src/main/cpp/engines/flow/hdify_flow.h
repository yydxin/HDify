// hdify_flow.h -- HDify 自研 CPU 双向光流补帧内核接口。
//
// 本模块为 HDify 自有实现：金字塔 patch 块匹配 + LK 亚像素精修 +
// 置信度加权稠密化/边缘感知平滑 + 前后向一致性遮挡加权双向 warp。
// 纯 C++17，无第三方依赖，不依赖任何上游 ABI。
//
// 输入/输出均为 RGB888（每像素 R,G,B 三字节，行优先），stride 为
// 每行字节数（须 >= width*3，可带行填充）。timestep 为两帧之间的
// 归一化时刻：0 = 第一帧，1 = 第二帧，中间值生成插值帧。
//
// 线程约定：单个 HdifyFlowContext 不可被多线程并发调用；不同
// context 之间互不共享状态，可并发使用。context 内部复用 scratch
// 缓冲，重复调用同分辨率帧时避免反复分配。
#pragma once

#include <cstdint>

struct HdifyFlowConfig {
    int tier;     // 0 = Lite（快）, 1 = Standard（均衡）, 2 = Pro（质量优先）
    int threads;  // <=0 表示自动（按硬件并发数，封顶 8）；>0 为指定线程数（封顶 64）
};

struct HdifyFlowContext;

// 成功返回 context，tier 非法或分配失败返回 nullptr。
// config 为 nullptr 时使用默认配置 {tier=1, threads=0}。
HdifyFlowContext* hdify_flow_create(const HdifyFlowConfig* config);

// 释放 context；传入 nullptr 安全。
void hdify_flow_destroy(HdifyFlowContext* context);

// 在 in0 与 in1 之间按 timestep 合成一帧写入 out。
// 返回 0 成功；负数表示参数错误（空指针、尺寸/stride 非法、
// timestep 非有限值）。timestep 会被 clamp 到 [0,1]，
// t<=0 精确复制 in0，t>=1 精确复制 in1。
int hdify_flow_interpolate(HdifyFlowContext* context,
                           const uint8_t* in0, const uint8_t* in1,
                           int width, int height, int stride,
                           float timestep,
                           uint8_t* out, int out_stride);
