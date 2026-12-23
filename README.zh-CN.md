# HDify（简体中文说明）

> 本文件为简体中文翻译说明。上游项目：[YuEx-DEV/HDify](https://github.com/YuEx-DEV/HDify)，作者 Yuuka（[@yuukaonlyone_](https://www.tiktok.com/@yuukaonlyone_)）。功能与构建方式以上游 README 为准。

HDify 是一款本地离线 AI 图片与视频增强工具，基于 Vulkan GPU 加速，提供 Android 与 Windows 桌面双端。所有 AI 处理均在本机 GPU 上完成，不上传云端、无需 API 密钥、无订阅。

## 主要功能

- **AI 图片放大**：使用 Real-CUGAN（适合插画与动漫）和 Real-ESRGAN（动漫与真实照片）将图片放大至 4 倍（4K），带前后对比滑杆与可调降噪等级。
- **AI 视频放大与 60 FPS 插帧**：使用 RIFE v4.6 插帧至 60/120 FPS，视频超分辨率最高 4K，支持 H.264 / H.265（HEVC）硬件编码。
- **背景移除工作室**：一键 AI 自动抠图、手动画笔（擦除与恢复）、魔术棒选色，含证件照背景预设（证件红、文凭蓝、影棚白等）。
- **智能视频压缩**：自适应码率减小 50–75% 文件体积，保持原始分辨率与清晰度。
- **媒体下载**：下载 TikTok、YouTube、Instagram、X（Twitter）、SoundCloud 的无水印视频与音频。
- **硬件基准测试**：实时检测 GPU 设备并测试 Vulkan 计算分块速度。

## 语言

应用内支持印尼语、English 与简体中文，可在「设置 → 语言」中切换，也可跟随系统语言。

## 仓库结构

```
├── app/                  # Android 应用源码（Kotlin、Android NDK、Vulkan NCNN）
├── hdify-windows/        # Windows 桌面应用（Electron、Node.js、FFmpeg）
├── gradle/ & gradlew     # Android 构建用的 Gradle Wrapper
├── install.bat           # 一键通过 ADB 安装调试 APK
└── sync_version.js       # 同步 Android 与 Windows 版本号
```

## 构建

### Windows 桌面端

要求：Windows 10/11（64 位）、Node.js v18+、支持 Vulkan 的 GPU。

```
cd hdify-windows
npm install
npm start
```

打包安装程序：`npm run dist`，产物在 `hdify-windows/dist/`。

### Android

要求：Android Studio（Ladybug / Koala 或更新）、Android SDK（API 26+）与 NDK 26+、支持 Vulkan 的 Android 8.0+ 设备。

```
./gradlew assembleDebug
```

## 致谢

- AI 神经网络模型来自开源项目 Real-CUGAN、Real-ESRGAN 与 RIFE 的 Vulkan NCNN 移植（作者 nihui）。
- 媒体处理由 FFmpeg 提供支持。
- 原作者：Yuuka。
