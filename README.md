# video-sr — 480p 视频超分流水线（Real-ESRGAN + Real-CUGAN，tiled fp16 + TTA）

把低分辨率视频（如 480p）逐帧超分到 4K 级别（x4）的本地流水线：`ffmpeg` 解码管道 → 分块 fp16 CUDA 推理 → `ffmpeg` 编码回写，可选合入原音轨。

支持动漫/2D 动画与 3D 电影/真人实拍两类内容，内置质量优先（TTA 自集成）与速度优先两档模型。

## 特性

- **多模型统一入口**：Real-ESRGAN（anime_6b / animevideov3 / x4plus / x2plus / general_x4v3 + DNI 去噪融合）与 Real-CUGAN pro x4（conservative / no-denoise / denoise3x）
- **分块推理**：`--tile 384 --pad 16` 在 8GB 显存显卡上跑 4K 输出（3416×1424 / 4584×1920）仅占 0.2–4.3 GB 显存
- **TTA 自集成**：`--tta {0,2,4,8}` 对翻转/旋转的 2/4/8 个视角推理后平均，纯质量增益
- **音轨与编码**：`--audio` 直接拷贝原音轨，支持 `libx264` / `h264_nvenc` / `hevc_nvenc`
- **评测脚本**：`eval_compare.py` 流式抽帧计算 PSNR / SSIM 并生成并排放大对比图

## 目录结构

```
sr_video.py          主流水线（分块推理 + TTA + 编码）
arch.py              RRDBNet / SRVGGNetCompact 网络定义（与 Real-ESRGAN 权重严格对齐）
eval_compare.py      PSNR/SSIM + 局部放大对比图
download_models.sh   一键下载全部权重
models/cugan/        Real-CUGAN 推理代码（MIT），权重 pth 由下载脚本获取
ref_src/             参考用的 Real-ESRGAN 官方文件副本（BSD-3-Clause）
docs/                实测对比图
```

## 环境要求

- Python 3.10+，PyTorch（CUDA 版），`numpy`、`opencv-python`（`pip install -r requirements.txt`）
- `ffmpeg` / `ffprobe` 在 `PATH` 中
- NVIDIA GPU（测试环境 RTX 5060 Laptop 8GB，torch 2.11+cu130，fp16）

```bash
pip install -r requirements.txt
bash download_models.sh        # 下载权重到 models/（约 175 MB）
```

> 注意：`models/*.pth` 与 `models/cugan/*.pth` 不随仓库提交，已放在 [Release v1.0.0](https://github.com/tomorrozy/video-sr/releases/tag/v1.0.0) 中，`download_models.sh` 会自动从 Release 下载到正确位置；该 Release 另附两个 10 秒成品演示视频。

## 成品演示（Release v1.0.0 附件）

| 文件 | 内容 | 参数 |
|---|---|---|
| `demo_anime_cugan_conservative_tta4_480p_to_4k.mp4` | 《Hero》（CC-BY 4.0）44–54s，1146×480 → 4584×1920，含音轨 | `--model cugan_conservative --tile-mode 2 --tta 4` |
| `demo_liveaction_x4plus_tta4_480p_to_4k.mp4` | 《Tears of Steel》（CC-BY 3.0）300–310s，854×356 → 3416×1424，含音轨 | `--model x4plus --tile 384 --pad 16 --tta 4` |

素材仅作超分效果演示，署名：Hero © Blender Studio；Tears of Steel © Blender Foundation | mango.blender.org。

## 快速开始

质量优先推荐参数（实测见下文）：

```bash
# 动漫 / 2D 动画：Real-CUGAN pro conservative + TTA4
python sr_video.py --input 源480p.mp4 --output 输出4K.mp4 \
  --model cugan_conservative --tile-mode 2 --tta 4 \
  --codec libx264 --crf 17 --audio 音轨.m4a

# 3D 电影 / 真人实拍 + 特效：RealESRGAN_x4plus + TTA4
python sr_video.py --input 源480p.mp4 --output 输出4K.mp4 \
  --model x4plus --tile 384 --pad 16 --tta 4 \
  --codec libx264 --crf 17 --audio 音轨.m4a
```

速度优先/干净画面备选：

```bash
# 通用实拍：最快，全息 UI/文字等平面图形区最干净（可选 --denoise 0.5 更稳）
python sr_video.py --input 源480p.mp4 --output 输出4K.mp4 \
  --model general_x4v3 --tile 384 --pad 16 --codec h264_nvenc --crf 21

# 动漫不带 TTA（约 2 倍速于 TTA4）
python sr_video.py --input 源480p.mp4 --output 输出4K.mp4 \
  --model cugan_conservative --tile-mode 2
```

### 参数说明

| 参数 | 说明 |
|---|---|
| `--model` | `anime_6b` `animevideo_v3` `x4plus` `x2plus` `general_x4v3` `cugan_conservative` `cugan_nodenoise` `cugan_denoise3x` |
| `--tile` / `--pad` | 分块大小 / 重叠边距；`0` 为整帧（更慢更占显存，不推荐）；默认 256，实测 384 更快 |
| `--tta` | 测试时增强视角数：`0` 关，`2` 水平翻转，`4` 四向，`8` 八向；耗时成正比，`8` 相比 `4` 几乎无额外收益 |
| `--denoise` | 仅 `general_x4v3`：1.0 原模型，越小越偏向 wdn 去噪权重（DNI 融合，官方做法） |
| `--tile-mode` | 仅 `cugan_*`：0 整帧 / 1–4 逐步省显存，8GB 卡推荐 `2` |
| `--codec` / `--crf` | `libx264`（crf 17 质量优先）或 `h264_nvenc`/`hevc_nvenc`（cq，如 21，约快 40%） |
| `--start` / `--duration` | 仅处理指定时间段；`--max-frames` 限制帧数 |
| `--audio` | 合入指定音频文件（`-c:a copy`） |
| `--fp32` | 无 CUDA 时用 CPU fp32 跑小样本 |

## 实测结果

测试素材（均为 CC 协议开放电影，10 秒片段，480p 输入，约 720p 参考）：

- **动漫**：《Hero》（CC-BY 4.0，Blender 开放电影），1146×480 @23.976fps → 参考 1280×536
- **3D 电影/实拍**：《Tears of Steel》（CC-BY 3.0），854×356 @24fps → 参考 1280×532（机器人 CG 合成镜头 + 人脸特写）

### 动漫片段（240 帧）

| 模型 | PSNR (dB) | SSIM | 端到端 fps | 峰值显存 |
|---|---|---|---|---|
| Lanczos 基线（2×） | 40.696 | 0.9870 | — | — |
| **cugan_conservative + TTA4** | **35.824** | **0.9797** | 0.63 | 4.24 GB |
| cugan_conservative | 35.637 | 0.9791 | 1.31 | 4.24 GB |
| animevideov3 | 34.212 | 0.9729 | 4.03 | 0.29 GB |
| cugan_nodenoise | 33.992 | 0.9729 | 1.53 | 4.24 GB |
| cugan_denoise3x | 33.671 | 0.9710 | 1.73 | 4.24 GB |
| anime_6b | 33.450 | 0.9672 | 1.11 | 3.07 GB |

### 3D/实拍片段（240 帧）

| 模型 | PSNR (dB) | SSIM | 端到端 fps | 峰值显存 |
|---|---|---|---|---|
| Lanczos 基线（1.5×） | 35.842 | 0.9534 | — | — |
| **x4plus + TTA4** | **30.418** | 0.9325 | 0.22 | 2.72 GB |
| x2plus | 30.958 | 0.9426 | 3.59 | 0.71 GB |
| general_x4v3 (denoise 0.5) | 30.882 | 0.9442 | 5.77 | 0.23 GB |
| general_x4v3 | 29.956 | 0.9346 | 5.58 | 0.23 GB |
| general_x4v3 + nvenc cq21 | 29.960 | 0.9349 | 7.82 | 0.23 GB |
| x4plus | 30.086 | 0.9271 | 0.83 | 2.72 GB |
| anime_6b（对照组） | 29.158 | 0.9144 | 2.11 | 2.69 GB |

注：GAN 类超分会重绘边缘，PSNR/SSIM 低于 Lanczos 属正常现象，观感提升看放大图；`docs/` 下的对比图：

![动漫人物线条放大对比](docs/hero_crops_left_zoom.png)

![实拍人脸放大对比](docs/tos_crops_face_final.png)

![机械细节放大对比](docs/tos_crops_robot_final.png)

### 结论（质量优先）

- **动漫/2D**：`cugan_conservative --tile-mode 2 --tta 4` — 线稿最干净，指标最高；`anime_6b` 在眼镜反光等细节处会过度锐化失真（对照组）
- **3D 电影/实拍特效**：`x4plus --tile 384 --pad 16 --tta 4` — 装甲纹理与金属细节最接近参考；若画面大量出现全息 UI/屏幕文字，`x4plus` 可能偶发伪文字，可换 `general_x4v3 --denoise 0.5`
- TTA 增益：动漫 +0.19 dB、实拍 +0.33 dB（耗时 ×4）；`--tta 8` 相比 4 几乎无额外收益
- `--tile 0` 整帧推理更慢且更占显存（实测 5.37 GB），保持分块

## 评测工具

```bash
python eval_compare.py --ref 参考720p.mp4 \
  --cand lanczos=out/lanczos.mp4 --cand model=out/sr.mp4 \
  --samples 16 --crops out/compare.png --crop-frame 120 --crop-box 0.60,0.08,0.80,0.50 --panel 380
```

流式抽帧（不占内存）计算亮度 PSNR / SSIM，并输出带标签的并排放大条带图。

## 局限

- 单帧超分，无多帧时序对齐（BasicVSR++/RealBasicVSR 等未集成），极端低码率下帧间细节会轻微闪烁
- GAN 重绘会产生合理但非真实的纹理；对文字、UI、全息图案等应降低重绘或改用更保守的模型
- 实测均在 10 秒片段上完成；全片耗时 = 帧数 ÷ 表中端到端 fps

## 参考的开源项目

- [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) — RRDBNet / SRVGGNetCompact 架构、分块推理、DNI 去噪权重融合（BSD-3-Clause）
- [bilibili/Real-CUGAN](https://github.com/bilibili/Real-CUGAN)（镜像：[wuzerun-888/Real-CUGAN](https://github.com/wuzerun-888/Real-CUGAN)）— Real-CUGAN pro x4 模型与 `upcunet_v3.py`（MIT）
- [XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR) — RRDBNet x2 的 pixel-unshuffle 入口实现
- [k4yt3x/video2x](https://github.com/k4yt3x/video2x)、[bloc97/Anime4K](https://github.com/bloc97/Anime4K) — 方案调研参考

## 许可

本仓库原创代码采用 MIT License。`arch.py` 的网络结构遵循 Real-ESRGAN 的 BSD-3-Clause；`models/cugan/` 下的代码遵循其自带 MIT LICENSE；`ref_src/` 为 Real-ESRGAN 官方文件副本，版权归原作者所有。
