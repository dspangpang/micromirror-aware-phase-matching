# Micromirror-aware phase matching for projector-induced error correction in high-precision fringe projection profilometry

[English](README.md) · **简体中文**

Zhizhou Jia, Yu Zhang, Mengyang Ma, Yuetao Li, Shenzhen Lv, Qun Hao, and Shaohui Zhang

在条纹投影轮廓术中，当输入像素的位置与实际微镜中心不重合时，按输入像素位置赋相会使重建深度产生偏差。本文建立模型，描述这一位置错配如何通过三角测量传递到深度，并通过微镜中心赋相和四邻域相位匹配校正偏差。

如果你的研究使用了本仓库的代码或配套的 Blender/Cycles 仿真环境，请引用[本文（arXiv:2612.19703）](https://arxiv.org/abs/2612.19703)。[BibTeX](#引用)

![图 1. 输入像素与微镜中心的位置错配如何改变三角测量所用的投影光线](assets/figure1.jpg)

[按论文图表查找实验](experiments/README.md) · [Blender 仿真环境](experiments/BLENDER.md) · [实物数据下载](#实物数据下载) · [数值验证](source-data/README.md#numerical-checks)

## 安装与快速示例

克隆论文代码及其锁定版本的 Blender 仿真器。

```bash
git clone --recurse-submodules https://github.com/dspangpang/micromirror-aware-phase-matching.git
cd micromirror-aware-phase-matching
```

如果已经用 Git 克隆本仓库，在仓库根目录运行 `git submodule update --init --recursive` 即可取得指定版本。图 2 使用 `blender-sim/` 中的仿真器，表 1 只需实物实验 ZIP，在 CPU 上运行。

在 Linux 上使用 Python 3.10，从仓库根目录运行以下命令。每个示例都写入一个新的输出目录。各章节的命令用于计算论文图表对应的数值结果。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt -e ./code
python code/verify.py --output build/check
```

CPU 自检会验证相位恢复、三角测量和平面拟合，成功后输出 `PASS`。以下示例也在 CPU 上运行，生成图 5 中五种条纹方向的首帧灰度图和灰度剖面。

```bash
python experiments/section_4_2_1/figure5.py --output build/figure5
```

`first_frame.csv` 保存首帧灰度图的数据。在 `profiles.csv` 中，可以沿微镜中心的位置坐标（`s_over_T`）比较目标正弦曲线与两种赋相方式给出的灰度值。五个方向均取同一组 35 面微镜。三个 CSV 文件都保存在 `build/figure5/`。

## 复现图 2

使用 Blender 4.5.3 LTS 和 NVIDIA OptiX。将 `blender` 加入 `PATH`，或将 `BLENDER_BIN` 设为 Blender 可执行文件的路径。仓库已包含场景、平面模型和条纹参数。

```bash
python experiments/section_2_1/run.py --output build/figure2
```

完整流程使用浮点投影，每像元采样 2,048 次，渲染 432 帧线性相机图像，输出 `build/figure2/Figure2.pdf`、密集模型扫描表 `curves.csv` 和包含 112 组全区域比较的 `paired_112.csv`。仅从已发布的数据重绘图 2，可在 CPU 上运行 `python experiments/section_2_1/plot.py --output build/figure2-plot`。[基准工况、相机精度与数值核验](experiments/section_2_1/README.md)

## 复现表 1

在仓库根目录创建 `data/`，将[实物实验包](#实物数据下载)原样放入其中。命令直接读取 ZIP 中的原始相机帧、标定参数和掩膜（mask），在 CPU 上重建全部六个物体，再对其中三个量具进行拟合。复现表 1 只需这一个数据包。

```bash
python experiments/section_4_3_2/from_frames.py --data-root data/physical-experiments.zip --output build/measured
```

表 1 的两部分分别保存在 `build/measured/table1/table1.csv` 和同目录的 `table1_terraces.csv`。同一次运行还会输出图 3 的带符号残差和跨度、图 4 的按相机像素索引的点云和局部区域像素数，以及六个物体在两种方法下共同有效的像素掩膜。图 7 使用的原始评估区域（ROI）也包含在 ZIP 中。[量具拟合与表 1 核对](experiments/section_2_2_1/README.md) · [六个物体的重建流程与输出](experiments/section_4_3_2/README.md)

## 实物数据下载

| 数据包 | 内容与用途 |
| --- | --- |
| <!-- drive:physical-experiments.zip -->[physical-experiments.zip](https://drive.google.com/file/d/1srB4acS0oFmwnTz8qEKItecvUP9wvYID/view?usp=drivesdk)<!-- /drive --> · 496 MB | 用于表 1 及图 3、4、7。包含 288 张原始相机帧、相机原始分辨率下的 ROI 掩膜、量具标签、标定所得的几何参数、投影输入和采集配置。 |
| <!-- drive:physical-calibration.zip -->[physical-calibration.zip](https://drive.google.com/file/d/1Tqv8qOyaHoJ_39gAohz2NbVRzDLcfHUW/view?usp=drivesdk)<!-- /drive --> · 1.33 GB | 包含 10 个标定板位姿下的 430 张原始标定帧，以及帧顺序、采集配置和投影输入。[按标定视图整理原始帧](experiments/section_4_3_2/README.md#prepare-the-calibration-views) |

[数据包 SHA-256 校验值](experiments/archives.sha256)

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [`code/`](code/README.md) | 条纹生成、相位解码、三角测量和量具拟合的共用 Python 算法 |
| [`blender-sim/`](experiments/BLENDER.md) | 论文锁定的公开 Blender/Cycles 仿真器子模块及独立示例场景 |
| [`experiments/`](experiments/README.md) | 按论文章节组织的实验参数与复现命令 |
| [`source-data/`](source-data/README.md) | 论文数值表、验证记录和核验脚本 |

实物实验从 `data/` 读取下载的数据包，各复现命令将新结果写入 `build/`。仓库还包含[图 1 原理图](assets/figure1.jpg)和[重建测试](tests/)。

## 引用

```bibtex
@misc{jia2026micromirror,
  title         = {Micromirror-aware phase matching for projector-induced error correction in high-precision fringe projection profilometry},
  author        = {Jia, Zhizhou and Zhang, Yu and Ma, Mengyang and Li, Yuetao and
                   Lv, Shenzhen and Hao, Qun and Zhang, Shaohui},
  year          = {2026},
  eprint        = {2612.19703},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2612.19703},
  url           = {https://arxiv.org/abs/2612.19703}
}
```
