# PUBG 游戏音频识别与武器管理

以课程提供的录音和 `Arms.xlsx` 为输入。桌面程序支持账号、武器资料库、个人库存、音频播放与可视化、模型识别、游戏距离档位、相似课程录音和识别历史。

## 从 GitHub 安装

使用 Python 3.11。私有仓库需要有访问权限的 GitHub 账号。安装 Git、GitHub CLI 和 Conda 后，在终端执行以下命令。已登录 GitHub CLI 的用户可跳过第一行。

```bash
gh auth login
gh repo clone Hmanfly/weapon_recognition_system
cd weapon_recognition_system
conda create -n weapon python=3.11 pip -y
conda activate weapon
python -m pip install -r requirements.txt
python scripts/restore_resources.py
python main.py
```

**首次恢复资源需要下载约 1.63 GB。** 脚本从 [私有 Release v1.0.0](https://github.com/Hmanfly/weapon_recognition_system/releases/tag/v1.0.0) 获取 7 个识别模型所需的权重、距离分类器及 2,195 段课程 MP3，在本机按 CSV 生成混淆矩阵图片。模型、音频和生成图片不进入 Git 历史。下载和校验完成后可离线使用 CPU 推理。

- 网络中断后重新运行恢复命令。脚本跳过已校验的文件，遇到内容不符的文件会停止，保留已有数据。
- 也可以从 Release 手动下载全部 5 个附件到同一目录，保留原文件名且无需解压。执行 `python scripts/restore_resources.py --from-dir "/path/to/assets"`，将路径换成该目录。
- 执行 `python scripts/restore_resources.py --check` 仅校验模型和录音。附件校验值见 [资源清单](configs/resources.json)，每段录音的校验值见 [数据清单](data/data_manifest.csv)。
- 桌面端默认从工程根目录找资源。如已配置本机 `.desktop-root`，直接运行 `python main.py` 继续沿用原目录。命令行 `--root` 可显式指定其他资源目录。

## 使用工作台

登录页底部和工作台左侧均可切换折光棱镜、余辉示波、朱砂黑胶三种界面皮肤。切换时会以当前页面为底进行渐隐，并沿界面扫过主题色光带，当前账号、录音和识别结果都会保留。程序会在当前设备上记住选择。

首次启动后通过界面注册账号。可从资料库向本账号库存添加武器。选择课程 MP3 后可试听、查看波形与频谱，并在识别页选用模型。最近结果会登记到该账号的识别历史。带录音路径的相似结果可从界面直接播放。

初始表有 6 条 PUBG 武器记录。游戏类别与射速从表格读取，旧资料库首次使用新版表格时会补齐空值。射速采用 [PUBG Database](https://pubg.gs/ballistics/) 和 [PUBG Search](https://www.pubgsearch.com/weapons) 的游戏内 RPM 数据，98K 对应 Kar98k，M16A4 使用点射组内射速。伤害等原有字段沿用课程数据。资料页可按名称、伤害或射速升序和降序排列，数值相同按名称升序，缺失值始终排在末尾。

导入或新增的信息、用户和历史保存在本机 SQLite 数据库。账号口令使用 Argon2id 哈希，界面密码框使用掩码。分类页面显示模型分数或加权投票占比。

可先在音频识别页选择 `原始音频文件/gun_sound_test/m4_50m_back_1492.mp3`，使用 BEATs 优化版检查 M416、50 m 和相似样本列表。应用只针对 PUBG 游戏课程录音，距离为离散的游戏标签。

## 工程目录

| 位置 | 用途 |
| --- | --- |
| [main.py](main.py)、[src/gui](src/gui) | 启动入口、PySide6 窗口、三款主题、波形与频谱 |
| [src/management](src/management)、[src/authentication](src/authentication) | 资料库、玩家库存和登录 |
| [src/services](src/services)、[src/retrieval](src/retrieval) | 推理、相似音频检索及历史记录 |
| [src/audio.py](src/audio.py)、[src/data.py](src/data.py) | 音频预处理、时频特征、固定数据划分 |
| [src/traditional_ml](src/traditional_ml)、[src/deep_learning](src/deep_learning) | KNN、SVM、CNN 和 BEATs 的训练与加载 |
| [src/evaluation](src/evaluation)、[results](results) | 模型评估代码、界面使用的指标表和矩阵数值 |
| [Arms.xlsx](Arms.xlsx)、[data](data)、[storage/embedding_index.npz](storage/embedding_index.npz) | 初始化武器表、特征表、分区清单、类别映射和检索索引 |
| [configs](configs)、[docs/data_dictionary.md](docs/data_dictionary.md) | 参数设置与数据字段 |
| [vendor/beats](vendor/beats)、[docs/beats_source.md](docs/beats_source.md) | BEATs 上游实现、许可证和权重来源 |

个人账号、库存及识别历史默认写入本机 `storage/app.sqlite3`。请勿将个人数据库、凭据或本机资源路径加入 Git。

## 测试

安装依赖后执行 `python -m pytest -q`。要在 macOS 或 Linux 上验证全部模型、音频、检索和界面流程，请先完成资源恢复，再执行以下命令。

```bash
QT_QPA_PLATFORM=offscreen COURSE_ARTIFACTS=1 CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m pytest -q
```

## 从头训练

Linux GPU 环境可在安装 `requirements.txt` 前运行 `python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128` 安装与训练环境对应的版本。Ubuntu 20.04 若缺少 Qt 依赖的 `libpulse.so.0`，可在已激活的 Conda 环境运行 `bash scripts/setup_ubuntu20_qt_audio.sh` 并重新激活环境。

以下命令在仓库根目录按顺序运行。重新训练会更新模型、特征、索引和评估数据，建议在单独的工作副本中操作。原有 CSV 供审计使用，训练特征直接从 MP3 计算。GPU 示例使用第 0 张可见显卡，请根据实际分配调整。

```bash
OPENBLAS_NUM_THREADS=1 python -m src.data split
OPENBLAS_NUM_THREADS=1 python -m src.data features
OPENBLAS_NUM_THREADS=1 python -m src.data plots
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.traditional_ml.train

GPU_ID=0
CUDA_VISIBLE_DEVICES="$GPU_ID" bash scripts/run_single_gpu.sh

CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m src.retrieval.similarity_search
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m src.evaluation.evaluate
```

BEATs 权重来源及校验值见 `docs/beats_source.md`。默认单卡脚本依次执行 CNN 无增强、CNN 增强、BEATs 冻结编码器、末层微调与全参数微调。已有固定分区、官方权重和冻结分类头时，可单独执行全参数实验。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.deep_learning.train_beats \
  --variant full --device cuda --amp --full-batch-size 16
```

三种 BEATs 方案使用同一官方权重与 3 秒输入。末层和全参数方案均由冻结分类头初始化。全参数实验使用 BF16，独立检查点为 `models/beats/beats_full.pth`。GPU 资源、批量大小、训练时长和精度分别记录在 `results/experiments/` 与 `logs/training/`。CUDA 的二维自适应平均池化反向计算可能产生小幅运行间差异，实际成绩取已保存的检查点。


### BEATs 优化实验

完成上面的训练并生成全参数基线预测表后，在同一固定划分上运行以下命令。每个训练进程只使用一张显卡，三个配方也可以分别在三张空闲卡上执行。训练批量为 16，输入为 3 秒，精度为 BF16。

```bash
for recipe in continue augmented balanced; do
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.deep_learning.beats.optimize "$recipe"
done
CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.deep_learning.beats.select_optimized choose
CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.deep_learning.beats.select_optimized test
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m src.evaluation.evaluate
```

`choose` 对单个检查点和预设等权平均方案按验证集准确率、Macro F1、交叉熵排序，写入 `results/beats_search/selection.json`。多个方案的参数可合并为一个独立检查点 `models/beats/beats_optimized.pth`。各组曲线、验证集对照表和固定测试集逐条变化保存在 `results/beats_search/`。在识别页选择“BEATs · 优化版”即可使用。
