# BEATs 代码、权重与迁移策略

项目使用 Microsoft UniLM 的 BEATs PyTorch 实现，固定提交 `732d834db70ee0fc3886b4bcbcfb4ce7fb829be2`。代码与 MIT 许可证位于 `vendor/beats/`，上游的两个模块导入改为相对导入，以便作为项目内包加载。[上游实现与权重列表](https://github.com/microsoft/unilm/tree/732d834db70ee0fc3886b4bcbcfb4ce7fb829be2/beats)

基础权重是官方表格中的 BEATs_iter3+ (AS2M) 自监督预训练编码器。官方 OneDrive 链接连接超时，使用 Hugging Face 文件的同步镜像下载 361,499,833 字节的文件。独立托管条目给出相同的 SHA-256。加载只接受通过此 SHA-256 检查的权重，并使用 PyTorch 的 `weights_only=True`。[Microsoft 下载链接](https://1drv.ms/u/s!AqeByhGUtINrgcpke6_lRSZEKD5j2Q?e=A3FpOf)、[镜像原始条目](https://huggingface.co/lpepino/beats_ckpts/blob/main/BEATs_iter3_plus_AS2M.pt)、[独立交叉核验条目](https://huggingface.co/nsivaku/nithin_checkpoints/blob/main/BEATs_iter3_plus_AS2M.pt)

```text
models/beats/BEATs_iter3_plus_AS2M.pt
SHA-256 d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34
```

输入为 16 kHz 单声道，固定使用 3 秒音频窗口，短输入在右侧补零并用掩码忽略对应补齐 token。BEATs 提取 128 维 Kaldi filterbank，采用上游默认 25 ms 窗长、10 ms 帧移及上游归一化系数。对有效的编码器 token 取均值，得到分类向量。模型输出为未经概率校准的 softmax 分数。[BEATs 论文](https://proceedings.mlr.press/v202/chen23ag.html)

冻结迁移实验预先提取 Embedding，仅训练轻量分类头。部分微调实验以冻结迁移得到的分类头为起点，缓存并复用前 11 个 Transformer 块输出。训练更新第 12 块与分类头，前 11 块和跨块共享的位置偏置保持冻结。验证集 Macro F1 与验证损失决定各实验的最佳轮次，测试集复用固定的课程划分。重新训练后，参数与设备、时间及内存统计见 `results/experiments/beats.json` 和 `results/experiments/beats_partial.json`。

全参数方案使用同一官方编码器与冻结分类头。输入为 3 秒，BF16 混合精度，批量为 16。12 层均参与更新，首次优化器步骤确认全部 90,468,310 个参数获得梯度。检查点 `models/beats/beats_full.pth` 含编码器配置、完整权重和类别顺序，可独立加载。重新训练和评估后，记录见 `results/experiments/beats_full.json`、`results/beats_ablation.csv`。
