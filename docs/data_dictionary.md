# 数据字典

| 字段 | 含义 |
|---|---|
| `sample_id` | 源文件名最后一段的课程样本编号。CSV 读取时按文本处理以保留前导零。 |
| `path` | 在项目内的样本相对于项目根目录。不在项目内的显式来源使用绝对路径。 |
| `label` | 规范化为小写的文件名首段。背景录音为 `nogun`。 |
| `distance` | 课程标注档位，保留后缀 `m`。背景录音为缺失值。 |
| `direction` | `center`、`front`、`back`、`left`、`right`，均来自课程标签。背景录音为缺失值。 |
| `official_split` | 数据发布者的训练或测试目录；本项目的验证部分来自官方训练目录。 |
| `sample_rate`、`channels`、`duration_s`、`bytes` | 从原文件观察到的采样率、声道数、按解码采样数计算的时长与字节数。 |
| `file_sha256`、`pcm_sha256` | 分别为 MP3 原始字节哈希和包含采样率、声道数、16-bit PCM 的解码内容哈希。 |
| `weapon_name` | Excel 初始游戏物品库中的对应名称。源表缺行时字段为空。 |
| `duration` | 预处理后保留的完整音频时长，供描述统计。 |
| `*_mean`、`*_std` | 逐帧声学特征的均值和总体标准差，供特征检索和模型输入。 |

`data/mappings/label_mapping.json` 按固定排序提供类别 ID 双向映射；各模型 checkpoint 记录自己的输出顺序。`data/mappings/weapon_mapping.json` 存放源类别与 Excel 名称的对应关系。JSON 的 `null` 表示当前 Excel 文件缺少对应条目。
