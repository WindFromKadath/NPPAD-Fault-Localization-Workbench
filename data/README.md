# 数据获取与来源记录

Stage 1 以清华大学核能与新能源技术研究院等发布的 NPPAD 为数据入口。基线候选是上游 Git 修订 `a8d54ed0ed2c037bd39938d51f46c8f0df94b002` 的 `Operation_csv_data/SGATR` 与 `Operation_csv_data/SGBTR`。如需匹配模拟工况、初始状态或时刻，核对同版本的 `NPPAD/` 原始记录、`Transient Report` 和变量字典。每条轨迹的最终纳入以来源审计为准。[数据论文](https://doi.org/10.1038/s41597-022-01879-1) · [固定修订](https://github.com/thu-inet/NuclearPowerPlantAccidentData/tree/a8d54ed0ed2c037bd39938d51f46c8f0df94b002)

## 本地目录

| 目录 | 用途 |
| --- | --- |
| `data/raw/NPPAD/` | 固定版本的原始文件和事件报告。读取时保留上游相对路径及文件完整性。 |
| `data/processed/` | 从原始轨迹导出的样本清单、特征或评测输入。记录衍生规则和上游校验值。 |
| `data/private/` | 本地补充资料或由原始记录导出的含内部信息的文件。 |
| `outputs/` | 逐轨迹预测、运行配置、指标和审计记录。 |

这些目录进入 Git 忽略规则。来源记录使用上游修订、相对路径和校验值。第三方 PDF 通过刊源链接获取。[论文入口](../docs/stage1/references.md) · [NPPAD 许可](https://github.com/thu-inet/NuclearPowerPlantAccidentData/blob/a8d54ed0ed2c037bd39938d51f46c8f0df94b002/LICENSE)

初始功率、严重度和同源轨迹的匹配信息用于审计与划分。原始变功率扩展保留为后续独立工况来源。[上游变功率扩展](https://github.com/thu-inet/NuclearPowerPlantAccidentData/tree/a8d54ed0ed2c037bd39938d51f46c8f0df94b002/Variable_Power_Data)
