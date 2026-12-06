# Stage 5 完整复测与独立工况泛化

Stage 5 延续 Stage 4 的测点级定位。冻结的组件包括 86 通道白名单、已有尺度下限、V-E5-LagCap、153 边 A7 长窗图、R4 规则及严格单变量真值定义。冻结版本和输入摘要见 [protocol.json](../../src/stage5/protocol.json)。

[12 类完整复测与收尾报告](closeout.md) · [独立变功率结果](results.md) · [川大对齐量表](sichuan-scorecard.md) · [12 类 Train／Dev／Test 全量复测](full-replay.md) · [参考论文对齐](literature-alignment.md)。

## S5.0 队列与隔离

- **主要队列**为清华上游变功率扩展的全部 12 条轨迹。事故组为 LOCA、RW、SGATR、SGBTR 在升功率和降功率下各 1 条。对照组为 4 条正常变功率轨迹。按 4 种功率路径标记工况组。样本来自同一仿真器和已知事故类型，可以验证工况迁移。
- **独立 FLB 队列**沿用相同入口，须在运行前确定来自未查阅的新轨迹，并提供同时期非 FLB 工况，尤其是可能造成壳内温压响应的相似故障和正常负荷变化。现有 100 条静态 FLB 已参与规则设计，全部从独立 FLB 验收排除。
- **审计**验证上游 MDB 和事件报告的 SHA-256，逐例验证原始文件和导出 CSV。用相同 86 通道和时间序列计算序列签名，对照冻结的 1,217 条静态清单，拒绝相同文件或完全相同的完整序列。保留原始采样，检测到非 10 秒间隔时重置在线参考窗。哈希审计检测完整重复，工况独立性还需依赖生成记录和数据使用历史。

## S5.1 检测定位与对照

用过去连续 10 点按通道拟合局部线性趋势，按残差标准差与 Stage 4 冻结尺度下限的较大值归一化。任一通道连续两点绝对残差达到 3σ 时报警。时间戳用于识别间隔，报警仅读取当时已取得的数据。报警以第一点为锚，第二点确认，待锚点起连续 6 点到齐后输出定位。主口径仅读取测量值。注入时刻用于主口径评分和两项回顾性对照的切窗。

| 评测口径 | 用途 |
| --- | --- |
| 首次报警 | 主口径。注入前报警、超过注入后 60 秒才确认、未触发或定位失败均计入端到端未命中 |
| 注入后首次报警 | 回顾性定位诊断。量化前置误报与后续真实事故响应的区别 |
| 已知注入后首采样 | 回顾性时间对照。使用同一残差预处理和定位窗 |

每个窗口配对比较 **无图、无图＋R4、A7、A7＋R4**。四臂均使用原排序器的共同物理角色先验。记录严格 Hit@1、Hit@3、事故级端到端命中、正常轨迹报警数、报警确认与定位可用时刻，以及所有完整报警窗的 R4 触发情况。变功率队列只有两个事故工况组，按病例报告配对差异和分母。单组命中差用于描述观察到的增益。R4 独立正例验收要求有新 FLB 轨迹，正例或有代表性的相似负例缺失时明确标记证据不足。

## 复跑

先按 Stage 2–4 流程准备本地冻结资产。导出依赖 PowerShell 7 和已安装的 Windows Microsoft Access ODBC 驱动。已按约定导出的 CSV 可直接交给标准库 Python 入口。

~~~~powershell
pwsh -NoProfile -File src/stage5/export_variable_power.ps1 -OutputDir data/processed/stage5/variable-power
uv run --locked python -B src/stage5/run_generalization.py --study variable-power --manifest data/processed/stage5/variable-power/manifest.csv --source-root data/raw/NPPAD/Variable_Power_Data --out outputs/stage5/variable-power
uv run --locked python -B src/stage5/analyze_generalization.py --manifest data/processed/stage5/variable-power/manifest.csv --result outputs/stage5/variable-power/generalization_results.json
uv run --locked python -B src/stage5/run_stage5_closeout.py
uv run --locked python -B src/stage5/run_stage5_closeout.py --cohort full
uv run --locked python -B -m unittest discover -s src/stage5 -p "test_*.py"
~~~~

独立队列使用同行的取证文件和 CSV 清单。CSV 列为 TIME 加冻结的 86 个原单位测点。数据来源与映射工作应在评分前记录。清单字段如下：

| 字段 | 内容 |
| --- | --- |
| trace_id, group_id | 稳定轨迹标识与同源工况标识 |
| fault_code, onset_s | 冻结故障类、NORMAL 或 OTHER_NON_FLB。NORMAL 的注入时刻留空 |
| source_relpath, source_sha256 | 原始证据相对 --source-root 的路径及字节 SHA-256 |
| csv_relpath, csv_sha256 | 已映射 CSV 相对清单目录的路径及字节 SHA-256 |
| source_ref | 可追溯的数据版本或来源说明 |

~~~~powershell
uv run --locked python -B src/stage5/run_generalization.py --study external --manifest data/processed/stage5/external/manifest.csv --source-root data/raw/independent-flb --out outputs/stage5/independent-flb
~~~~

原始数据、派生测量 CSV 和逐例结果位于 Git 忽略目录。提交协议、运行代码、验收摘要和说明。连续监控中保留已发出的报警，便于复盘报警是否跨越真实事件起点。
