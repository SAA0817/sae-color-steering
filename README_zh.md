# 换一批验证图，颜色特征的干预效果还能复现吗？

Junqi Mao · NYU Honors Machine Learning · Fall 2026

[英文首页](README.md) · [修订版完整报告 (EN)](docs/report/) · [PDF](docs/report/Junqi_Mao_Color_Features_Revised.pdf) · [公开结果汇总](results/) · [离线复核指南](docs/reproduction.md) · [原版课程中文归档 (`v1.0-archive`)](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/README.md)

这个实验使用 `Qwen2-VL-7B-Instruct` 第 7 个语言模型块（索引 6）的输出训练稀疏自编码器（SAE）。两位研究者用不同的示例图片，在同一个 SAE 里各自寻找代表“黄色”的特征，并对同一张未见过的测试图（橙色圆形）施加相同强度的正向干预。**两次干预产生的分数变化会一致吗？如果换一个随机种子重新训练 SAE，规则还有效吗？**

## 核心结论

- **单图范例（橙色圆形）**：未干预时，“黄色”在六色候选答案中占 **0.67%**（橙色占 99.23%）。在同一个 SAE（第 5 个训练种子）中，用“识别优先（规则 A）”在两组不同验证图上分别选出特征 `1613` 和 `752`——后者仅因在 29,376 对对象中少反序 1 对而胜出，却在全部 20 张黄色测试图上都给出更小的增益（橙色圆形上分别为 **2.59%** 与 **1.40%**，对数几率增益相差 `0.63`）。改为“对比优先（规则 C）”后，两组验证图选到同一特征 `1613`。
- **分数移动 vs 答案不变**：在 120 张测试场景的 **1,720** 次主干预中，**1,703** 次提高了目标色分数，但**没有一次**在所测强度下翻转首选答案；相比之下，直接把像素重着色为目标色在全部 **120/120** 张图上都翻转了答案。
- **跨验证集更稳，跨训练种子出现反转**：按六色等权计算同一张图上的效应绝对差均值（越小越稳定）：
  - **换验证图（同字典差距 `W`）**：在新训三颗种子（S4–S6）上，规则 C 将 `W` 从规则 A 的 `0.169` 降至 `0.017`（下降 90%，97.5% 配对场景区间 `[-0.176, -0.131]`）；在原三颗种子（S1–S3）上也从 `0.071` 降至 `0.024`。
  - **换训练种子（跨字典差距 `B`）**：两组种子结果**相反**——新三颗种子上规则 C 将 `B` 从 `0.433` 降至 `0.263`，但在原三颗种子上却从 `0.377` 升至 `0.424`。
  - **识别代价**：在 S4–S6 的跨面板事后检验中，规则 C 的平均识别 AUROC 从规则 A 的 `0.9986` 降至 `0.9849`。

![两种选特征规则在两组训练种子与两种变动来源下的效应差距](docs/report/agreement.png)

## 四阶段实验证据

| 阶段 | 核心问题 | 仓库内摘要 | 完整归档 (`v1.0-archive`) |
|---|---|---|---|
| E5 | 加强匹配特征是否朝目标色移动分数？ | [基线总结](research/baseline/reports/e5_results/summary.md) | [21 个原始分片](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/research/baseline/shards) |
| P1 | 重抽验证图换特征 vs 强制换第二名？ | [重选汇总](results/p1_reselection_verified.json) | [P1 完整结果](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P1) |
| P2 | 干预位置掩码 vs 解码方向哪个影响更大？ | [等量词元对照](results/p2_equal_results.json) | [P2 完整结果](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P2) |
| P3 | 五条预设排序规则在 240 张新图上的对比 | [英文汇总](results/p3_summary_en.md) · [W 指标图](results/p3_overview.svg) | [P3 完整回放包](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/replay/p3_effects) |
| P4 | 新增三颗训练种子后，全部六字典同台检验 | [五规则](results/p4_five_rules.csv) · [六种子](results/p4_six_seeds.csv) · [20 子集](results/p4_subsets.csv) | [P4 完整结果与 120 场景](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay) |

## 在 CPU 上复核结果

仓库跟踪的文件合计约 1.51 MiB，不含 `.git/` 和可选的归档缓存。浅克隆可跳过历史版本中的大文件。

`v1.0-archive` 标记精简前的[提交 `8047329`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db)。复现脚本按完整提交号下载[源码 ZIP](https://github.com/SAA0817/sae-color-steering/archive/8047329751785c05fe4d1e475d22128cb58266db.zip)，逐个核对文件的路径、大小和 SHA-256。即使 GitHub 重新压缩，文件内容仍可用[同一份清单](results/archive_member_manifest.json)核验。

```sh
git clone --depth 1 --single-branch --no-tags https://github.com/SAA0817/sae-color-steering.git
cd sae-color-steering
python -m pip install -r requirements.txt

# 快速复核无需下载归档。校验 8 份摘要和 3 个冻结文件，复算橙色圆范例并运行单元测试。
python -B scripts/verify.py

# 完整回放优先复用缓存。首次下载的是 GitHub 按提交 8047329 生成的源码 ZIP（约 32 MiB）。
# 逐一校验 321 个文件后复算 E5 和 P1–P4，包括全部 120 个 P4 场景。
python -B scripts/verify.py --fetch-archive
```

更多细节见 [复现说明](docs/reproduction.md)、[代码来源与 AI 协作声明](docs/provenance.md) 及 [研究模块说明](research/README.md)。
