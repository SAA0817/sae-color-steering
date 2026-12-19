# Offline P4 verification / P4 离线复核

Use Python 3 and NumPy already installed. Extract all files to a new folder and run from that folder. No account, network, GPU, model weights or training data are needed.

```text
python -B check_hashes.py
python -B selection_replay.py --data validation --lock lock.json --reference roles.json --seeds 1 2 3 4 5 6 --output-name selection-check.json
python -B summarize.py
python -B verify_effects.py
```

The first command verifies packaged hashes. The second independently recomputes 720 complete-panel selections from all 4,096 features and compares the saved reference. It writes selection-check.json and refuses to overwrite it. The third summarizes saved 200-split choices and held-out AUROCs for old and new SAE cohorts, verifies the shared permutations, and recomputes cross-panel AUROC from validation codes. It does not reselect every split or independently regenerate every stored held-out value. The fourth independently reconstructs margins and effects from 12,480 saved score vectors, checks 120 identity and six post-hook baseline comparisons, 120 true-recolor responses, 1,720 unique main edits and 14,400 mapped selection-scene instances. It recomputes W, B, mean effects, answer flips and scene-bootstrap intervals, comparing 349 numeric values with the saved independent reference.

The formal records contain only the minimum group metadata, candidate scores and labels needed for these calculations. Their bytes have been sanitized and rehashed for this package. These checks do not rerun model inference, verify original images or checkpoint training, establish GPU execution, or independently reconstruct intervention support, dose and hook behavior. The 20 overlapping three-SAE subset diagnostic and yellow position-pair example are not included in this replay. Scene intervals condition on the fixed dictionaries and validation panels. This package is not a replay of the complete study.

将文件解压到新目录，使用已安装的 Python 3 和 NumPy 执行上面的四条命令。依次核对文件哈希、重算 720 个完整面板选择、汇总已存的 200 轮分半并重算跨面板 AUROC、从保存的三问分数重算正式效果。正式记录仅保留必要字段并重新计算包内哈希。本包不含权重、原图、训练或模型前向，不能独立复核干预支持和剂量。20 个重叠子集与黄色位置配对不在本包复算范围内。场景区间以固定字典和面板为条件。
