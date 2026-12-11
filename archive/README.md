# 归档目录（Archive）

本目录用于收纳仓库根目录的早期实验脚本、一次性排查脚本、演示输出和本地备份文件，避免根目录杂乱，同时保留追溯记录：

- `legacy_matlab/`：早期 AirQuant / 气道掩膜合并与体素异常检查脚本（`AQ1.m`、`call_merge.m`、`mergeAirwayMasks.m`、`untitled2.m`、`untitled6.m`、`untitled7.m`），均无下游调用，实际批处理已迁移至 `AirQuant/batch_airway_quant.m` 与 `AirQuant/compute_airway_features.m`。
- `one_off_scripts/`：一次性数据排查或单次辅助脚本（`_inspect_2026_04_aq.py`、`inspect_2026_04_clinical.py`、`inspect_asthma_ids.py`、`combine_masks.py`、`copy_normalized.py`）。
- `demo_outputs/`：早期样例患者可视化 PDF（已由 `.gitignore` 忽略）。
- `backups/`：本地合并表备份文件（如 `.bak`，已由 `.gitignore` 忽略）。
