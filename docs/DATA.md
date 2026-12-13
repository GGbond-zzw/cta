# 私有输入与复现条件

`config/input_hashes.json` 列出所需文件的 SHA-256。回测前检查快照和 bundle 中的四个关键文件。校验不一致时停止。

将下列文件放在 `--inputs` 指定目录的同一层级。输入快照约 207 MiB。

- `continuous_prices.parquet` 使用米筐主力前复权 prev_close_ratio。`dominant_map.parquet` 为实际主力映射。
- `contract_snapshots.parquet` 为真实合约收盘快照。`mining_panel.parquet` 提供实际合约聚合量价。`universe.parquet` 为当期可交易池。五张表来自原研究目录 `results/frozen_holdout_combo_20261204/inputs`。
- `native_bars_44.parquet` 与 `native_instruments_44.parquet` 来自 `results/native_robust_150_20261204/market_cache`。46 版本来自 `results/frozen_holdout_combo_20261204/market_cache`。截至 2023 年优先使用 44 版本，之后衔接 46 版本，按交易日和合约去重。
- `pools.json` 为 `results/annual_share_counts_20261203/analysis.json` 的 products 字段，按下一执行交易日所在年份处理预热期资格。

`--bundle` 指向完整米筐 RQAlpha bundle 目录。保留对应历史版本，勿在唯一快照上原位更新。仓库不分发这些文件，无需在代码中填写许可证。若只有在线米筐权限，本版没有从零重建历史快照的下载流程。
