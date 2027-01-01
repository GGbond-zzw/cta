# 输入和复核边界

- ../inputs 根目录提供 config/input_hashes.json 所列米筐快照。每个 Parquet 的完整性由 10_prepare_data.py 校验。输入包括连续价格、主力映射、合约快照、品种池、日线和挖掘面板。哈希用于复核指定历史切片，不适用于更新后的行情。
- 将 CTA_RQALPHA_BUNDLE_PATH 设为含 futures.h5 的期货 bundle 目录。分钟缓存使用 data/cache/opening_execution，可将 CTA_MARKET_ROOT 指向另一份含该相对路径的本地目录。缺少行情时需要本机已授权的米筐连接。请勿把许可证、环境文件或原始数据提交到仓库。
- 基准为南华商品综合指数 NH0100.NHF，原始表注明 Wind 来源。按 config/benchmark.json 的 raw_file 和 normalized_file 在输入目录提供对应工作簿与标准化表。严格按账户交易日对齐，保留首日收益，不插值。基准仅用于报告。原始指数数据未随仓库发布。
- 离线权重复算使用 results/weights/factor_return_proxies.parquet，逐项账户来源映射见 config/factor_weights.json。组合复跑使用已验证的 daily_weights.parquet。若更新行情，需先更新全部单因子收益、就绪状态和每日预算，再重新校准。当前程序面向指定历史版本。

## 独立单因子运行

引擎提供固定 1 倍账户入口。例如运行中长期相对动量时，先备好与组合相同的行情及基准输入。

```shell
python scripts/70_native_backtest.py --inputs ../inputs --output runs/xsmom --candidate-parameters config/candidate_parameters.json --single-factor xsmom_252_21 --fixed-unit-exposure
```

单因子代理采用历史冻结参考，因子包自带 defaults 用于资格与冲突参考。独立研究结果应先与附件的 daily.parquet 对齐核验，再考虑用于更新，不可直接覆盖历史来源。正式权重用 60_weights.py 从归档净收益重建。
