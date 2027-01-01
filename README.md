# 中国商品期货 CTA · V3.0

十因子日频信号，按过去 **243 个交易日**的单因子净收益波动率倒数分配预算。风险模型采用 Ledoit–Wolf 收缩相关矩阵，组合目标年化波动率为 10%。收益、风险和校准均按每年 243 个交易日计算。

![策略与南华商品综合指数的净值及回撤](docs/charts/nav.png)

|区间|时间加权年化收益|年化波动|零利率夏普|最大回撤|
|---|---:|---:|---:|---:|
|2013-01-04 至 2026-10-21|24.47%|10.43%|2.152|12.36%|
|2024 年起至截止日|21.18%|11.17%|1.776|7.01%|

3,348 个交易日，年度起始资金 5,000 万元，累计实际净损益 177,745,005.09 元。剔除年度重置资金流后连乘每日收益，得到表内时间加权指标。最大回撤连续跨年计算，2014-09-22 至 2015-01-14 从峰值回撤 12.36%，2015-07-03 恢复。2013—2023 用于开发，2024 年起已在研究中查看，窗口选择也参考了历史表现。回测不能保证未来收益。

[策略与参数](docs/strategy.md) · [账户报告](docs/account.html) · [南华基准报告](docs/benchmark.html) · [逐年绩效](results/diagnostics/annual_summary.csv) · [完整结果附件](https://github.com/GGbond-zzw/cta/releases/tag/v3.0)

请将 HTML 下载到本地打开。年度最大回撤和全周期连续回撤口径不同，逐年结果中的最大年内回撤为 9.36%。

## 离线复核

在仓库根目录使用 Python 3.11。下面的复核不需要米筐连接。仓库含冻结信号、每日预算、十列单因子净收益、组合账户、风险诊断和基准统计。

```shell
python -m pip install -r requirements.txt
python scripts/80_verify.py
python -m pytest tests -q
```

### 账户明细

从同一版本 Release 下载 12 个 ZIP 到仓库外的目录，先运行下列命令。校验通过后直接解压至仓库根目录。各包包含互不重叠的 results 子目录。单因子包按因子英文 ID 命名，可按需提取。解压后再运行离线复核会逐一核对已解压的单因子净收益。

```shell
python scripts/80_verify.py --assets ../downloads
python scripts/60_weights.py --assets ../downloads --output runs/weights
```

- annual_accounts.zip 包含 2013—2026 逐年组合账本和分钟执行审计。
- calibration.zip 包含 2012 预热至 2026 的校准账户。
- single-*.zip 包含十个固定 1 倍单因子的信号、持仓、成交、日收益与年度账本。为去除本机路径，附件重新编码了 Parquet，移除了旧运行控制与历史校验元数据。以 manifest/assets.json 为准。

## 从行情重建

需要另行提供有权限使用的行情快照、期货 bundle、分钟数据和南华基准。仓库未分发供应商原始数据和账号配置。[输入说明](docs/data.md) 列出具体要求。以下命令在空白的 runs 子目录生成结果，使用冻结的单因子收益计算的每日预算，不执行参数搜索。

```shell
python scripts/10_prepare_data.py --inputs ../inputs --stage-benchmark
python scripts/70_native_backtest.py --inputs ../inputs --candidate-parameters config/candidate_parameters.json --prepare-signals-only --output runs/signals
python scripts/80_verify.py --rebuilt runs/signals
python scripts/70_native_backtest.py --inputs ../inputs --candidate-parameters config/candidate_parameters.json --portfolio-signal-source runs/signals --factor-weights config/factor_weights.json --risk-variant guarded_lw_final_down3 --research-realized-target-cap40 --workers 4 --output runs/account
python scripts/80_verify.py --replay runs/account
```

若已从十个压缩包复算预算，可将最后一个账户命令中的 config/factor_weights.json 替换成 runs/weights/factor_weights.json。未下载附件时也可省略 60_weights.py 的 --assets 参数，直接从仓库内的日收益重建。

最后一个账户命令会先独立运行校准，再运行正式组合及报告。每次使用新的输出目录。单独运行引擎而省略上述策略开关不能复现本版本。
