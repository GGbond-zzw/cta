# 商品期货七因子等权 CTA

复现 2026 年 12 月 9 日《商品期货七因子策略报告》正文规范与简明附录版的连续账户。2013-01-04 至 2026-10-21 共 3,348 个交易日。全期属于回顾性研究，2024 年后的历史数据也已查看。

| 年化收益 | 年化波动 | 夏普 | 最大回撤 | 日均名义换手 |
|---:|---:|---:|---:|---:|
| 42.12% | 21.20% | 1.7652 | 23.91% | 53.18% |

## [七个独立因子包](china_cta/factors/qualified/README.md)

| 因子 | 策略 ID | 公式 | 参数 |
|---|---|---|---|
| [历史偏度](china_cta/factors/qualified/historical_skewness_252d/README.md) | historical_skewness_252d | [factor.py](china_cta/factors/qualified/historical_skewness_252d/factor.py) | [parameters.json](china_cta/factors/qualified/historical_skewness_252d/parameters.json) |
| [截面动量](china_cta/factors/qualified/xsmom_252_21/README.md) | xsmom_252_21 | [factor.py](china_cta/factors/qualified/xsmom_252_21/factor.py) | [parameters.json](china_cta/factors/qualified/xsmom_252_21/parameters.json) |
| [平滑收盘 Carry](china_cta/factors/qualified/smoothed_close_carry/README.md) | our_close_carry_smooth5 | [factor.py](china_cta/factors/qualified/smoothed_close_carry/factor.py) | [parameters.json](china_cta/factors/qualified/smoothed_close_carry/parameters.json) |
| [成交量爆发波动反转](china_cta/factors/qualified/volume_burst_vol_reversal_60d/README.md) | volume_burst_vol_reversal_60d | [factor.py](china_cta/factors/qualified/volume_burst_vol_reversal_60d/factor.py) | [parameters.json](china_cta/factors/qualified/volume_burst_vol_reversal_60d/parameters.json) |
| [相对 Carry](china_cta/factors/qualified/cta_relative_carry/README.md) | cta_relative_carry | [factor.py](china_cta/factors/qualified/cta_relative_carry/factor.py) | [parameters.json](china_cta/factors/qualified/cta_relative_carry/parameters.json) |
| [波动率归一化 Carry](china_cta/factors/qualified/cta_vol_scaled_carry/README.md) | cta_vol_scaled_carry | [factor.py](china_cta/factors/qualified/cta_vol_scaled_carry/factor.py) | [parameters.json](china_cta/factors/qualified/cta_vol_scaled_carry/parameters.json) |
| [趋势加速度](china_cta/factors/qualified/cta_acceleration/README.md) | cta_acceleration | [factor.py](china_cta/factors/qualified/cta_acceleration/factor.py) | [parameters.json](china_cta/factors/qualified/cta_acceleration/parameters.json) |

每个包都提供 build(inputs)、公式文件、报告参数和说明。平滑收盘 Carry 沿用旧仓库的 smoothed_close_carry 目录名。程序逐项核对包内参数与组合配置，发现差异会停止。

## 复现

在仓库根目录使用 Python 3.11 独立环境。先按[数据说明](docs/DATA.md)准备米筐研究快照和 RQAlpha bundle。代码包不含授权行情，单独克隆无法直接重放。

```powershell
python -m pip install -e ".[test]"
python scripts/70_native_backtest.py --inputs ../seven_factor_private --bundle ../china-cta/data/rqalpha_bundle_futures_smoke/bundle
python -m pytest tests -q
```

默认写入 `results/replay`。每次指定尚不存在的输出目录，避免覆盖历史结果。完整分析可复用同一入口。

```powershell
python scripts/70_native_backtest.py --singles --ablation --out-dir results/full
python scripts/80_diagnosis.py --run results/full
$env:SEVEN_OUTPUT = "results/full"
python -m pytest tests -q
```

完整命令使用与上方相同的默认数据位置。其他机器请显式指定 `--inputs` 和 `--bundle`，归因脚本也接受 `--inputs`。`--singles` 运行七个独立原始敞口账户，`--ablation` 逐个剔除因子并保持其余权重与基准杠杆不变。独立账户盈亏不能简单相加。

## 项目结构

- `config/seven.json` 保存参数、权重、日期和风险目标。
- `china_cta/factors/` 保存公共计算、因子构建和表达式树。`china_cta/research/seven.py` 准备公共输入并调用七个独立包。
- `china_cta/data/` 处理年度品种池与合约数据。`china_cta/formal_backtest/` 实现原生账户。
- `scripts/` 提供回测与归因入口。`tests/` 保存原报告数值基准及序列指纹。
- [计算口径与验证范围](docs/PIPELINE.md)说明如何比对结果。

历史参数搜索、候选筛选、强化学习和 Word 排版不在本版范围内。
