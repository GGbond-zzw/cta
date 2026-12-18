# V2.1 · 商品期货十因子等权 CTA · 10% 目标波动率

[彩色策略报告](docs/衍生品量化投资策略报告_商品期货十因子等权CTA策略_10%25波动目标_彩色图表版.docx) · [因子公式与参数](china_cta/factors/qualified/README.md) · [完整回测](results/) · [南华对照](results/benchmark/validated/) · [复算输入](docs/DATA.md)

2013-01-04 至 2026-10-21，共 3,348 个交易日。2013—2023 年单轮开发，2024 年起为已见测试期。每年以 5,000 万元重置，累计净损益 161,011,610.25 元。时间加权指标剔除年度现金流。

|区间|年化收益|年化波动|零利率夏普|最大回撤|
|---|---:|---:|---:|---:|
|全周期|23.26%|10.70%|2.01|10.22%|
|2024 年起|18.36%|11.36%|1.54|7.16%|

![策略与南华](docs/charts/nav.png)
![全周期回撤](docs/charts/drawdown.png)
![年度收益](docs/charts/annual.png)

## 核对报告数据

使用 Python 3.11，在仓库根目录运行。历史结果检查不需要登录米筐。

~~~text
python -m pip install -e ".[test]"
python scripts/80_diagnosis.py
python -m pytest tests -q
~~~

[运行流程](docs/PIPELINE.md) · [版本说明](RELEASE_NOTES.md) · [文件指纹](manifest/SHA256SUMS.txt)

## 交付目录

[策略设计](docs/STRATEGY.md) · [因子公式与参数](docs/FACTORS.md) · [交易规则](docs/BACKTEST.md) · [数据处理](docs/DATA.md) · [运行说明](docs/PIPELINE.md)

| 路径 | 用途 |
|---|---|
| china_cta/portfolio | 现金槽位、权重与净敞口 |
| china_cta/risk | 波动率估计和杠杆修正 |
| results/signals | 正式组合信号、槽位状态 |
| results/calibration | 2012 年起的预热及校准、最终杠杆 |
| results/account | 日账本、成交、持仓、年度统计、特殊成交 |
| results/annual_accounts | 2013—2026 年逐年撮合与风险明细 |
| results/benchmark | initial 初版和 validated 核验版 |
| results/diagnostics | 逐合约损益、过期曲线和方向诊断 |
| results/validation | 协议快照、校验记录及来源信息 |

原始回测产物保留历史来源路径以便核验，查找新位置请用 [路径对应表](manifest/result_paths.json)。正式版本入口使用 config/latest_strategy.json。不要将私有输入目录提交到仓库。
