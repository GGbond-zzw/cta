# 成交量爆发波动反转

策略 ID 为 volume_burst_vol_reversal_60d，权重 10%。

按真实合约聚合成交量。A 为当日成交量除以前 20 日均量减 1，B 为简单收益 20 日与 60 日标准差之比。取 A 的 30 日差与 B 的 55 日均值的 15 日滚动相关系数，再取 55 日均值并反向。

除以 signal_scale 并截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。
