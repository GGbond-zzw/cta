# 历史偏度

策略 ID 为 historical_skewness_252d，权重 10%。

逐品种计算连续收盘价简单收益的 336 日无偏样本偏度，取负值。

除以 signal_scale 并截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。
