# 趋势加速度

策略 ID 为 cta_acceleration，权重 10%。

以 32 日和 128 日指数均线之差除以收盘价一阶差分的 26 日样本标准差，再减去 8 日前该值。两条均线均使用 adjust=True，至少观察各自跨度的交易日。

取可交易截面原始值绝对值均值，滞后一天，使用 252 日滚动均值（至少 60 日，不足时用至少 20 日的扩展均值）。原始值除以该基准和 scale，截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。
