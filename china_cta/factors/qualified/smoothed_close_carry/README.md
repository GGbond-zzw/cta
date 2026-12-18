# 平滑收盘 Carry

策略 ID 为 our_close_carry_smooth5，权重 10%。

按到期日和合约代码选取比当日主力更早到期的首个存续合约。计算 (近月收盘价 / 主力收盘价 − 1) × 365 / 到期日间隔，取 5 日均值。缩放后绝对值小于 0.05 的信号置零。

除以 signal_scale 并截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。
