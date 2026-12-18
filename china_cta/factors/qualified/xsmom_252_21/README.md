# 截面动量

策略 ID 为 xsmom_252_21，权重 10%。

使用 P(t−56) / P(t−234) − 1，要求区间价格完整。当日可交易品种中取平均秩，将秩映射到 [−1,1]。

除以 signal_scale 并截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。
