# 相对 Carry

策略 ID 为 cta_relative_carry，权重 10%。

选择距到期超过 15 天的最近两份有效合约，年化价差除以 20 日对数收益年化波动率。按 com=180、adjust=True、至少 60 个观测指数平滑，减去当日可交易品种中位数。

取可交易截面原始值绝对值均值，滞后一天，使用 252 日滚动均值（至少 60 日，不足时用至少 20 日的扩展均值）。原始值除以该基准和 scale，截断至 [−1,1]。

[计算入口](factor.py) · [完整参数](parameters.json)

调用 build(inputs) 即可使用包内报告参数。统一输入由 china_cta.research.ten.prepare_inputs 准备。

当日曲线或波动率失效时，在截面中位数和强度统计之前屏蔽旧平滑值，保留历史 EWM 状态和现金槽。
