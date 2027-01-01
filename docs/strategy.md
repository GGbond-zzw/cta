# 十因子与组合规则

## 正式参数簿

组合逐因子显式传入 config/candidate_parameters.json 的 members，和 config/ten.json 一致。因子包内的默认参数用于固定参考和依赖计算。不能用默认值替换正式参数。下表链接到每个因子的计算入口。

### [长周期收益偏态反转](../china_cta/factors/qualified/historical_skewness_252d/factor.py)

观察长期收益分布的不对称，反向表达修复假设。

`lookback=336` · `signal_scale=2.6757318388407483`

### [中长期相对动量](../china_cta/factors/qualified/xsmom_252_21/factor.py)

做多相对强者，做空相对弱者。

`lookback=234` · `skip=61` · `signal_scale=1.92103312183698`

### [近月主力期限溢价](../china_cta/factors/qualified/smoothed_close_carry/factor.py)

观察近月相对主力的价格溢价。

`smoothing_sessions=5` · `signal_scale=0.06206734757927381`

### [量变波动结构反转](../china_cta/factors/qualified/volume_burst_vol_reversal_60d/factor.py)

捕捉量变化与波动结构关联后的反向机会。

`smoothing_window=55` · `correlation_window=15` · `delta_window=30` · `volatility_mean_window=55` · `signal_scale=2.40152669668355`

### [平滑相对期限溢价](../china_cta/factors/qualified/cta_relative_carry/factor.py)

比较不同商品经波动调整和平滑后的相对期限溢价。

`v=20` · `smooth_com=180` · `min_days=15` · `scale=10.145250931237332`

### [波动调整期限溢价](../china_cta/factors/qualified/cta_vol_scaled_carry/factor.py)

衡量当日期限溢价相对于价格波动是否充分。

`v=15` · `min_days=30` · `scale=2.555918354536989`

### [标准化趋势强度变化](../china_cta/factors/qualified/cta_acceleration/factor.py)

同时观察趋势价差和波动分母共同引起的强度变化。

`f=32` · `k=8` · `v=26` · `scale=4.259930884743091`

### [趋势价差变化](../china_cta/factors/qualified/acc_price/factor.py)

单独观察快慢均线价差的变化。

`f=32` · `k=8` · `v=26` · `scale=5.861600963836215`

### [趋势波动分母变化](../china_cta/factors/qualified/acc_vol/factor.py)

观察波动变化如何放大或削弱原趋势强度。

`f=48` · `k=32` · `v=100` · `scale=10.590664618783787`

### [逆势放量减仓响应](../china_cta/factors/qualified/liquidation_conflict_factor/factor.py)

冲击后价格与九因子基线冲突且放量减仓时给出反向贡献。

`price_window=10` · `vol_window=40` · `event_life=3` · `shock_z=1.9874202973920212` · `price_scale=0.9141933587361357` · `scale=1.4247098980435973` · `volume_window=10` · `volume_scale=1.337048830700613` · `oi_window=1` · `oi_normalization=120` · `oi_scale=0.6214116135016529`

## 组合、风险与执行

1. 每个合格品种保留一个预算槽位。零信号、无效值和缺失记录对应预算留作现金。相对 Carry 的当日曲线及波动率须有效，过期值不参加当日中位数或强度统计。冲突因子沿用九因子等预算参考，不将滚动预算反向写入公式。
2. 固定 1 倍的单因子账户扣费后日收益作为风险代理。对每个因子取最近 243 个交易日的样本标准差乘 √243。取其倒数再除以所有倒数之和。2014-01-08 首次全部就绪，次一官方时段执行，此前各占 10%。就绪后有任一窗口无效则沿用上一完整预算。无额外平滑和单项上限。代理账户沿用各自资格条件和冲突参考，不能把代理损益相加作为实际账户归因。
3. 十个因子按预算合成品种净敞口。取 60 日历史估计 LW 收缩相关矩阵，10% 为软目标。正常风险倍数最高 20，保护状态最高 10。用自身预热账户的 250 日收益波动校准，校准系数上限 2，乘积封顶 40 后仅做一次非对称平滑，下降 3 日、上升 15 日。倍数作用于原始信号，不代表账户名义杠杆。
4. 收盘后形成信号，下一官方时段执行。初始窗口 15 分钟，排除未核实首分钟，按分钟成交量的 50% 向下取整，成交价按分钟收盘价加减 1 跳。余单继续，换月先核对旧仓及未确认开单。数据异常仅按白名单处理，另见 [特殊结算明细](../results/diagnostics/special_settlement_fills.csv)。
5. 每年重置资金，完整年度按年末收盘价结清并计手续费，豁免普通滑点和容量限制。2026 年截止日保留实际持仓。10% 目标并不保证实际波动或最大回撤不超过 10%。
