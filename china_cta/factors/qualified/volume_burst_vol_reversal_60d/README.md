# volume_burst_vol_reversal_60d

## 公式和固定参数

`mean_60(corr_20(delta_20(volume_surprise_20), mean_60(volatility_ratio)))，方向 −1`

- 方向：`-1`；尺度：`0.3029101622490162`。
- 权威计算定义：`parameters.json` 中的 `expression_tree`，不解析说明字符串。
- `raw_factor = direction × evaluate(expression_tree)`；`signal = clip(raw_factor / scale, -1, 1)`。
- 不重新拟合方向、尺度或窗口。原始记录和历史一致性核验见 `provenance.json`。

## 输入与更新

`build(inputs)` 接收 `mining_panel` 和 `universe`，返回项目统一五列因子表。
价格为米筐 `pre + prev_close_ratio` 的连续 OHLC；量、额、持仓必须汇总全部当时存续真实月份合约，不能使用主力合约数据替代。
`mining_panel.attrs` 必须声明 `liquidity_scope=all_real_contracts_aggregated`、`adjust_type=pre`、`adjust_method=prev_close_ratio`。

量额变化为5期变化；surprise以此前20期均值为分母（先shift(1)）；标准差使用ddof=1。
所有算子要求完整窗口，不前填；近零除数（绝对值不大于1e-8）返回缺失。
请加载足够预热历史，不能只输入新的一天。新增行情后重新构建聚合面板，统一输入加载器会自动读取 `mining_panel.parquet`。

## 历史包

`signals.parquet` 仅保留作历史参考，运行时不读取、不拼接，也不作为缺失输入的回退。
旧文件的行数和SHA256放在 `parameters.json.historical_signal_reference`；共同历史核验不是对全部日期/品种的承诺。
构建命令及完整数据协议见 `docs/DATA.md`。
