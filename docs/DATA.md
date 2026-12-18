# 私有输入

独立目录 ten_factor_private 保存九份标准化米筐 Parquet 快照，指纹见 config/input_hashes.json。continuous_prices 为前复权连续行情；contract_snapshots 为期限曲线与持仓快照；dominant_map 为主力映射；universe 和 mining_panel 为历史资格与面板。native_bars_44、native_bars_46 及对应 native_instruments_44、native_instruments_46 提供实际合约行情及元数据。年度池见 config/annual_pools.json。

账户复算需设置 CTA_RQALPHA_BUNDLE_PATH 指向匹配的本地期货 bundle，将 ../ten_factor_private/data/benchmarks 复制到仓库 data/benchmarks。分钟缓存目录 data/cache/opening_execution 可从现有项目复用，缺失时通过本机 rqdatac 读取。原始授权文件和凭证不在发布包内。其他电脑复算需另备相同快照，单独许可证无法替代。扩展样本需同步更新数据、年池与截止日。
