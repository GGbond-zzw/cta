# V2.1 运行说明

在根目录使用 Python 3.11，先安装 requirements.txt。只核验交付成果可直接运行最后两个入口。全量复算所需本地输入见 [DATA.md](DATA.md)。

~~~text
python scripts/10_prepare_data.py --inputs ../ten_factor_private --stage-benchmark
python scripts/60_rebuild_signals.py --inputs ../ten_factor_private --output runs/signals
python scripts/65_calibrate.py
python scripts/70_native_backtest.py --inputs ../ten_factor_private --output runs/replay --compact-calibration
python scripts/80_diagnosis.py
python scripts/90_report.py
~~~

10 校验标准化快照并复制基准，60 从公式生成并核对信号。65 使用已归档年度校准账本重算杠杆。70 默认重新生成信号、校准并执行正式账户。若仅运行第一遍，加 --calibration-only；随后同一命令去掉该标志并加 --resume 复用年度检查点。新实验必须使用新输出目录。80 核验交付账本和报告。90 读取归档日收益及图表生成离线 HTML，保留原始 Word。独立南华对照使用 scripts/compare_nanhua_indices.py --help。
