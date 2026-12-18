from pathlib import Path
import argparse,base64
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Build an offline report from the archived account')
parser.add_argument('--output',type=Path,default=root/'runs/十因子全周期与南华对照.html')
args=parser.parse_args()
if args.output.resolve().is_relative_to(root/'results'):
    raise ValueError('Protect the release archive')
d=root/'results'
x=pd.read_parquet(d/'account/daily.parquet')
t=pd.read_csv(next((d/'benchmark/validated').glob('*逐日收益.csv')),index_col=0,parse_dates=True)
assert x.index.equals(t.index) and not t.isna().any().any()
np.testing.assert_allclose(x.net_return,t.strategy,atol=1e-12)
table=[]
for label,f in [('全期',t),('开发期',t.loc[:'2023']),('已见测试期',t.loc['2024':]),*t.groupby(t.index.year)]:
    for key,name in [('strategy','十因子'),('benchmark','南华')]:
        r=f[key]
        v=(1+r).cumprod()
        dd=(1-v/v.cummax().clip(lower=1)).max()
        ret=v.iloc[-1]**(252/len(r))-1
        table.append([label,name,len(r),f'{ret:.2%}',f'{r.std()*252**.5:.2%}',f'{r.mean()/r.std()*252**.5:.2f}',f'{dd:.2%}',f'{ret/dd:.2f}'])
html='<meta charset="utf-8"><title>十因子策略与南华对照</title><style>body{max-width:1050px;margin:4% auto;font:16px/1.7 sans-serif;color:#123957}img,table{width:100%}td,th{padding:6px;text-align:right;border-bottom:1px solid #ddd}</style><h1>十因子等权 CTA · 10% 波动目标</h1>'
html+=f'<p>2013-01-04 至 2026-10-21，年度重置 5,000 万元，实际累计净损益 {x.net_pnl.sum():,.2f} 元。参考净值剔除年度现金流，回撤跨年连续计算。2026 为部分年度。</p>'
for name in ('nav','drawdown','annual'):
    html+='<img src="data:image/png;base64,'+base64.b64encode((root/'docs/charts'/(name+'.png')).read_bytes()).decode()+'">'
html+=pd.DataFrame(table,columns=['期间','序列','交易日','年化收益','年化波动','夏普','最大回撤','卡玛']).to_html(index=False)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(html,encoding='utf8')
