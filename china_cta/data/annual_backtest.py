"""Point-in-time annual membership for an after-close signal / next-session trade."""
import pandas as pd

def mask_annual_universe(universe,selected,calendar):
    out=universe.copy()
    dates=pd.DatetimeIndex(calendar).sort_values().unique()
    next_year=pd.Series(dates[1:].year,index=dates[:-1])
    years=pd.to_datetime(out.trading_date).map(next_year)
    allowed=set(zip(selected.holding_year.astype(int),selected.underlying_symbol.astype(str)))
    membership=pd.Series([(int(y),str(p)) in allowed if pd.notna(y) else False for y,p in zip(years,out.instrument)],index=out.index)
    out['eligible']=out.eligible.eq(True)&membership
    out.loc[~membership,'reason']='not_in_execution_year_pool'
    return out

def ensure_flat_sessions(exposures,calendar,start,end):
    """Create zero targets on empty sessions so old positions cannot linger."""
    if exposures.empty:
        raise ValueError('Cannot replay an entirely empty factor book')
    dates=pd.DatetimeIndex(calendar)
    dates=dates[(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end))]
    missing=dates.difference(pd.DatetimeIndex(exposures.trading_date.unique()))
    if not len(missing):return exposures
    template=exposures.iloc[0].to_dict()
    zeros=pd.DataFrame([dict(template,trading_date=d,capital_units=0.,source_tag='flat_session_marker') for d in missing])
    return pd.concat([exposures,zeros],ignore_index=True).sort_values(['trading_date','order_book_id']).reset_index(drop=True)
