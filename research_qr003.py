"""QR-003: normalized executed order flow; no live orders."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import research as core

METHODS=['flow_continuation','flow_reversion']

def parse_volume(path,sym):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.endswith('.csv')]
        if len(names)!=1: raise ValueError(f'Unexpected archive {path}')
        d=pd.read_csv(z.open(names[0]),header=None)
    if d.shape[1]!=12: raise ValueError(f'Unexpected kline schema {path}')
    if pd.isna(pd.to_numeric(d.iloc[0,0],errors='coerce')):
        # Binance headers may be snake_case or human-readable.
        h=lambda i:str(d.iloc[0,i]).lower().replace('_',' ').strip()
        if 'quote' not in h(7) or 'volume' not in h(7) or 'buy' not in h(10) or 'quote' not in h(10) or 'volume' not in h(10):
            raise ValueError(f'Unexpected volume columns {path}')
        d=d.iloc[1:]
    ts=pd.to_numeric(d.iloc[:,0],errors='raise').astype('int64')
    idx=pd.to_datetime(ts.to_numpy(),unit='ms',utc=True)
    v=pd.to_numeric(d.iloc[:,7],errors='raise').to_numpy(dtype=float)
    b=pd.to_numeric(d.iloc[:,10],errors='raise').to_numpy(dtype=float)
    if idx.has_duplicates or not np.isfinite(v).all() or not np.isfinite(b).all() or (v<0).any() or (b<0).any() or (b>v+np.maximum(v*1e-9,1e-8)).any():
        raise ValueError(f'Invalid volume {path}')
    return pd.DataFrame({'total':v,'buy':np.minimum(b,v)},index=idx).sort_index()

def load_volume(index,cache):
    first=index[0]; last=index[-1]
    months=pd.period_range(first.tz_localize(None),last.tz_localize(None),freq='M').astype(str)
    total={}; buy={}
    for sym in core.SYMBOLS:
        chunks=[parse_volume(cache/f'klines/{sym}/1h/{sym}-1h-{m}.zip',sym) for m in months]
        d=pd.concat(chunks).sort_index()
        if d.index.has_duplicates: raise ValueError(f'Duplicate volume {sym}')
        d=d.reindex(index)
        if d.isna().any().any(): raise ValueError(f'Missing volume {sym}')
        total[sym]=d.total; buy[sym]=d.buy
        print('Loaded taker volumes',sym,flush=True)
    return pd.DataFrame(total),pd.DataFrame(buy)

def make_scores(total,buy):
    volume=total.rolling(24,min_periods=24).sum()
    delta=(2*buy-total).rolling(24,min_periods=24).sum()
    return delta.div(volume.where(volume>0))

def simulate(p,f,scores,start,end,method,bps):
    nav=100.; old=pd.Series(0.,index=p.columns); rows=[]; marked=[100.]
    days=pd.date_range(start,pd.Timestamp(end)-pd.Timedelta(days=1),freq='D',tz='UTC')
    for day in days:
        t=day+pd.Timedelta(hours=1); u=t+pd.Timedelta(days=1)
        s=scores.loc[day-pd.Timedelta(hours=2)]
        data_gap=bool(s.isna().any())
        w=pd.Series(0.,index=p.columns) if data_gap else core.weights(s,'funding_crowding' if method=='flow_reversion' else 'funding_continuation')
        turnover=float((w-old).abs().sum()); cost=bps/10000*turnover
        a=p.loc[t]; path=p.loc[t:u]; b=path.iloc[-1]
        funding_events=f.loc[t:u].copy(); funding_events.iloc[0]=0.
        funding_path=(-(funding_events*path.div(a)).mul(w)).sum(axis=1).cumsum()
        price_path=(path.div(a)-1).mul(w).sum(axis=1)
        hourly=1-cost+price_path+funding_path
        if (hourly<=0).any(): raise ValueError('Hourly marked equity insolvent')
        marked.extend((nav*hourly).tolist())
        close_cost=bps/10000*float((w*b/a).abs().sum()) if day==days[-1] else 0.
        net=float(hourly.iloc[-1]-1-close_cost)
        if net<=-1: raise ValueError('Portfolio insolvent')
        nav*=1+net; marked.append(nav)
        old=w*b/a/(1+net)
        rows.append(dict(day=day,net=net,price_pnl=float(price_path.iloc[-1]),funding_pnl=float(funding_path.iloc[-1]),cost=cost+close_cost,turnover=turnover,nav=nav,gross_exposure=float(w.abs().sum()),data_gap=data_gap))
    d=pd.DataFrame(rows).set_index('day')
    e=np.array(marked); dd=float(-(e/np.maximum.accumulate(e)-1).min()*100)
    return d,dd

def self_test():
    idx=pd.date_range('2022-12-20','2023-01-05 01:00',freq='h',tz='UTC')
    p=pd.DataFrame(100.,index=idx,columns=core.SYMBOLS)
    v=p*10; b=v.mul(np.linspace(.2,.8,8),axis=1)
    f=p*0
    f.loc[f.index.hour.isin([0,8,16])]=np.arange(8)*.0001
    scores=make_scores(v,b)
    assert np.allclose(scores.loc['2022-12-31 22:00'],np.linspace(-.6,.6,8))
    a,dd=simulate(p,f,scores,'2023-01-01','2023-01-05','flow_reversion',0)
    c,_=simulate(p,f,scores,'2023-01-01','2023-01-05','flow_continuation',0)
    e,_=simulate(p,f,scores,'2023-01-01','2023-01-05','flow_reversion',7)
    assert (a.net>0).all() and (c.net<0).all() and e.nav.iloc[-1]<a.nav.iloc[-1]
    assert dd<1e-8
    changed=b.copy(); changed.loc['2022-12-31 23:00':]=0
    assert np.allclose(make_scores(v,changed).loc['2022-12-31 22:00'],scores.loc['2022-12-31 22:00'])
    z,_=simulate(p,f,make_scores(v*0,b*0),'2023-01-01','2023-01-05','flow_reversion',7)
    assert z.data_gap.all() and np.allclose(z.net,0)
    print('PASS QR003 synthetic normalized delta, causal window, direction, fee, abstention, hourly equity',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--out',default='results_qr003'); args=parser.parse_args()
    core.self_test(); self_test()
    if args.self_test: return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    cache=Path('cache')
    p,f,manifest=core.load('2023-01-01','2025-01-01',cache)
    total,buy=load_volume(p.index,cache)
    scores=make_scores(total,buy)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[]
    for split,a,b in [('development','2023-01-01','2024-01-01'),('validation','2024-01-01','2025-01-01')]:
        for method in METHODS:
            for fee in [7,14]:
                d,dd=simulate(p,f,scores,a,b,method,fee)
                name=f'{split}_{method}_{fee}bps'
                d.to_csv(out/f'{name}_daily.csv')
                ((1+d.net).resample('ME').prod()-1).rename('return').to_csv(out/f'{name}_monthly.csv')
                rows.append(dict(split=split,method=method,cost_bps_per_side=fee,**core.summary(d),max_drawdown_hourly_open_pct=dd,days_abstained_data_gap=int(d.data_gap.sum())))
    s=pd.DataFrame(rows); s.to_csv(out/'summary.csv',index=False); print(s.to_string(index=False),flush=True)

if __name__=='__main__': main()
