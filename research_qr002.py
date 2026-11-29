"""QR-002 independent basis rank research, no exchange orders."""
import argparse, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import research as core

SPOT='https://data.binance.vision/data/spot/monthly/klines'
METHODS=['basis_reversion','basis_continuation']
def fetch_spot(sym, month, cache):
    name=f'{sym}-1h-{month}.zip'
    base=SPOT.replace('/monthly/','/daily/') if len(month)==10 else SPOT
    url=f'{base}/{sym}/1h/{name}'
    path=cache/'spot'/sym/name; path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        for i in range(4):
            try:
                r=requests.get(url,timeout=40); r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    if z.testzip() is not None: raise ValueError('CRC failed')
                path.write_bytes(r.content); break
            except Exception:
                if i==3: raise
                time.sleep(2**i)
    b=path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        names=[n for n in z.namelist() if n.endswith('.csv')]
        if len(names)!=1: raise ValueError(url)
        d=pd.read_csv(z.open(names[0]),header=None)
    if pd.isna(pd.to_numeric(d.iloc[0,0],errors='coerce')): d=d.iloc[1:]
    ts=pd.to_numeric(d.iloc[:,0],errors='raise').astype('int64')
    unit='us' if ts.min()>=10**14 else 'ms'
    if (ts>=10**14).any() != (ts>=10**14).all(): raise ValueError('Mixed timestamp unit')
    s=pd.Series(pd.to_numeric(d.iloc[:,1],errors='raise').to_numpy(dtype=float),index=pd.to_datetime(ts.to_numpy(),unit=unit,utc=True),name=sym)
    if s.index.has_duplicates or not np.isfinite(s).all() or (s<=0).any(): raise ValueError(url)
    return s.sort_index(),{'url':url,'sha256':hashlib.sha256(b).hexdigest(),'rows':len(s)}

def load_spot(start,end,cache):
    first=pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=10)
    last=pd.Timestamp(end,tz='UTC')-pd.Timedelta(hours=1)
    idx=pd.date_range(first,last,freq='h')
    months=pd.period_range(first.tz_localize(None),last.tz_localize(None),freq='M').astype(str)
    series={}; manifest=[]
    for sym in core.SYMBOLS:
        pieces=[]
        for month in months:
            s,m=fetch_spot(sym,month,cache); pieces.append(s); manifest.append(m)
        s=pd.concat(pieces).sort_index()
        if s.index.has_duplicates: raise ValueError(f'Duplicate spot timestamps {sym}')
        aligned=s.reindex(idx)
        # Recover from the official daily archive first; never fabricate a price.
        missing=aligned.index[aligned.isna()]
        for date in sorted(set(missing.strftime('%Y-%m-%d'))):
            try:
                daily,meta=fetch_spot(sym,date,cache)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code==404:
                    print('Daily archive absent',sym,date,flush=True); continue
                raise
            manifest.append(meta)
            aligned=aligned.combine_first(daily.reindex(idx))
        missing=aligned.index[aligned.isna()]
        print('Spot gaps',sym,len(missing),[str(t) for t in missing[:30]],flush=True)
        manifest.append({'symbol':sym,'missing_spot_hours':len(missing),'expected_spot_hours':len(idx),'missing_timestamps':[str(t) for t in missing]})
        if len(missing)/len(idx)>.01: raise ValueError(f'Spot missing >1% {sym}')
        series[sym]=aligned
        print('Loaded spot',sym,flush=True)
    return pd.DataFrame(series),manifest

def make_scores(p,spot):
    # Simultaneous hourly opens are observed before the next decision.
    basis=p.reindex(spot.index)/spot-1
    if np.isinf(basis.to_numpy()).any(): raise ValueError('Invalid basis')
    # 168 completed observations; signal at midnight uses previous 23:00.
    return basis.rolling(168,min_periods=168).mean()

def simulate(p,f,scores,start,end,method,bps):
    nav=100.; old=pd.Series(0.,index=p.columns); rows=[]; marked=[100.]
    days=pd.date_range(start,pd.Timestamp(end)-pd.Timedelta(days=1),freq='D',tz='UTC')
    for day in days:
        t=day+pd.Timedelta(hours=1); u=t+pd.Timedelta(days=1)
        s=scores.loc[day-pd.Timedelta(hours=1)]
        data_gap=bool(s.isna().any())
        w=pd.Series(0.,index=p.columns) if data_gap else core.weights(s,'funding_crowding' if method=='basis_reversion' else 'funding_continuation')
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
    p=pd.DataFrame(100.,index=idx,columns=core.SYMBOLS); f=p*0
    spot=p.div(1+np.arange(8)*.001,axis=1)
    scores=make_scores(p,spot)
    f.loc[f.index.hour.isin([0,8,16])]=np.arange(8)*.0001
    a,dd=simulate(p,f,scores,'2023-01-01','2023-01-05','basis_reversion',0)
    b,_=simulate(p,f,scores,'2023-01-01','2023-01-05','basis_continuation',0)
    c,_=simulate(p,f,scores,'2023-01-01','2023-01-05','basis_reversion',7)
    assert (a.net>0).all() and (b.net<0).all() and c.nav.iloc[-1]<a.nav.iloc[-1]
    assert dd<1e-8
    changed=spot.copy(); changed.loc['2023-01-01':]*=2
    x=make_scores(p,changed)
    assert np.allclose(x.loc['2022-12-31 23:00'],scores.loc['2022-12-31 23:00'])
    z,_=simulate(p,f,make_scores(p,p),'2023-01-01','2023-01-05','basis_reversion',7)
    assert np.allclose(z.net,0)
    gap=spot.copy(); gap.loc['2022-12-31 12:00',core.SYMBOLS[0]]=np.nan
    g,_=simulate(p,f,make_scores(p,gap),'2023-01-01','2023-01-05','basis_reversion',7)
    assert g.data_gap.all() and np.allclose(g.net,0)
    print('PASS QR002 synthetic direction, fees, no-lookahead, abstention, hourly equity, missing data',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--out',default='results_qr002'); args=parser.parse_args()
    core.self_test(); self_test()
    if args.self_test: return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    start,end='2023-01-01','2025-01-01'
    p,f,manifest=core.load(start,end,Path('cache'))
    spot,spot_manifest=load_spot(start,end,Path('cache'))
    scores=make_scores(p,spot)
    (out/'manifest.json').write_text(json.dumps(manifest+spot_manifest,indent=2))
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
