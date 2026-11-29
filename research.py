"""QR-001: research only, no orders or credentials."""
import argparse, io, json, hashlib, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests

SYMBOLS=['BTCUSDT','ETHUSDT','BNBUSDT','SOLUSDT','XRPUSDT','ADAUSDT','DOGEUSDT','LINKUSDT']
BASE='https://data.binance.vision/data/futures/um/monthly'
METHODS=['funding_crowding','funding_continuation','momentum_control']

def fetch(symbol, kind, month, cache):
    path=(f'klines/{symbol}/1h/{symbol}-1h-{month}.zip' if kind=='klines' else f'fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip')
    url=f'{BASE}/{path}'; file=cache/path; file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        for i in range(4):
            try:
                r=requests.get(url,timeout=40); r.raise_for_status(); b=r.content
                with zipfile.ZipFile(io.BytesIO(b)) as z: assert z.testzip() is None
                file.write_bytes(b); break
            except Exception:
                if i==3: raise
                time.sleep(2**i)
    b=file.read_bytes()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        names=[n for n in z.namelist() if n.endswith('.csv')]
        if len(names)!=1: raise ValueError(f'Unexpected archive {url}')
        df=pd.read_csv(z.open(names[0]),header=None)
    if kind=='klines': a,c=0,1
    else: a,c=0,2 # calc_time, funding_interval_hours, last_funding_rate
    if pd.isna(pd.to_numeric(df.iloc[0,a],errors='coerce')):
        if kind=='fundingRate' and 'funding' not in str(df.iloc[0,c]).lower(): raise ValueError(f'Unknown funding schema {url}')
        df=df.iloc[1:]
    ts=pd.to_numeric(df.iloc[:,a],errors='raise').astype('int64')
    val=pd.to_numeric(df.iloc[:,c],errors='raise').astype(float)
    if not np.isfinite(val).all(): raise ValueError(f'Invalid values {url}')
    s=pd.Series(val.to_numpy(),index=pd.to_datetime(ts.to_numpy(),unit='ms',utc=True),name=symbol)
    if s.index.has_duplicates: raise ValueError(f'Duplicate timestamps {url}')
    return s.sort_index(), {'url':url,'sha256':hashlib.sha256(b).hexdigest(),'rows':len(s)}

def load(start,end,cache):
    first=pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=10); last=pd.Timestamp(end,tz='UTC')+pd.Timedelta(hours=1)
    months=pd.period_range(first.tz_localize(None),last.tz_localize(None),freq='M').astype(str)
    prices={}; rates={}; manifest=[]
    for sym in SYMBOLS:
        p=[]; f=[]
        for m in months:
            for kind, dest in [('klines',p),('fundingRate',f)]:
                s,meta=fetch(sym,kind,m,cache); dest.append(s); manifest.append(meta)
        prices[sym]=pd.concat(p).sort_index(); rates[sym]=pd.concat(f).sort_index()
        print('Loaded',sym,flush=True)
    idx=pd.date_range(first.floor('h'),last,freq='h')
    for sym in SYMBOLS:
        p=prices[sym]; f=rates[sym]
        if p.index.has_duplicates or f.index.has_duplicates: raise ValueError('Duplicate archive timestamps')
        prices[sym]=p.reindex(idx)
        if prices[sym].isna().any() or (prices[sym]<=0).any(): raise ValueError(f'Missing/nonpositive hourly prices {sym}')
        # Preserve timestamps, require events align to nearest hour within 1 minute.
        # Binance archive calc_time may differ from exact hour by milliseconds.
        rounded=f.index.round('h')
        if (abs(f.index-rounded)>pd.Timedelta(minutes=1)).any(): raise ValueError(f'Off-hour funding event {sym}')
        f.index=rounded
        if f.index.has_duplicates: raise ValueError(f'Duplicate rounded funding {sym}')
        f=f.loc[(f.index>=idx[0])&(f.index<=idx[-1])]
        if len(f)<2 or (f.index.to_series().diff().dropna()>pd.Timedelta(hours=8)).any() or f.index[0]-idx[0]>pd.Timedelta(hours=8) or idx[-1]-f.index[-1]>pd.Timedelta(hours=8):
            raise ValueError(f'Funding coverage gap > 8h {sym}')
        rates[sym]=f.reindex(idx,fill_value=0.)
    return pd.DataFrame(prices),pd.DataFrame(rates),manifest

def weights(scores,method):
    if scores.isna().any(): raise ValueError('Missing scores')
    rank=scores.sort_values(kind='stable'); w=pd.Series(0.,index=scores.index)
    # stable ties are deterministic; if every score equal, abstain
    if rank.iloc[0]==rank.iloc[-1]: return w
    low,high=rank.index[:2],rank.index[-2:]
    sign=-1 if method=='funding_crowding' else 1
    w.loc[high]=sign*.25; w.loc[low]=-sign*.25
    return w

def simulate(p,f,start,end,method,cost_bps):
    # Signal at 00 UTC uses observations strictly before 00. Execute at 01 UTC.
    # A daily fixed-notional holding; funding at start belongs to previous position.
    days=pd.date_range(start,pd.Timestamp(end)-pd.Timedelta(days=1),freq='D',tz='UTC')
    old=pd.Series(0.,index=p.columns); nav=100.; rows=[]
    cost=cost_bps/10000
    for day in days:
        t=day+pd.Timedelta(hours=1); u=t+pd.Timedelta(days=1)
        if method=='momentum_control':
            s=p.loc[day-pd.Timedelta(hours=1)]/p.loc[day-pd.Timedelta(days=7,hours=1)]-1
        else: s=f.loc[(f.index>=day-pd.Timedelta(days=7))&(f.index<day)].sum()
        w=weights(s,method); turnover=float((w-old).abs().sum()); a=p.loc[t]; b=p.loc[u]
        price_ret=float((w*(b/a-1)).sum())
        mask=(f.index>t)&(f.index<=u)
        # Funding notional estimated with hourly futures open, not exact mark price.
        funding=float((-(f.loc[mask]*p.loc[mask].div(a)).sum()*w).sum())
        close_cost=cost*float((w*b/a).abs().sum()) if day==days[-1] else 0.
        net=price_ret+funding-cost*turnover-close_cost
        if net<=-1: raise ValueError('Portfolio insolvent')
        nav*=1+net
        old=w*b/a/(1+net)
        rows.append({'day':day,'net':net,'price_pnl':price_ret,'funding_pnl':funding,'cost':cost*turnover+close_cost,'turnover':turnover,'nav':nav,'gross_exposure':float(w.abs().sum())})
    return pd.DataFrame(rows).set_index('day')

def summary(df):
    r=df.net; monthly=(1+r).resample('ME').prod()-1
    eq=np.r_[100.,df.nav.to_numpy()]; dd=eq/np.maximum.accumulate(eq)-1
    std=r.std(ddof=1); losses=-r[r<0].sum()
    return {'days':len(r),'total_pct':float((df.nav.iloc[-1]/100-1)*100),'monthly_geometric_pct':float(((df.nav.iloc[-1]/100)**(1/len(monthly))-1)*100),'monthly_positive_pct':float((monthly>0).mean()*100),'months_ge_5pct':int((monthly>=.05).sum()),'months':len(monthly),'max_drawdown_daily_pct':float(-dd.min()*100),'sharpe_annual_daily':float(r.mean()/std*np.sqrt(365)) if std>0 else None,'daily_profit_factor':float(r[r>0].sum()/losses) if losses>0 else None,'total_cost_pct_sum':float(df.cost.sum()*100)}

def self_test():
    idx=pd.date_range('2022-12-20','2023-01-05 01:00',freq='h',tz='UTC'); cols=SYMBOLS
    p=pd.DataFrame(100.,index=idx,columns=cols); f=p*0
    f.loc[f.index.hour.isin([0,8,16]),cols]=np.arange(8)*.0001
    w=weights(f.iloc[:100].sum(),'funding_crowding'); assert abs(w.sum())<1e-10 and abs(w.abs().sum()-1)<1e-10
    d=simulate(p,f,'2023-01-01','2023-01-05','funding_crowding',0)
    assert (d.net>0).all(),d
    e=simulate(p,f,'2023-01-01','2023-01-05','funding_crowding',7)
    assert e.nav.iloc[-1]<d.nav.iloc[-1]
    z=simulate(p,f*0,'2023-01-01','2023-01-05','funding_crowding',7); assert (z.net==0).all()
    f2=f.copy(); f2.loc['2023-01-03':]*=-1
    assert np.isclose(simulate(p,f2,'2023-01-01','2023-01-05','funding_crowding',0).net.iloc[0],d.net.iloc[0])
    print('PASS: weights, direction, fees, abstention, future-data isolation (synthetic only)')

def main():
    a=argparse.ArgumentParser(); a.add_argument('--self-test',action='store_true'); a.add_argument('--holdout',action='store_true'); a.add_argument('--out',default='results'); args=a.parse_args()
    self_test()
    if args.self_test:return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    splits=[('historical_holdout','2025-01-01','2026-01-01')] if args.holdout else [('development','2023-01-01','2024-01-01'),('validation','2024-01-01','2025-01-01')]
    # Fetch only needed date range; no holdout during default execution.
    p,f,manifest=load(splits[0][1],splits[-1][2],Path('cache'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); results=[]
    for split,start,end in splits:
        for method in METHODS:
            for fee in [7,14]:
                d=simulate(p,f,start,end,method,fee); name=f'{split}_{method}_{fee}bps'; d.to_csv(out/f'{name}_daily.csv')
                ((1+d.net).resample('ME').prod()-1).rename('return').to_csv(out/f'{name}_monthly.csv')
                results.append({'split':split,'method':method,'cost_bps_per_side':fee,**summary(d)})
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False); print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__': main()
