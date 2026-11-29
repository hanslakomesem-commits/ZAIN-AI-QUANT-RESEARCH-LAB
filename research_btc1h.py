"""BTC-1H-001: simulation only; no orders or exchange credentials."""
import argparse, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import research as core
SYM='BTCUSDT'
METHODS=['trend_pullback','range_breakout','liquidity_sweep_proxy','flow_continuation','clock_baseline']
FIVE=pd.Timedelta(minutes=5)

def get_5m(month,cache):
    rel=f'klines/{SYM}/5m/{SYM}-5m-{month}.zip'
    url=f'{core.BASE}/{rel}'; p=cache/rel; p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        for k in range(4):
            try:
                r=requests.get(url,timeout=60); r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    if z.testzip() is not None: raise ValueError('CRC')
                p.write_bytes(r.content); break
            except Exception:
                if k==3: raise
                time.sleep(2**k)
    b=p.read_bytes()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        n=[x for x in z.namelist() if x.endswith('.csv')]
        if len(n)!=1: raise ValueError(url)
        d=pd.read_csv(z.open(n[0]),header=None)
    if d.shape[1]!=12: raise ValueError('Schema '+url)
    if pd.isna(pd.to_numeric(d.iloc[0,0],errors='coerce')): d=d.iloc[1:]
    ts=pd.to_numeric(d.iloc[:,0],errors='raise').astype('int64')
    vals=d.iloc[:,[1,2,3,4,7,10]].apply(pd.to_numeric,errors='raise').to_numpy(float)
    x=pd.DataFrame(vals,index=pd.to_datetime(ts.to_numpy(),unit='ms',utc=True),columns=['o','h','l','c','q','b']).sort_index()
    if x.index.has_duplicates or not np.isfinite(vals).all() or (x[['o','h','l','c']]<=0).any().any() or (x.h<x[['o','c','l']].max(axis=1)).any() or (x.l>x[['o','c','h']].min(axis=1)).any() or (x.q<0).any() or (x.b<0).any() or (x.b>x.q+np.maximum(x.q*1e-9,1e-8)).any(): raise ValueError('Invalid OHLCV '+url)
    return x,dict(url=url,sha256=hashlib.sha256(b).hexdigest(),rows=len(x))

def load(start,end,cache):
    a=pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=40); b=pd.Timestamp(end,tz='UTC')
    idx=pd.date_range(a,b,freq='5min',inclusive='left')
    months=pd.period_range(a.tz_localize(None),(b-FIVE).tz_localize(None),freq='M').astype(str)
    xs=[]; fs=[]; manifest=[]
    for m in months:
        x,meta=get_5m(m,cache); xs.append(x); manifest.append(meta)
        f,meta=core.fetch(SYM,'fundingRate',m,cache); fs.append(f); manifest.append(meta)
        print('Loaded BTC',m,flush=True)
    x=pd.concat(xs).sort_index(); f=pd.concat(fs).sort_index()
    if x.index.has_duplicates or f.index.has_duplicates: raise ValueError('Duplicate archive timestamp')
    x=x.reindex(idx)
    if x.isna().any().any(): raise ValueError(f'Missing 5m data {x.index[x.o.isna()][:10]}')
    rounded=f.index.round('5min')
    if (abs(f.index-rounded)>pd.Timedelta(minutes=1)).any(): raise ValueError('Funding event off-grid')
    f.index=rounded
    if f.index.has_duplicates: raise ValueError('Duplicate rounded funding')
    f=f.loc[(f.index>=a)&(f.index<b)]
    if len(f)<2 or f.index.to_series().diff().dropna().max()>pd.Timedelta(hours=8) or f.index[0]-a>pd.Timedelta(hours=8) or b-f.index[-1]>pd.Timedelta(hours=8): raise ValueError('Funding coverage gap')
    return x,f.reindex(idx,fill_value=0.),manifest

def signals(x):
    h=x.resample('1h',label='right',closed='left').agg(dict(o='first',h='max',l='min',c='last',q='sum',b='sum'))
    c=h.c; e20=c.ewm(span=20,adjust=False,min_periods=20).mean(); e50=c.ewm(span=50,adjust=False,min_periods=50).mean(); e200=c.ewm(span=200,adjust=False,min_periods=200).mean()
    high=h.h.shift(1).rolling(24,min_periods=24).max(); low=h.l.shift(1).rolling(24,min_periods=24).min()
    flow=(2*h.b-h.q).rolling(24,min_periods=24).sum()/h.q.rolling(24,min_periods=24).sum().replace(0,np.nan)
    return pd.DataFrame(dict(trend_pullback=(e50>e200)&(c>e50)&(c>e20)&(c.shift(1)<=e20.shift(1)),range_breakout=(c>high)&(c>e200),liquidity_sweep_proxy=(h.l<low)&(c>low)&(c>h.o),flow_continuation=(flow>.05)&(flow.shift(1)<=.05)&(c>e200),clock_baseline=h.index.hour==0),index=h.index)

def barrier(o,h,l,tp,sl):
    if o<=sl: return o,'SL_GAP'
    if o>=tp: return tp,'TP'
    if l<=sl: return sl,'SL_BOTH' if h>=tp else 'SL'
    if h>=tp: return tp,'TP'
    return None,None

def simulate(x,f,sig,start,end,bps):
    a=pd.Timestamp(start,tz='UTC'); b=pd.Timestamp(end,tz='UTC')
    z=x.loc[(x.index>=a)&(x.index<b)]; rates=f.reindex(z.index)
    idx=z.index; o,h,l,c=z[['o','h','l','c']].to_numpy().T; fr=rates.to_numpy()
    if not np.isfinite(fr).all(): raise ValueError('Missing funding')
    candidate=idx.get_indexer(sig.index[sig.fillna(False)]+FIVE)
    candidate=candidate[candidate>=0]; candidate=np.sort(candidate)
    fee=bps/10000; nav=100.; curve=np.full(len(z),np.nan); trades=[]; next_entry=0
    for i in candidate:
        if i<next_entry or i+576>=len(z): continue
        entry=o[i]; tp=entry*1.02; sl=entry*.99; funding=0.; initial=nav
        for j in range(i,i+577):
            if j>i: funding-=fr[j]*o[j]/entry
            if j==i+576: exit_price,reason=o[j],'TIME'
            else: exit_price,reason=barrier(o[j],h[j],l[j],tp,sl)
            if reason is not None:
                gross=exit_price/entry-1; cost=fee*(1+exit_price/entry); net=gross+funding-cost
                nav=initial*(1+net); curve[j]=nav
                if nav<=0: raise ValueError('Insolvent')
                trades.append(dict(entry_time=idx[i],exit_bar=idx[j],entry=entry,exit=exit_price,reason=reason,gross=gross,funding=funding,cost=cost,net=net,nav=nav))
                next_entry=max(i+288,j+1)
                break
            curve[j]=initial*(c[j]/entry+funding-fee)
            if curve[j]<=0: raise ValueError('Insolvent marked equity')
    eq=pd.Series(curve,index=idx).ffill().fillna(100.)
    daily=eq.resample('D').last()
    ret=daily.div(daily.shift(1).fillna(100.))-1
    monthly=(1+ret).resample('ME').prod()-1
    arr=np.r_[100.,eq.to_numpy()]; dd=-(arr/np.maximum.accumulate(arr)-1).min()*100
    t=pd.DataFrame(trades,columns=['entry_time','exit_bar','entry','exit','reason','gross','funding','cost','net','nav'])
    wins=t.net[t.net>0]; losses=-t.net[t.net<0]; std=ret.std()
    pf=float(wins.sum()/losses.sum()) if losses.sum()>0 else None
    stats=dict(trades=len(t),trades_per_month=len(t)/len(monthly),median_entry_gap_hours=float(t.entry_time.diff().dt.total_seconds().median()/3600) if len(t)>1 else None,win_pct=float((t.net>0).mean()*100) if len(t) else None,tp=int((t.reason=='TP').sum()),sl=int(t.reason.str.startswith('SL').sum()),time_exit=int((t.reason=='TIME').sum()),total_pct=(nav/100-1)*100,monthly_geometric_pct=((nav/100)**(1/len(monthly))-1)*100,monthly_positive_pct=float((monthly>0).mean()*100),months_ge_5=int((monthly>=.05).sum()),max_drawdown_5m_pct=float(dd),sharpe_annual_daily=float(ret.mean()/std*np.sqrt(365)) if std>0 else None,trade_profit_factor=pf,avg_net_trade_pct=float(t.net.mean()*100) if len(t) else None)
    return stats,t,monthly,eq.resample('D').last()

def self_test():
    assert barrier(100,103,98,102,99)==(99,'SL_BOTH')
    assert barrier(98,100,97,102,99)==(98,'SL_GAP')
    assert barrier(103,104,102,102,99)==(102,'TP')
    idx=pd.date_range('2023-01-01','2023-01-06',freq='5min',inclusive='left',tz='UTC')
    x=pd.DataFrame(dict(o=100.,h=102.1,l=100.,c=101.,q=10.,b=6.),index=idx)
    f=pd.Series(0.,index=idx); s=pd.Series(True,index=pd.date_range('2023-01-01','2023-01-05',freq='1h',tz='UTC'))
    m,t,_,_=simulate(x,f,s,'2023-01-01','2023-01-06',7)
    assert len(t)==3 and (t.reason=='TP').all() and np.allclose(t.net,.02-.0007*2.02)
    assert (t.entry_time.diff().dropna()>=pd.Timedelta(hours=24)).all()
    y=x.copy(); y.loc['2023-01-03':,'c']=999.
    before=pd.Timestamp('2023-01-03',tz='UTC')
    assert signals(x).loc[:before].equals(signals(y).loc[:before])
    # Empty signals still give valid zero metrics
    m,t,_,_=simulate(x,f,s&False,'2023-01-01','2023-01-06',7); assert len(t)==0 and m['total_pct']==0
    print('PASS BTC1H fixed exits, adverse gaps, fee, cadence, closed-bar signal and no-trade tests',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--out',default='results_btc1h'); args=ap.parse_args()
    self_test()
    if args.self_test:return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    x,f,manifest=load('2022-01-01','2025-01-01',Path('cache'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    s=signals(x); rows=[]
    for year in [2022,2023,2024]:
        a,b=f'{year}-01-01',f'{year+1}-01-01'
        for method in METHODS:
            for fee in [7,14]:
                m,t,monthly,daily=simulate(x,f,s[method],a,b,fee)
                name=f'{year}_{method}_{fee}bps'
                t.to_csv(out/f'{name}_trades.csv',index=False)
                monthly.rename('return').to_csv(out/f'{name}_monthly.csv')
                daily.rename('equity').to_csv(out/f'{name}_daily.csv')
                rows.append(dict(year=year,split='validation' if year==2024 else 'development',method=method,bps=fee,**m))
    result=pd.DataFrame(rows); result.to_csv(out/'summary.csv',index=False)
    print(result.to_string(index=False),flush=True)
if __name__=='__main__':main()
