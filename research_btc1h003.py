"""BTC-1H-003: order flow research only; no orders or credentials."""
import argparse, hashlib, io, json, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import research_btc1h as base
import research_btc1h002 as engine

FLOW=['flow_impulse','cvd_divergence_proxy','absorption_proxy','volume_profile_proxy']
OI=['oi_expansion','oi_flow_reversal']
METRICS='https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT'
FIVE=pd.Timedelta(minutes=5)

def signed(long,short):
    return long.fillna(False).astype(int)-short.fillna(False).astype(int)

def cross_up(x,v):
    return (x>v)&(x.shift(1)<=v)
def cross_down(x,v):
    return (x<v)&(x.shift(1)>=v)
def rising(x):
    return x&~x.shift(1,fill_value=False)

def profile(x,hindex):
    # Only bars strictly before the signal candle opens. 48h * 12 bars.
    bins=np.floor(np.log((x.h+x.l+x.c).to_numpy()/3)/np.log(1.0025)).astype(np.int64)
    q=x.q.to_numpy()
    ends=x.index.searchsorted(hindex-pd.Timedelta(hours=1),side='left')
    ans=np.full(len(hindex),np.nan)
    for i,e in enumerate(ends):
        if e<576: continue
        b=bins[e-576:e]; w=q[e-576:e]
        if w.sum()<=0: continue
        lo=int(b.min()); k=int(np.argmax(np.bincount(b-lo,weights=w)))
        ans[i]=np.exp((lo+k+.5)*np.log(1.0025))
    return pd.Series(ans,index=hindex)

def features(x):
    h=x.resample('1h',label='right',closed='left').agg(dict(o='first',h='max',l='min',c='last',q='sum',b='sum'))
    d=2*h.b-h.q
    d6=d.rolling(6,min_periods=6).sum()
    f6=d6/h.q.rolling(6,min_periods=6).sum().replace(0,np.nan)
    f1=d/h.q.replace(0,np.nan)
    d24=d.rolling(24,min_periods=24).sum()
    prevlo=h.c.shift(1).rolling(24,min_periods=24).min()
    prevhi=h.c.shift(1).rolling(24,min_periods=24).max()
    rng=(h.h-h.l).replace(0,np.nan)
    bottom=(h[['o','c']].min(axis=1)-h.l)/rng
    top=(h.h-h[['o','c']].max(axis=1))/rng
    rejectlo=(bottom>=.5)&(h.c>h.o)
    rejecthi=(top>=.5)&(h.c<h.o)
    return h,f6,f1,d24,prevlo,prevhi,rejectlo,rejecthi

def flow_signals(x):
    h,f6,f1,d24,lo,hi,rl,rh=features(x)
    poc=profile(x,h.index)
    return pd.DataFrame(dict(
        flow_impulse=signed(cross_up(f6,.03),cross_down(f6,-.03)),
        cvd_divergence_proxy=signed((h.c<lo)&(d24>0),(h.c>hi)&(d24<0)),
        absorption_proxy=signed((f1<=-.10)&rl,(f1>=.10)&rh),
        volume_profile_proxy=signed((h.c>poc)&(h.c.shift(1)<=poc)&(f6>0),(h.c<poc)&(h.c.shift(1)>=poc)&(f6<0))
    ),index=h.index)

def fetch_oi(day,cache):
    name=f'BTCUSDT-metrics-{day}.zip'; path=cache/'metrics'/name
    url=f'{METRICS}/{name}'; path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        for k in range(3):
            try:
                r=requests.get(url,timeout=25)
                if r.status_code==404: return None,dict(url=url,status='missing')
                r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    if z.testzip() is not None: raise ValueError('CRC '+url)
                path.write_bytes(r.content); break
            except Exception:
                if k==2: raise
                time.sleep(2**k)
    raw=path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.endswith('.csv')]
        if len(names)!=1: raise ValueError('Archive '+url)
        d=pd.read_csv(z.open(names[0]))
    if not {'create_time','sum_open_interest'}<=set(d.columns):
        raise ValueError('OI schema '+url+' '+str(list(d.columns)))
    ts=pd.to_datetime(d.create_time,utc=True,errors='raise')
    v=pd.to_numeric(d.sum_open_interest,errors='coerce').to_numpy(float)
    valid=np.isfinite(v)&(v>0)
    s=pd.Series(v[valid],index=pd.DatetimeIndex(ts[valid]),name='oi').sort_index()
    if s.index.has_duplicates: raise ValueError('Duplicate OI '+url)
    return s,dict(url=url,status='ok',sha256=hashlib.sha256(raw).hexdigest(),rows=len(d),invalid=int((~valid).sum()))

def load_oi(first,last,cache,out):
    dates=pd.date_range(first.floor('D'),last.floor('D'),freq='D').strftime('%Y-%m-%d')
    parts=[]; manifest=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(s,m) in enumerate(pool.map(lambda day:fetch_oi(day,cache),dates)):
            manifest.append(m)
            if s is not None: parts.append(s)
            if (i+1)%100==0: print('OI days checked',i+1,'/',len(dates),flush=True)
    (out/'oi_manifest.json').write_text(json.dumps(manifest,indent=2))
    if not parts: raise ValueError('No valid OI archive')
    s=pd.concat(parts).sort_index()
    if s.index.has_duplicates: raise ValueError('Duplicate combined OI timestamps')
    return s

def align_oi(oi,index):
    # A snapshot must predate the signal by >=5m, age <=15m.
    cutoff=index-FIVE
    a=oi.reindex(cutoff,method='ffill',tolerance=pd.Timedelta(minutes=10))
    return pd.Series(a.to_numpy(),index=index)

def oi_signals(x,oi):
    h,f6,f1,d24,lo,hi,rl,rh=features(x)
    a=align_oi(oi,h.index)
    change=a/a.shift(6)-1; ret=h.c/h.c.shift(6)-1
    ok=change.notna()&np.isfinite(change)
    expandlong=(change>.01)&(ret>0)&(f6>0)
    expandshort=(change>.01)&(ret<0)&(f6<0)
    revlong=(change<-.01)&rl&(f6<-.03)
    revshort=(change<-.01)&rh&(f6>.03)
    s=pd.DataFrame(dict(oi_expansion=signed(rising(expandlong),rising(expandshort)),oi_flow_reversal=signed(rising(revlong),rising(revshort))),index=h.index)
    return s,ok

def self_test():
    engine.self_test()
    idx=pd.date_range('2023-01-01','2023-01-07',freq='5min',inclusive='left',tz='UTC')
    p=100+np.arange(len(idx))*.001
    x=pd.DataFrame(dict(o=p,h=p+.1,l=p-.1,c=p,q=10.,b=6.),index=idx)
    a=flow_signals(x)
    boundary=pd.Timestamp('2023-01-04',tz='UTC')
    y=x.copy(); y.loc[boundary:,['o','h','l','c']]*=2
    y.loc[boundary:,'b']=0.
    assert a.loc[:boundary].equals(flow_signals(y).loc[:boundary])
    oi=pd.Series([100.,200.,300.],index=pd.to_datetime(['2023-01-03 00:40','2023-01-03 00:55','2023-01-03 01:00'],utc=True))
    t=pd.DatetimeIndex(pd.to_datetime(['2023-01-03 01:00','2023-01-03 01:20'],utc=True))
    z=align_oi(oi,t); assert z.iloc[0]==200 and pd.isna(z.iloc[1])
    constant=x.copy(); constant[['o','h','l','c']]=100.
    pp=profile(constant,a.index)
    assert abs(pp.dropna().iloc[0]/100-1)<.0025
    assert signed(pd.Series([True,True]),pd.Series([False,True])).tolist()==[1,0]
    print('PASS BTC1H003 causality, profile bins, OI availability, conflicting signals',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--group',choices=['flow','oi'],default='flow')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args(); self_test()
    if args.self_test:return
    out=Path('results_btc1h003')/args.group; out.mkdir(parents=True,exist_ok=True)
    cache=Path('cache')
    x,f,manifest=base.load('2022-01-01','2025-01-01',cache)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if args.group=='flow':
        s=flow_signals(x); methods=FLOW; ok=pd.Series(True,index=s.index)
    else:
        oi=load_oi(x.index[0],x.index[-1],cache,out)
        s,ok=oi_signals(x,oi); methods=OI
    rows=[]
    for year in [2022,2023,2024]:
        a,b=f'{year}-01-01',f'{year+1}-01-01'
        mask=(s.index>=pd.Timestamp(a,tz='UTC'))&(s.index<pd.Timestamp(b,tz='UTC'))
        coverage=float(ok.loc[mask].mean())
        for method in methods:
            for fee in [7,14]:
                meta=dict(year=year,split='reused_comparison',method=method,mode='both',bps=fee,data_coverage_pct=100*coverage)
                if coverage<.95:
                    rows.append(dict(**meta,status='insufficient_data')); continue
                m,t,monthly,daily=engine.simulate(x,f,s[method],a,b,fee)
                name=f'{year}_{method}_{fee}bps'
                t.to_csv(out/f'{name}_trades.csv',index=False)
                monthly.rename('return').to_csv(out/f'{name}_monthly.csv')
                daily.rename('equity').to_csv(out/f'{name}_daily.csv')
                rows.append(dict(**meta,status='ok',**m))
    result=pd.DataFrame(rows); result.to_csv(out/'summary.csv',index=False)
    print(result.to_string(index=False),flush=True)
if __name__=='__main__':main()
