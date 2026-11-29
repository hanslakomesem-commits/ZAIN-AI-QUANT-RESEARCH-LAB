"""BTC-1H-004 fixed filter ablation, research only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import research_btc1h as base
import research_btc1h002 as engine
import research_btc1h003 as flow

METHODS=['A_profile_flow','B_profile_cvd','C_profile_oi','D_profile_flow_oi','E_all_filters','F_asymmetric']
OI_METHODS=set(METHODS[2:])

def build(h,poc,f6,f24,change):
    c=h.c; prior=c.shift(1)
    up=(c>poc)&(prior<=poc)
    down=(c<poc)&(prior>=poc)
    oi_ok=change.notna()&np.isfinite(change)
    grow=oi_ok&(change>.005)
    r24=c/c.shift(24)-1
    rv=np.sqrt(np.log(c/c.shift(1)).pow(2).rolling(24,min_periods=24).sum())
    vol=rv.between(.008,.035)
    wick=(h.h-h[['o','c']].max(axis=1))/(h.h-h.l).replace(0,np.nan)
    rejection=(prior<poc)&(h.h>=poc)&(c<poc)&(c<h.o)&(wick>=.35)
    pairs=[
        (up&(f6>0),down&(f6<0)),
        (up&(f24>0),down&(f24<0)),
        (up&grow,down&grow),
        (up&(f6>0)&grow,down&(f6<0)&grow),
        (up&(f6>0)&grow&(f24>0)&vol&(r24>0),down&(f6<0)&grow&(f24<0)&vol&(r24<0)),
        (up&(f6>0)&(f24>0)&grow&(c>h.o),rejection&(f6<-.02)&(f24<0)&grow&(r24<0))
    ]
    return pd.DataFrame({m:flow.signed(l,s) for m,(l,s) in zip(METHODS,pairs)},index=h.index),oi_ok

def signals(x,oi):
    h,f6,_,d24,*_=flow.features(x)
    poc=flow.profile(x,h.index)
    f24=d24/h.q.rolling(24,min_periods=24).sum().replace(0,np.nan)
    if oi is None: change=pd.Series(np.nan,index=h.index)
    else:
        a=flow.align_oi(oi,h.index)
        change=a/a.shift(6)-1
    return build(h,poc,f6,f24,change)

def self_test():
    flow.self_test()
    idx=pd.date_range('2023-01-01','2023-01-08',freq='5min',inclusive='left',tz='UTC')
    p=100+np.sin(np.arange(len(idx))*.07)
    x=pd.DataFrame(dict(o=p,h=p+.3,l=p-.3,c=p,q=10.,b=6.),index=idx)
    oi=pd.Series(100+np.arange(len(idx))*.01,index=idx)
    s,ok=signals(x,oi)
    a=flow.flow_signals(x).volume_profile_proxy
    assert s[METHODS[0]].equals(a)
    before=pd.Timestamp('2023-01-05',tz='UTC')
    y=x.copy(); y.loc[before:,['o','h','l','c']]*=2
    y.loc[before:,'b']=0.
    z=oi.copy(); z.loc[before:]*=3
    assert s.loc[:before].equals(signals(y,z)[0].loc[:before])
    no,coverage=signals(x,None)
    assert no[list(OI_METHODS)].eq(0).all().all() and not coverage.any()
    assert no[METHODS[:2]].equals(s[METHODS[:2]])
    # Direct asymmetric setup: upward cross, then later bearish POC rejection.
    ix=pd.date_range('2023-02-01',periods=30,freq='h',tz='UTC')
    h=pd.DataFrame(dict(o=102.,h=103.,l=101.,c=102.),index=ix)
    h.iloc[25]=[99.,99.5,98.,99.]
    h.iloc[26]=[99.,101.5,98.8,101.]
    h.iloc[27]=[99.,99.5,98.,99.]
    h.iloc[28]=[99.,101.,97.8,98.]
    poc=pd.Series(100.,index=ix)
    f=pd.Series(.04,index=ix); f.iloc[27:]=-.04
    growth=pd.Series(.01,index=ix)
    ss,_=build(h,poc,f,f,growth)
    assert ss.iloc[26][METHODS[-1]]==1
    assert ss.iloc[28][METHODS[-1]]==-1 and ss.iloc[28][METHODS[0]]==0
    print('PASS BTC1H004 baseline parity, causal features, OI missing guard, asymmetric rejection',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--year',type=int,choices=[2022,2023,2024,2025])
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args(); self_test()
    if args.self_test:return
    if args.year is None: ap.error('--year required')
    year=args.year; a,b=f'{year}-01-01',f'{year+1}-01-01'
    out=Path('results_btc1h004')/str(year); out.mkdir(parents=True,exist_ok=True)
    cache=Path('cache')
    x,f,manifest=base.load(a,b,cache)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    oi_error=None
    try: oi=flow.load_oi(x.index[0],x.index[-1],cache,out)
    except Exception as exc:
        oi=None; oi_error=f'{type(exc).__name__}: {exc}'
        (out/'oi_error.txt').write_text(oi_error)
        print('OI unavailable:',oi_error,flush=True)
    s,ok=signals(x,oi)
    mask=(s.index>=pd.Timestamp(a,tz='UTC'))&(s.index<pd.Timestamp(b,tz='UTC'))
    coverage=float(ok.loc[mask].mean())
    rows=[]
    for method in METHODS:
        for fee in [7,14]:
            meta=dict(year=year,split='additional_historical_check' if year==2025 else 'reused_development',method=method,mode='both',bps=fee,oi_coverage_pct=100*coverage)
            if method in OI_METHODS and coverage<.95:
                rows.append(dict(**meta,status='insufficient_oi_data')); continue
            m,t,monthly,daily=engine.simulate(x,f,s[method],a,b,fee)
            name=f'{year}_{method}_{fee}bps'
            t.to_csv(out/f'{name}_trades.csv',index=False)
            monthly.rename('return').to_csv(out/f'{name}_monthly.csv')
            daily.rename('equity').to_csv(out/f'{name}_daily.csv')
            rows.append(dict(**meta,status='ok',**m))
    result=pd.DataFrame(rows); result.to_csv(out/'summary.csv',index=False)
    print(result.to_string(index=False),flush=True)
    if oi_error: print('WARNING: OI research not completed; see oi_error.txt',flush=True)

if __name__=='__main__':main()
