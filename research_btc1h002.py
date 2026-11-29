"""BTC-1H-002: long and short research, no live orders."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import research_btc1h as base
FIVE=base.FIVE
METHODS=['trend_pullback','range_breakout','liquidity_sweep_proxy','flow_continuation','clock_regime_control']
MODES=['long','short','both']

def combine(long,short,mode):
    if mode=='long': return long.astype(int)
    if mode=='short': return -short.astype(int)
    return long.astype(int)-short.astype(int)

def signals(x,mode):
    h=x.resample('1h',label='right',closed='left').agg(dict(o='first',h='max',l='min',c='last',q='sum',b='sum'))
    c=h.c
    e20=c.ewm(span=20,adjust=False,min_periods=20).mean()
    e50=c.ewm(span=50,adjust=False,min_periods=50).mean()
    e200=c.ewm(span=200,adjust=False,min_periods=200).mean()
    high=h.h.shift(1).rolling(24,min_periods=24).max()
    low=h.l.shift(1).rolling(24,min_periods=24).min()
    flow=(2*h.b-h.q).rolling(24,min_periods=24).sum()/h.q.rolling(24,min_periods=24).sum().replace(0,np.nan)
    longs=base.signals(x).drop(columns='clock_baseline')
    longs['clock_regime_control']=(h.index.hour==0)&(c>e200)
    shorts=pd.DataFrame(dict(
        trend_pullback=(e50<e200)&(c<e50)&(c<e20)&(c.shift(1)>=e20.shift(1)),
        range_breakout=(c<low)&(c<e200),
        liquidity_sweep_proxy=(h.h>high)&(c<high)&(c<h.o),
        flow_continuation=(flow<-.05)&(flow.shift(1)>=-.05)&(c<e200),
        clock_regime_control=(h.index.hour==0)&(c<e200)),index=h.index)
    return pd.DataFrame({m:combine(longs[m],shorts[m],mode) for m in METHODS},index=h.index)

def barrier_side(o,h,l,tp,sl,side):
    if side==1: return base.barrier(o,h,l,tp,sl)
    if o>=sl: return o,'SL_GAP'
    if o<=tp: return tp,'TP'
    if h>=sl: return sl,'SL_BOTH' if l<=tp else 'SL'
    if l<=tp: return tp,'TP'
    return None,None

def simulate(x,f,sig,start,end,bps):
    a=pd.Timestamp(start,tz='UTC'); b=pd.Timestamp(end,tz='UTC')
    z=x.loc[(x.index>=a)&(x.index<b)]; rates=f.reindex(z.index)
    idx=z.index; o,h,l,c=z[['o','h','l','c']].to_numpy().T; fr=rates.to_numpy()
    if not np.isfinite(fr).all(): raise ValueError('Missing funding')
    active=sig[sig.isin([-1,1])]
    indexes=idx.get_indexer(active.index+FIVE)
    candidate=sorted((int(i),int(d)) for i,d in zip(indexes,active.to_numpy()) if i>=0)
    fee=bps/10000; nav=100.; curve=np.full(len(z),np.nan); trades=[]; next_entry=0
    for i,side in candidate:
        if i<next_entry or i+576>=len(z): continue
        entry=o[i]; tp=entry*(1+side*.02); sl=entry*(1-side*.01); funding=0.; initial=nav
        for j in range(i,i+577):
            if j>i: funding-=side*fr[j]*o[j]/entry
            if j==i+576: exit_price,reason=o[j],'TIME'
            else: exit_price,reason=barrier_side(o[j],h[j],l[j],tp,sl,side)
            if reason is not None:
                gross=side*(exit_price/entry-1); cost=fee*(1+exit_price/entry); net=gross+funding-cost
                nav=initial*(1+net); curve[j]=nav
                if nav<=0: raise ValueError('Insolvent')
                trades.append(dict(side='LONG' if side==1 else 'SHORT',cash_pnl=initial*net,entry_time=idx[i],exit_bar=idx[j],entry=entry,exit=exit_price,reason=reason,gross=gross,funding=funding,cost=cost,net=net,nav=nav))
                next_entry=max(i+288,j+1)
                break
            curve[j]=initial*(1+side*(c[j]/entry-1)+funding-fee)
            if curve[j]<=0: raise ValueError('Insolvent marked equity')
    eq=pd.Series(curve,index=idx).ffill().fillna(100.)
    daily=eq.resample('D').last()
    ret=daily.div(daily.shift(1).fillna(100.))-1
    monthly=(1+ret).resample('ME').prod()-1
    arr=np.r_[100.,eq.to_numpy()]; dd=-(arr/np.maximum.accumulate(arr)-1).min()*100
    t=pd.DataFrame(trades,columns=['side','cash_pnl','entry_time','exit_bar','entry','exit','reason','gross','funding','cost','net','nav'])
    wins=t.net[t.net>0]; losses=-t.net[t.net<0]; std=ret.std()
    pf=float(wins.sum()/losses.sum()) if losses.sum()>0 else None
    stats=dict(trades=len(t),trades_per_month=len(t)/len(monthly),median_entry_gap_hours=float(t.entry_time.diff().dt.total_seconds().median()/3600) if len(t)>1 else None,win_pct=float((t.net>0).mean()*100) if len(t) else None,tp=int((t.reason=='TP').sum()),sl=int(t.reason.str.startswith('SL').sum()),time_exit=int((t.reason=='TIME').sum()),total_pct=(nav/100-1)*100,monthly_geometric_pct=((nav/100)**(1/len(monthly))-1)*100,monthly_positive_pct=float((monthly>0).mean()*100),months_ge_5=int((monthly>=.05).sum()),max_drawdown_5m_pct=float(dd),sharpe_annual_daily=float(ret.mean()/std*np.sqrt(365)) if std>0 else None,trade_profit_factor=pf,avg_net_trade_pct=float(t.net.mean()*100) if len(t) else None)
    for label in ['LONG','SHORT']:
        sub=t[t.side==label]; key=label.lower()
        stats[key+'_trades']=len(sub)
        stats[key+'_win_pct']=float((sub.net>0).mean()*100) if len(sub) else None
        stats[key+'_cash_pnl']=float(sub.cash_pnl.sum())
    cp=t.cash_pnl; loss=-cp[cp<0].sum()
    stats['cash_profit_factor']=float(cp[cp>0].sum()/loss) if loss>0 else None
    return stats,t,monthly,eq.resample('D').last()


def self_test():
    base.self_test()
    assert barrier_side(100,102,97,98,101,-1)==(101,'SL_BOTH')
    assert barrier_side(102,103,97,98,101,-1)==(102,'SL_GAP')
    assert barrier_side(97,100,96,98,101,-1)==(98,'TP')
    idx=pd.date_range('2023-01-01','2023-01-06',freq='5min',inclusive='left',tz='UTC')
    x=pd.DataFrame(dict(o=100.,h=100.,l=97.9,c=99.,q=10.,b=4.),index=idx)
    f=pd.Series(0.,index=idx); s=pd.Series(-1,index=pd.date_range('2023-01-01','2023-01-05',freq='1h',tz='UTC'))
    m,t,_,_=simulate(x,f,s,'2023-01-01','2023-01-06',7)
    assert len(t)==3 and (t.side=='SHORT').all() and (t.reason=='TP').all() and np.allclose(t.net,.02-.0007*1.98)
    assert (t.entry_time.diff().dropna()>=pd.Timedelta(hours=24)).all()
    # Funding credit while a short position is held.
    flat=x.copy(); flat[['h','l','c']]=100.
    f.loc[f.index.hour==8]=.0001
    one=s*0; one.iloc[0]=-1
    _,t,_,_=simulate(flat,f,one,'2023-01-01','2023-01-06',0)
    assert len(t)==1 and t.funding.iloc[0]>0 and t.reason.iloc[0]=='TIME'
    _,tl,_,_=simulate(flat,f,-one,'2023-01-01','2023-01-06',0)
    assert np.isclose(t.funding.iloc[0],-tl.funding.iloc[0])
    assert combine(pd.Series([True,False,True]),pd.Series([False,True,True]),'both').tolist()==[1,-1,0]
    y=x.copy(); y.loc['2023-01-03':,'c']=999.
    before=pd.Timestamp('2023-01-03',tz='UTC')
    assert signals(x,'both').loc[:before].equals(signals(y,'both').loc[:before])
    m,t,_,_=simulate(x,f,s*0,'2023-01-01','2023-01-06',7); assert len(t)==0 and m['total_pct']==0
    # Original long accounting parity.
    up=x.copy(); up[['h','l','c']]=[102.1,100.,101.]
    a,ta,_,_=base.simulate(up,f,s<0,'2023-01-01','2023-01-06',7)
    b,tb,_,_=simulate(up,f,-s,'2023-01-01','2023-01-06',7)
    assert np.allclose(ta.net,tb.net) and np.isclose(a['total_pct'],b['total_pct'])
    print('PASS BTC1H002 short barriers, signed funding, conflict abstention, causal signals, long parity and cadence',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--out',default='results_btc1h002'); args=ap.parse_args()
    self_test()
    if args.self_test:return
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    x,f,manifest=base.load('2022-01-01','2025-01-01',Path('cache'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows=[]
    for mode in MODES:
        s=signals(x,mode)
        for year in [2022,2023,2024]:
            a,b=f'{year}-01-01',f'{year+1}-01-01'
            for method in METHODS:
                for fee in [7,14]:
                    m,t,monthly,daily=simulate(x,f,s[method],a,b,fee)
                    name=f'{year}_{mode}_{method}_{fee}bps'
                    t.to_csv(out/f'{name}_trades.csv',index=False)
                    monthly.rename('return').to_csv(out/f'{name}_monthly.csv')
                    daily.rename('equity').to_csv(out/f'{name}_daily.csv')
                    rows.append(dict(year=year,split='reused_comparison' if year==2024 else 'development',mode=mode,method=method,bps=fee,**m))
    result=pd.DataFrame(rows); result.to_csv(out/'summary.csv',index=False); print(result.to_string(index=False),flush=True)
if __name__=='__main__': main()
