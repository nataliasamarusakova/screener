"""Read-only, point-in-time market diagnostics. Never gates a signal."""
from datetime import datetime, timedelta, timezone
import json
import math
from time import monotonic
from statistics import median
from bisect import bisect_left, bisect_right
from .observation import read_candidate_day

FIELDS = {'futures_imbalance_4h': (15,30,60,120,240), 'spot_imbalance_4h': (30,60,120,240,480), 'oi_chg4h_pct': (60,120,240), 'oi_chg24_pct': (15,30,60), 'pfr_oiw_pct': (30,120,720,1440), 'fr_oiw_pct': (120,240), 'liq_long24_usd': (60,120,240), 'ls_ratio_1h': (60,240,720), 'ls_ratio_1d': (60,240,720), 'price': (15,60,240), 'oi_usd': (15,60,120,240)}

def number(v):
    return float(v) if type(v) in (float,int) and math.isfinite(v) else None

def timestamp(v):
    try:
        t = datetime.fromisoformat(str(v).replace('Z','+00:00'))
        return t.astimezone(timezone.utc) if t.tzinfo else None
    except (ValueError,TypeError,OverflowError):
        return None

def snapshot(rows, min_rank_rows=20):
    rows = {str(r.get('symbol','')).upper(): dict(r) for r in rows if r.get('symbol')}
    btc = rows.get('BTC') or rows.get('BTCUSDT') or rows.get('BTCUSDT_PERP') or rows.get('BTCUSDT_PERP.A') or {}
    for field in ('pfr_oiw_pct','fr_oiw_pct','oi_chg24_pct','chg24_pct'):
        vals = sorted(v for r in rows.values() if not r.get('quality_flags') and (v:=number(r.get(field))) is not None)
        med=median(vals) if vals else None
        for r in rows.values():
            v=number(r.get(field)) if not r.get("quality_flags") else None; b=number(btc.get(field)) if not btc.get("quality_flags") else None
            r[field+"_population"] = len(vals)
            r[field+'_relative_median'] = v-med if v is not None and len(vals) >= min_rank_rows else None
            r[field+'_relative_btc'] = v-b if v is not None and b is not None else None
            r[field+'_rank'] = ((bisect_left(vals,v)+bisect_right(vals,v))/2)/len(vals) if v is not None and len(vals) >= min_rank_rows else None
    for r in rows.values():
        oi,price=number(r.get('oi_usd')),number(r.get('price'))
        r['oi_base_proxy']=oi/price if oi is not None and price is not None and price>0 else None
    return rows

def build_dynamics(directory, as_of, contract_type, rows, symbols, *, min_rank_rows=20, deadline=None):
    if not symbols: return {}
    as_of = as_of.astimezone(timezone.utc)
    current=snapshot(rows, min_rank_rows); history={}
    fields={**FIELDS,'oi_base_proxy':(60,120,240),'pfr_oiw_pct_relative_btc':(30,720),'fr_oiw_pct_relative_median':(120,240),'oi_chg24_pct_rank':(15,30,60),'chg24_pct_relative_btc':(15,60,240)}
    horizons=set(h for hs in fields.values() for h in hs)|{480}
    # Read only the two preceding UTC days and current day; never use future observations.
    for day in range((as_of.date() - (as_of-timedelta(hours=25)).date()).days + 1):
        date=(as_of-timedelta(days=day)).strftime('%Y-%m-%d')
        for rec in read_candidate_day(directory, date, deadline=deadline,
                                      earliest=as_of-timedelta(hours=25), latest=as_of,
                                      predicate=lambda t: any(h <= (as_of-t).total_seconds()/60 <= h+15 for h in horizons)):
            if deadline is not None and monotonic() >= deadline: return {}
            if not isinstance(rec, dict) or not isinstance(rec.get("symbols"), list): continue
            t=timestamp(rec.get('fetched_at'))
            if t is None or t>=as_of or t<as_of-timedelta(hours=25) or str(rec.get('contract_type','')).upper()!=str(contract_type).upper(): continue
            available = timestamp(rec.get("available_at"))
            # A fetched market clock is not proof its persisted observation
            # was available at the historical decision. Legacy observations
            # lacking this field remain descriptive, explicitly flagged.
            if "available_at" in rec and (available is None or available < t or available > as_of):
                continue
            age=(as_of-t).total_seconds()/60
            if not any(h <= age <= h+15 for h in horizons): continue
            valid = []
            for item in rec["symbols"]:
                if not isinstance(item, dict) or not isinstance(item.get("symbol"), str):
                    continue
                market = item.get("market")
                if not isinstance(market, dict):
                    continue
                derived = item.get("derived")
                flags = derived.get("quality_flags") if isinstance(derived, dict) else None
                flags = list(flags) if isinstance(flags, list) else ["UNKNOWN_QUALITY"]
                if available is None:
                    flags.append("UNKNOWN_AVAILABILITY")
                valid.append(dict(market, symbol=item["symbol"], quality_flags=flags))
            history[t] = snapshot(valid, min_rank_rows)
            if rec.get("universe_coverage") != "FULL" or len(history[t]) != len(rec["symbols"]):
                for r in history[t].values():
                    for k in list(r):
                        if k.endswith(("_rank", "_relative_median")): r[k]=None
    anchors={h:sorted((t for t in history if as_of-timedelta(minutes=h+15)<=t<=as_of-timedelta(minutes=h)), reverse=True) for h in horizons}
    out={}
    for symbol in symbols:
        if deadline is not None and monotonic() >= deadline: return out
        now=current.get(symbol,{})
        def anchor(field,h):
            return next((t for t in anchors[h] if number(history[t].get(symbol,{}).get(field)) is not None), None)
        def delta(field,h):
            t=anchor(field,h); old=number(history[t].get(symbol,{}).get(field)) if t else None; new=number(now.get(field))
            return {'from_quality_flags':history[t].get(symbol,{}).get('quality_flags',[]) if t else None,'to_quality_flags':now.get('quality_flags',[]),'quality_status':'UNKNOWN' if old is None or new is None else 'FLAGGED' if now.get('quality_flags') or (t and history[t].get(symbol,{}).get('quality_flags')) else 'CLEAN' if t else 'UNKNOWN','from_value':old,'to_value':new,'value':new-old if new is not None and old is not None else None,'from':t.isoformat() if t else None,'to':as_of.isoformat(),'actual_minutes':(as_of-t).total_seconds()/60 if t else None,'status':'AVAILABLE' if new is not None and old is not None else 'UNAVAILABLE'}
        changes={f'{field}:{h}m':delta(field,h) for field,hs in fields.items() for h in hs}
        def val(field,h): return changes.get(f'{field}:{h}m',{}).get('value')
        def both(a,b,sa=1,sb=1): return None if a is None or b is None else a*sa>0 and b*sb>0
        evidence={}
        def stage(field,h1,h2):
            t1,t2=anchor(field,h1),anchor(field,h2)
            a=number(history[t1].get(symbol,{}).get(field)) if t1 else None
            b=number(history[t2].get(symbol,{}).get(field)) if t2 else None
            value=b-a if a is not None and b is not None else None
            evidence[field]={'from':t1.isoformat() if t1 else None,'to':t2.isoformat() if t2 else None,'from_value':a,'to_value':b,'value':value,'actual_minutes':(t2-t1).total_seconds()/60 if t1 and t2 else None,'from_quality_flags':history[t1].get(symbol,{}).get('quality_flags',[]) if t1 else None,'to_quality_flags':history[t2].get(symbol,{}).get('quality_flags',[]) if t2 else None}
            return value
        def sequence(first_field, second_field, sa, sb):
            first=stage(first_field,480,120)
            leg1=evidence[first_field]
            leg2=changes.get(f'{second_field}:120m',{})
            end1,start2=timestamp(leg1.get('to')),timestamp(leg2.get('from'))
            if end1 is None or start2 is None or end1>start2:
                return None
            return both(first,leg2.get('value'),sa,sb)
        pfr=val('pfr_oiw_pct_relative_btc',720)
        hypotheses={
            'SPOT_LIQ_SEQUENCE':sequence('spot_imbalance_4h','liq_long24_usd',1,-1),
            'FUNDING_OI_SEQUENCE':sequence('pfr_oiw_pct','oi_usd',-1,1),
            'FUNDING_OI_BASE_PROXY_SEQUENCE':sequence('pfr_oiw_pct','oi_base_proxy',-1,1),
            'RELATIVE_FUNDING_COOLING':None if pfr is None else pfr<0,
        }
        out[symbol]={'schema_version':3,'hypothesis_version':2,'stage_evidence':evidence,'source':'COINALYZE_POLL','as_of':as_of.isoformat(),'universe_size':len(current),'rank_populations':{k:v for k,v in now.items() if k.endswith('_population')},'computed_at':datetime.now(timezone.utc).isoformat(),'changes':changes,'diagnostic_only':True,'long_hypotheses':hypotheses}
        components = {'SPOT_LIQ_SEQUENCE': [evidence.get('spot_imbalance_4h'), changes.get('liq_long24_usd:120m')], 'FUNDING_OI_SEQUENCE': [evidence.get('pfr_oiw_pct'), changes.get('oi_usd:120m')], 'FUNDING_OI_BASE_PROXY_SEQUENCE':[evidence.get('pfr_oiw_pct'),changes.get('oi_base_proxy:120m')], 'RELATIVE_FUNDING_COOLING': [changes.get('pfr_oiw_pct_relative_btc:720m')]}
        out[symbol]['hypothesis_quality'] = {name: ('UNKNOWN' if hypotheses[name] is None or any(not c or c.get('value') is None for c in parts) else 'FLAGGED' if any(c.get('from_quality_flags') or c.get('to_quality_flags') for c in parts) else 'CLEAN') for name,parts in components.items()}
        out[symbol]['formula_variants'] = {'chg24_pct_relative_btc': 'rolling_24h_return_spread_delta', 'FUNDING_OI_SEQUENCE': 'experimental_8h_2h_0h_usd_oi','FUNDING_OI_BASE_PROXY_SEQUENCE':'experimental_8h_2h_0h_oi_usd_divided_by_price_proxy'}
    return out
