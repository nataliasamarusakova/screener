"""Offline reproduction of frozen calibration; verified source only, no write."""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib,io,json,sys,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from screener.early import calibrate_frozen, stamp, _ms
parser=argparse.ArgumentParser(description="Сверить замороженную ESS-калибровку по исходному старому архиву; ничего не переписывает.")
parser.add_argument("archive",type=Path,help="Исходный Screener.zip")
args=parser.parse_args()
outer=args.archive
expected_archive="4d010feff51280d60e8ee322cc2b9fe4a45605df6d3c728dd42f747e5b46c222"
if hashlib.sha256(outer.read_bytes()).hexdigest()!=expected_archive:
    raise SystemExit("Исходный архив не совпадает с фиксированной версией.")
out=Path(__file__).resolve().parents[1]/"screener"/"early_calibration.json"

snapshots=[]
with zipfile.ZipFile(outer) as root:
    for ver in ('v1','v1.1'):
        with zipfile.ZipFile(io.BytesIO(root.read(f'screener-main {ver}.zip'))) as arc:
            paths=arc.namelist()
            def item(suffix):
                x=[p for p in paths if p.endswith('/data/'+suffix)]
                if len(x)!=1: raise RuntimeError(x)
                return x[0]
            raw={}
            for line in arc.open(item('snapshots.jsonl')):
                x=json.loads(line)
                if x['contract_type']=='PERPETUAL':raw[x['snapshot_id']]=x
            polls={}
            for line in arc.open(item('market_rows.jsonl')):
                r=json.loads(line)
                if r['snapshot_id'] not in raw:continue
                x=raw[r['snapshot_id']];t=x['fetched_at']
                g=polls.setdefault(t,dict(rows={},cnt=x['row_count'],available=t))
                if r['symbol'] in g['rows']: raise ValueError('Duplicate source symbol')
                g['rows'][r['symbol']]=r['data']
            for f in sorted(p for p in paths if '/data/candidate_observations/' in p and p.endswith('.jsonl')):
                for line in arc.open(f):
                    x=json.loads(line)
                    if x['contract_type']!='PERPETUAL':continue
                    t=x['fetched_at'];v={r['symbol']:r['market'] for r in x['symbols']}
                    if t not in polls and len(v)!=x['row_count']:continue
                    g=polls.setdefault(t,dict(rows={},cnt=x['row_count'],available=t))
                    if g['cnt']!=x['row_count']: raise ValueError('Conflicting source roster count')
                    g['available']=max(g['available'],x.get('available_at') or t)
                    for k,r in v.items():
                        if k in g['rows']:
                            if r!=g['rows'][k]: raise ValueError('Conflicting source row')
                        else:g['rows'][k]=r
            for t,g in polls.items():
                if len(g['rows'])!=g['cnt']: raise ValueError('Incomplete source roster')
                snapshots.append({'contract_type':'PERPETUAL','universe_coverage':'FULL',
                                  'row_count':g['cnt'],'fetched_at':_ms(stamp(t)).isoformat(),
                                  'available_at':_ms(stamp(g['available'])).isoformat(),
                                  'symbols':[{'symbol':s,'market':m} for s,m in sorted(g['rows'].items())]})
start=datetime(2026,12,14,tzinfo=timezone.utc);end=datetime(2026,12,18,tzinfo=timezone.utc)
meta={'source_archive_name':'Screener.zip','source_archive_sha256':hashlib.sha256(outer.read_bytes()).hexdigest(),
      'source_nested_archives':['screener-main v1.zip','screener-main v1.1.zip'],
      'raw_full_archive_rows':sum(s['row_count'] for s in snapshots),
      'raw_full_archive_clocks':len(snapshots),
      'calibration_labels':'none: raw snapshots only; new deterministic prereg freeze, not proof of recovered old ESS cutoffs',
      'clock_precision':'archived UTC timestamp truncated to millisecond as prior documented draft',
      'source_reconstruction':'periodic full market_rows joined snapshots; exact same-clock candidate full/partial rows verified and merged only for roster completeness; no candidate condition/scenario/price-outcome used'}
body=calibrate_frozen(snapshots,start,end,provenance='New deterministic ESS prereg calibration with completed UTC 4h reference anchors from original old Screener.zip raw FULL tables, 14–17 Dec 2026 UTC, no PnL labels; not recovered historic ESS threshold table.',metadata=meta)
frozen=json.loads(out.read_text(encoding="utf-8"))
if body != frozen:
    raise SystemExit("Калибровка не совпадает с замороженным артефактом.")
print("Калибровка совпала полностью; файл не изменён.")
print(json.dumps(body['metadata'],ensure_ascii=False,indent=2));print('sha256',body['sha256'])
for row in body['cells']:print(row)
