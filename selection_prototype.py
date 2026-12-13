import json
from pathlib import Path
from collections import defaultdict
import build_compilation as old

def load(name):
    return json.loads(Path('results',name).read_text(encoding='utf8'))

scan=load('scan_results.json')
refs=load('detector_prototype_benchmark.json')['tracks']
base=old.collect_confirmed_events(scan,load('verified_candidates.json'),load('partial_scan_results.json'))
groups=defaultdict(list)
for h in scan['all_hits']:
    p=h['path']; t=h['time_sec']
    if old.is_excluded_track(p) or old.is_rejected_partial_event(p,t): continue
    groups[p].append(h)

def events(hits,sep):
    out=[]
    for h in sorted(hits,key=lambda h:h['zscore'],reverse=True):
        e=next((e for e in out if abs(e['time_sec']-h['time_sec'])<=sep),None)
        if e is None:
            e={'path':h['path'],'time_sec':h['time_sec'],'hits':[]};out.append(e)
        e['hits'].append(h)
    for e in out:
        w=max((h for h in e['hits'] if h['detector']=='waveform'),key=lambda h:h['zscore'],default={})
        r=max((h for h in e['hits'] if h['detector']=='2d_cqt'),key=lambda h:h['zscore'],default={})
        e.update(w_z=w.get('zscore',0),w_corr=w.get('zncc',0),r_z=r.get('zscore',0),r_score=r.get('zncc',0))
    return out

def match(rows,ref):
    remaining=[e['time_sec'] for e in rows if e['path'].casefold()==ref['path'].casefold()]
    found=[]
    for t in ref['expected']:
        if remaining:
            v=min(remaining,key=lambda x:abs(x-t))
            if abs(v-t)<=1.1:
                remaining.remove(v);found.append(t)
    return found

report=[]
for sep in (.25,.4,.6,.8):
    pool=[e for hits in groups.values() for e in events(hits,sep)]
    for wz in (10,12,14,16):
        for rz in (6,7,8,9):
            selected=[e for e in pool if (e['w_z']>=wz and e['w_corr']>=.22 and e['r_z']>=rz) or (e['w_z']>=20 and e['w_corr']>=.35) or e['r_z']>=11]
            additions=[e for e in selected if not any(b['path']==e['path'] and abs(b['time_sec']-e['time_sec'])<=sep for b in base)]
            combined=base+additions
            report.append(dict(sep=sep,wz=wz,rz=rz,added=len(additions),matched=sum(len(match(combined,r)) for r in refs)))
report.sort(key=lambda r:(-r['matched'],r['added']))
print('Baseline reference matches:',sum(len(match(base,r)) for r in refs),'events:',len(base))
print('Top configurations:',report[:10])
best=report[0]
pool=[e for hits in groups.values() for e in events(hits,best['sep'])]
add=[e for e in pool if ((e['w_z']>=best['wz'] and e['w_corr']>=.22 and e['r_z']>=best['rz']) or (e['w_z']>=20 and e['w_corr']>=.35) or e['r_z']>=11) and not any(b['path']==e['path'] and abs(b['time_sec']-e['time_sec'])<=best['sep'] for b in base)]
out=Path('results/selection_prototype');out.mkdir(exist_ok=True)
(out/'report.json').write_text(json.dumps({'configurations':report,'best':best,'additions':add,'reference_comparison':[{'song':r['song'],'baseline':match(base,r),'prototype':match(base+add,r),'expected':r['expected']} for r in refs]},indent=2),encoding='utf8')
print('Saved',out)
