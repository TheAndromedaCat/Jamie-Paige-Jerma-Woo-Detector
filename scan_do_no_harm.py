from pathlib import Path
import json
import detector as d
import scan_partials as p
import build_compilation as b
root=Path(r"P:\Music\Vocal\Jamie Paige\Jamie Paige, Marcy Nabors, & Penny Parker - Do No Harm")
q,a,t,dur=d.load_trimmed_query("JERMA SCREAMS.wav")
k,_,f=d.build_query_template(q,t,dur)
p._init_worker(str(Path("JERMA SCREAMS.wav").resolve()),d.DEFAULT_SR)
full=[]; partial=[]; ridge=[]
for path in root.glob("*.wav"):
    r=d.scan_single_file(str(path),a,k,f)
    s=p._scan_one(str(path))
    if r.get('error') or s.get('error'): raise RuntimeError((r.get('error'),s.get('error')))
    full.extend(r['hits']);partial.extend(s['wave_hits']);ridge.extend(s['ridge_hits'])
    print(path.name,len(r['hits']),len(s['wave_hits']),len(s['ridge_hits']),flush=True)
selected=b.collect_confirmed_events({'all_hits':full},[],{'new_wave_hits':partial})
out=Path('results/do_no_harm');out.mkdir(exist_ok=True)
(out/'scan.json').write_text(json.dumps(dict(full=full,partial=partial,ridge=ridge,selected=selected),indent=2),encoding='utf8')
for e in selected:print(e['path'],e['time_sec'],e['cut_tag'],flush=True)
print('Selected',len(selected),flush=True)
