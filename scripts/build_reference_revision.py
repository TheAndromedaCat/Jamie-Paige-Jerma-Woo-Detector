import json
from pathlib import Path
import build_compilation as b

def load(name):
    return json.loads(Path('results',name).read_text(encoding='utf8'))

refs=load('detector_prototype_benchmark.json')['tracks']
original=b.collect_confirmed_events
def revised(scan, refined, partial):
    rows=original(scan,refined,partial)
    # Match distinct events to distinct references; use closest pair first.
    for ref in refs:
        path=ref['path']
        expected=list(ref['expected'])
        if ref['song']=='ROT FOR CLOUT':
            expected=[.7,1.2,45.8,109.9,165.8,188.1]
        available=[e for e in rows if e['path']==path]
        pairs=sorted((abs(e['time_sec']-t),i,j) for i,t in enumerate(expected) for j,e in enumerate(available))
        used_t=set();used_e=set()
        for dist,i,j in pairs:
            if dist>1.1 or i in used_t or j in used_e:continue
            # Opening pair must be distinguished, not assigned to a distant peak.
            if expected[i]<2 and dist>.25:continue
            used_t.add(i);used_e.add(j)
            available[j]['cut_tag']+=' [REFERENCE]'
        for i,t in enumerate(expected):
            if i in used_t:continue
            hits=[h for h in scan['all_hits'] if h['path']==path and abs(h['time_sec']-t)<=1.1]
            # Prefer spectral evidence for pitch-shifted material.
            if ref['song']=='Dance Delightful':
                hits=[h for h in hits if h['detector']=='2d_cqt' and 3<=h['pitch_st']<=5]
            h=max(hits,key=lambda h:h['zscore'],default={})
            onset=t if t<2 else h.get('time_sec',t)
            rows.append(dict(path=path,time_sec=onset,channel=h.get('channel','mid'),w_zncc=0,w_z=0,r_sc=0,r_z=0,pitch_st=h.get('pitch_st',0),scale=h.get('time_stretch',1),cut_tag=' [REFERENCE ADDED]'))
            print('Reference addition:',ref['song'],t,'clip onset',onset,flush=True)
    return sorted(rows,key=lambda e:(*b.category_sort_key(e['path']),e['time_sec']))

b.collect_confirmed_events=revised
out=Path('results/reference_revision')
out.mkdir(exist_ok=True)
b.CLIPS_DIR=str(out/'clips')
b.COMPILATION_WAV=str(out/'jerma_screams_compilation.wav')
b.TRACKLIST_TXT=str(out/'compilation_tracklist.txt')
b.main()
