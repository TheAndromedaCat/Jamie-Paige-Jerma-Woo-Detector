from pathlib import Path
import json, shutil
src=Path('results/reference_revision')
out=Path('results/listening_revision')
out.mkdir(exist_ok=True)
(out/'clips').mkdir(exist_ok=True)
reject={17,47,71,82,110,123,124,125,126,127,27}
rows=[l for l in (src/'compilation_tracklist.txt').read_text(encoding='utf8').splitlines() if l.startswith('#')]
kept=[]; rejected=[]; mapping=[]
for l in rows:
    n=int(l[1:4])
    if n in reject:
        rejected.append({'old_number':n,'tracklist':l,'reason':'duplicate opening; keep 028' if n==27 else 'user listening rejection'})
        continue
    new=len(kept)+1
    filename=l.split('clip=')[1]
    newname=f'{new:03d}'+filename[3:]
    shutil.copy2(src/'clips'/filename,out/'clips'/newname)
    kept.append(f'#{new:03d}'+l[4:].replace(filename,newname))
    mapping.append({'old_number':n,'new_number':new})
(out/'compilation_tracklist.txt').write_text('\n'.join(kept)+'\n',encoding='utf8')
(out/'listening_review.json').write_text(json.dumps({'rejected':rejected,'mapping':mapping},indent=2),encoding='utf8')
print('Kept',len(kept),'removed',len(rejected))
