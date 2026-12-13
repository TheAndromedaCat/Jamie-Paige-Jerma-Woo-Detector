from pathlib import Path
import json, shutil
import build_compilation as b
src=Path('results/listening_revision')
out=Path('results/cover_revision');out.mkdir(exist_ok=True)
(out/'clips').mkdir(exist_ok=True)
rows=[l for l in (src/'compilation_tracklist.txt').read_text(encoding='utf8').splitlines() if l.startswith('#')]
for l in rows:
    f=l.split('clip=')[1];shutil.copy2(src/'clips'/f,out/'clips'/f)
for e in json.loads(Path('results/do_no_harm/scan.json').read_text(encoding='utf8'))['selected']:
    n=len(rows)+1;t=e['time_sec'];f=f"{n:03d}_Do_No_Harm_{b.fmt_ts(t).replace(':','m')}.wav"
    b.export_clip_ffmpeg(e['path'],t,str(out/'clips'/f))
    rel=str(Path(e['path']).relative_to(Path(r'P:\Music\Vocal')))
    rows.append(f"#{n:03d} | Comp: pending | Orig: {b.fmt_ts(t)} | p={e['pitch_st']:+.2f}st s={e['scale']:.2f}x{e['cut_tag']} | {rel} | clip={f}")
(out/'compilation_tracklist.txt').write_text('\n'.join(rows)+'\n',encoding='utf8')
s=Path('make_listening_video.py').read_text(encoding='utf-8-sig').replace('results/listening_revision_video','results/cover_revision_video').replace('results/listening_revision','results/cover_revision')
s=s.replace('from PIL import Image, ImageDraw, ImageFont','from PIL import Image, ImageDraw, ImageFont, ImageOps')
s=s.replace("width=42","width=27").replace("font(68,True)","font(52,True)").replace("y+=82","y+=65").replace("album[:100]","album[:58]").replace("font(34)","font(27)")
s=s.replace("card=cards/f'{i+1:03}.png'; im.save(card);", """cover=Path(r'P:\\Music\\Vocal')/Path(rel).parent/'cover.png'; 
 if cover.is_file():
  with Image.open(cover) as art:
   art=ImageOps.contain(art.convert('RGB'),(650,650),Image.Resampling.LANCZOS); im.paste(art,(1190+(650-art.width)//2,220+(650-art.height)//2))
 card=cards/f'{i+1:03}.png'; im.save(card);""")
Path('make_cover_video.py').write_text(s,encoding='utf8')
print('Prepared',len(rows),'clips')
