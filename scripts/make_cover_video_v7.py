from pathlib import Path
import re, subprocess, wave, textwrap
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
import soundfile as sf
src=Path('results/cover_revision'); out=Path('results/cover_revision_video_v7'); out.mkdir(exist_ok=True); cards=out/'cards'; cards.mkdir(exist_ok=True)
fontdir=Path('C:/Windows/Fonts'); font=lambda n,b=False:ImageFont.truetype(str(fontdir/('segoeuib.ttf' if b else 'segoeui.ttf')),n)
rows=[l for l in (src/'compilation_tracklist.txt').read_text(encoding='utf8').splitlines() if l.startswith('#')]; pieces=[]; concat=[]; tracklist=[]; cursor=0
from functools import lru_cache
import json
@lru_cache(None)
def names(rel):
 p=Path(rel); artist=p.parts[0]; album=p.parent.name; title=p.stem
 m=re.search(r' - \d+\s+(.+)$',title)
 if m: title=m.group(1)
 else: title=re.sub(r'^\d+\s+','',title); title=re.sub(r'^'+re.escape(artist)+r' - ','',title,flags=re.I)
 if ' - ' in album:
  credit,album=album.split(' - ',1)
  if credit.lower().startswith(artist.lower()) or ' x ' in credit.lower() or ' & ' in credit: artist=credit
  else: album=credit+' - '+album
 try:
  tags=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format_tags','-of','json',str(Path(r'P:\Music\Vocal')/p)]))['format'].get('tags',{})
  tags={k.lower():v for k,v in tags.items()}; title=tags.get('title') or title; artist=tags.get('artist') or artist; album=tags.get('album') or album
 except Exception: pass
 return artist,title,album
from fontTools.ttLib import TTFont
@lru_cache(None)
def cmap(name):
 with TTFont(str(fontdir/name),fontNumber=0) as f: return set(f.getBestCmap())
@lru_cache(None)
def fallback(value,bold):
 candidates=['segoeuib.ttf' if bold else 'segoeui.ttf','msyhbd.ttc' if bold else 'msyh.ttc','YuGothB.ttc' if bold else 'YuGothR.ttc','msgothic.ttc','seguisym.ttf','simsun.ttc']
 chars={ord(c) for c in value if not c.isspace()}
 for name in candidates:
  if chars<=cmap(name):
   if name!=candidates[0]: print('Fallback:',name,value,flush=True)
   return name
 return candidates[0]

@lru_cache(None)
def glyphfont(c,size,bold):
 names=['segoeuib.ttf' if bold else 'segoeui.ttf','msyhbd.ttc' if bold else 'msyh.ttc','YuGothB.ttc' if bold else 'YuGothR.ttc','msgothic.ttc','seguisym.ttf','simsun.ttc','cambria.ttc','arial.ttf','seguiemj.ttf']
 for name in names:
  if ord(c) in cmap(name):return ImageFont.truetype(str(fontdir/name),size)
 raise ValueError('Missing glyph '+repr(c))
def runs(value,size,bold):
 result=[]
 for c in value:
  f=glyphfont(c,size,bold)
  if result and result[-1][1] is f:result[-1]=(result[-1][0]+c,f)
  else:result.append((c,f))
 return result
def width(draw,value,size,bold):return sum(draw.textlength(t,font=f) for t,f in runs(value,size,bold))
def paint(draw,value,x,y,size,bold,color):
 for t,f in runs(value,size,bold):
  draw.text((x,y+size),t,font=f,fill=color,anchor='ls');x+=draw.textlength(t,font=f)
def fit(draw,value,x,y,w,h,maxsize,bold=False,color='#24351e'):
 for size in range(maxsize,11,-1):
  f=ImageFont.truetype(str(fontdir/fallback(value,bold)),size); lines=[]; line=''
  for word in value.split():
   test=(line+' '+word).strip()
   if width(draw,test,size,bold)>w and line: lines.append(line);line=word
   else:line=test
  if line:lines.append(line)
  step=int(size*1.25)
  if len(lines)*step<=h and all(width(draw,l,size,bold)<=w for l in lines):
   for j,l in enumerate(lines):paint(draw,l,x,y+j*step,size,bold,color)
   return
 raise ValueError('Cannot fit '+value)

for i,line in enumerate(rows):
 parts=line.split(' | '); num=parts[0]; ts=parts[2].split('Orig: ')[1]; rel=parts[-2]; filename=parts[-1].split('clip=')[1]; path=rel.split('\\'); artist=path[0]; album=' / '.join(path[1:-1]); title=Path(path[-1]).stem; title=re.sub(r'^\d+\s+','',title); cut='[CUT' in line; artist,title,album=names(rel)
 audio,sr=sf.read(src/'clips'/filename,dtype='float32',always_2d=True); n=min(int(.025*sr),len(audio)//2); audio[:n]*=np.linspace(0,1,n)[:,None]; audio[-n:]*=np.linspace(1,0,n)[:,None]; duration=len(audio)/sr; gap=0.25 if i<len(rows)-1 else 0; pieces.append(audio); pieces.append(np.zeros((int(gap*sr),2),np.float32));
 im=Image.new('RGB',(1920,1080),'#fff3d9'); d=ImageDraw.Draw(im); d.rectangle((0,0,960,16),fill='#e54b35'); d.rectangle((960,0,1920,16),fill='#83ad36'); d.rectangle((0,1064,1920,1080),fill='#37532b'); d.rounded_rectangle((1168,198,1862,892),radius=22,fill='#dbe8ad'); d.text((100,80),'JERMAWOO  /  SAMPLE DETECTIONS',font=font(32,True),fill='#c43e29'); d.text((100,160),f'{num} / {len(rows):03}',font=font(86,True),fill='#24351e'); fit(d,artist,100,285,1050,90,42,color='#37532b'); y=390
 fit(d,title,100,y,1050,240,72,True)
 fit(d,album,100,650,1050,90,34,color='#37532b'); d.text((100,750),'ORIGINAL SONG TIMESTAMP',font=font(28,True),fill='#c43e29'); d.text((100,790),ts,font=font(100,True),fill='#24351e'); d.text((100,975),'JAMIEPEDIA  /  DOCUMENTED OCCURRENCE' if '[REFERENCE' in line else ('PARTIAL MATCH  /  CANDIDATE' if cut else 'FULL-SAMPLE DETECTION  /  CANDIDATE'),font=font(27),fill='#37532b'); cover=Path(r'P:\Music\Vocal')/Path(rel).parent; cover=next((cover/n for n in ('cover.png','cover.jpg','cover.jpeg') if (cover/n).is_file()),cover/'cover.png'); 
 if cover.is_file():
  with Image.open(cover) as art:
   art=ImageOps.contain(art.convert('RGB'),(650,650),Image.Resampling.LANCZOS); im.paste(art,(1190+(650-art.width)//2,220+(650-art.height)//2))
 card=cards/f'{i+1:03}.png'; im.save(card); concat.extend([f"file 'cards/{card.name}'",f'duration {duration+gap:.6f}']); tracklist.append(f'{num} | Video: {cursor:.2f}s | Original: {ts} | {artist} | {title} | {album}'); cursor+=duration+gap
concat.append(f"file 'cards/{card.name}'"); (out/'cards.ffconcat').write_text('ffconcat version 1.0\n'+'\n'.join(concat)+'\n',encoding='utf8'); (out/'video_tracklist.txt').write_text('\n'.join(tracklist),encoding='utf8'); sf.write(out/'jermawoo_spaced.wav',np.concatenate(pieces),44100,subtype='PCM_16'); print('Prepared',len(rows),'cards; duration',cursor,flush=True)
subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(out/'cards.ffconcat'),'-i',str(out/'jermawoo_spaced.wav'),'-vf','fps=20,format=yuv420p','-c:v','libx264','-preset','ultrafast','-crf','20','-c:a','aac','-b:a','320k','-shortest','-movflags','+faststart',str(out/'jermawoo_compilation.mp4')],check=True); print('Video complete',flush=True)






