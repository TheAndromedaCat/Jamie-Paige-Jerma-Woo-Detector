from pathlib import Path
import re, subprocess, wave, textwrap
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
import soundfile as sf
src=Path('results/cover_revision'); out=Path('results/cover_revision_video_v3'); out.mkdir(exist_ok=True); cards=out/'cards'; cards.mkdir(exist_ok=True)
fontdir=Path('C:/Windows/Fonts'); font=lambda n,b=False:ImageFont.truetype(str(fontdir/('segoeuib.ttf' if b else 'segoeui.ttf')),n)
rows=[l for l in (src/'compilation_tracklist.txt').read_text(encoding='utf8').splitlines() if l.startswith('#')]; pieces=[]; concat=[]; tracklist=[]; cursor=0
for i,line in enumerate(rows):
 parts=line.split(' | '); num=parts[0]; ts=parts[2].split('Orig: ')[1]; rel=parts[-2]; filename=parts[-1].split('clip=')[1]; path=rel.split('\\'); artist=path[0]; album=' / '.join(path[1:-1]); title=Path(path[-1]).stem; title=re.sub(r'^\d+\s+','',title); cut='[CUT' in line
 audio,sr=sf.read(src/'clips'/filename,dtype='float32',always_2d=True); n=min(int(.025*sr),len(audio)//2); audio[:n]*=np.linspace(0,1,n)[:,None]; audio[-n:]*=np.linspace(1,0,n)[:,None]; duration=len(audio)/sr; gap=0.5 if i<len(rows)-1 else 0; pieces.append(audio); pieces.append(np.zeros((int(gap*sr),2),np.float32));
 im=Image.new('RGB',(1920,1080),'#10141e'); d=ImageDraw.Draw(im); d.rectangle((0,0,1920,12),fill='#65d9cf'); d.text((100,80),'JERMAWOO  /  SAMPLE DETECTIONS',font=font(32,True),fill='#65d9cf'); d.text((100,160),f'{num} / {len(rows):03}',font=font(86,True),fill='white'); d.text((100,295),artist,font=font(48),fill='#a8b7cc'); y=370
 for l in textwrap.wrap(title,width=27)[:3]: d.text((100,y),l,font=font(52,True),fill='white'); y+=65
 d.text((100,650),album[:58],font=font(27),fill='#a8b7cc'); d.text((100,750),'ORIGINAL SONG TIMESTAMP',font=font(28,True),fill='#65d9cf'); d.text((100,790),ts,font=font(100,True),fill='white'); d.text((100,975),'JAMIEPEDIA  /  DOCUMENTED OCCURRENCE' if '[REFERENCE' in line else ('PARTIAL MATCH  /  CANDIDATE' if cut else 'FULL-SAMPLE DETECTION  /  CANDIDATE'),font=font(27),fill='#a8b7cc'); cover=Path(r'P:\Music\Vocal')/Path(rel).parent; cover=next((cover/n for n in ('cover.png','cover.jpg','cover.jpeg') if (cover/n).is_file()),cover/'cover.png'); 
 if cover.is_file():
  with Image.open(cover) as art:
   art=ImageOps.contain(art.convert('RGB'),(650,650),Image.Resampling.LANCZOS); im.paste(art,(1190+(650-art.width)//2,220+(650-art.height)//2))
 card=cards/f'{i+1:03}.png'; im.save(card); concat.extend([f"file 'cards/{card.name}'",f'duration {duration+gap:.6f}']); tracklist.append(f'{num} | Video: {cursor:.2f}s | Original: {ts} | {rel}'); cursor+=duration+gap
concat.append(f"file 'cards/{card.name}'"); (out/'cards.ffconcat').write_text('ffconcat version 1.0\n'+'\n'.join(concat)+'\n',encoding='utf8'); (out/'video_tracklist.txt').write_text('\n'.join(tracklist),encoding='utf8'); sf.write(out/'jermawoo_spaced.wav',np.concatenate(pieces),44100,subtype='PCM_16'); print('Prepared',len(rows),'cards; duration',cursor,flush=True)
subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(out/'cards.ffconcat'),'-i',str(out/'jermawoo_spaced.wav'),'-vf','fps=10,format=yuv420p','-c:v','libx264','-preset','ultrafast','-crf','20','-c:a','aac','-b:a','320k','-shortest','-movflags','+faststart',str(out/'jermawoo_compilation.mp4')],check=True); print('Video complete',flush=True)





