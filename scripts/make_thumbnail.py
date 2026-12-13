from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
ROOT=Path(__file__).resolve().parent.parent
rows=(ROOT/'results/cover_revision/compilation_tracklist.txt').read_text(encoding='utf8').splitlines()
folders=list(dict.fromkeys(Path(r'P:\Music\Vocal')/Path(l.split(' | ')[-2]).parent for l in rows if l.startswith('#')))
assert len(folders)==20,len(folders)
im=Image.new('RGB',(1920,1080),'#fff3d9')
d=ImageDraw.Draw(im)
d.rectangle((0,0,960,20),fill='#e54b35');d.rectangle((960,0,1920,20),fill='#83ad36')
d.rectangle((0,1060,1920,1080),fill='#37532b')
# Two rows of ten covers, with a large uninterrupted title in the middle.
size=174; gap=12; x0=(1920-(10*size+9*gap))//2
for i,folder in enumerate(folders):
    cover=next((folder/n for n in ('cover.png','cover.jpg','cover.jpeg') if (folder/n).is_file()),None)
    if cover is None: raise FileNotFoundError(folder)
    x=x0+(i%10)*(size+gap);y=49 if i<10 else 857
    d.rounded_rectangle((x-3,y-3,x+size+3,y+size+3),radius=5,fill='#37532b')
    with Image.open(cover) as art:
        art=ImageOps.contain(art.convert('RGB'),(size,size),Image.Resampling.LANCZOS)
        im.paste(art,(x+(size-art.width)//2,y+(size-art.height)//2))
def center(text,y,maxsize,color):
    for s in range(maxsize,20,-1):
        f=ImageFont.truetype(r'C:\Windows\Fonts\segoeuib.ttf',s)
        if d.textlength(text,font=f)<=1750:break
    d.text((960,y),text,font=f,fill=color,anchor='mt')
center('Jamie Paige',275,112,'#37532b')
center('jermawoo.wav',407,204,'#c43e29')
center('compilation',650,125,'#24351e')
d.rounded_rectangle((650,812,1270,824),radius=6,fill='#83ad36')
out=ROOT/'results'/'jermawoo_thumbnail.png';im.save(out)
print(out,im.size,len(folders))
