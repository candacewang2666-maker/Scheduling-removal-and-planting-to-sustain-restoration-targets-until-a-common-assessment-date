"""Rebuild the gap figure from reachable_states.py output. Requires Pillow."""
import csv
from pathlib import Path
from math import exp
from PIL import Image,ImageDraw,ImageFont
base=Path(__file__).resolve().parent
with (base/'data/extensions/cessation_schedules.csv').open() as f:
    rows=list(csv.DictReader(f))
def best(rule):
    return min((x for x in rows if x[rule]=='True'),key=lambda x:float(x['J']))
a,b=best('windows'),best('full')
assert (a['removal'],b['removal'])==('11110000','11100100')
def val(row,t):
    w,u,v=[float(row[k]) for k in ('W','uW','vW')]
    assert t>=w
    A,B=exp(.095*(t-w)),exp(.09*(t-w))
    return v*B/(1+u*(A-1)/.95+v*(B-1)/.9)
for row in [a,b]:
    t=float(row['W'])+float(row['s_peak'])
    assert abs(val(row,t)-float(row['max_v']))<1e-10
S=8
img=Image.new('RGB',(S*470,S*164),'white')
d=ImageDraw.Draw(img)
ink='#202B32';grey='#506472';blue='#205F88';red='#BA501E';teal='#00796F'
def xy(x,y):return round(x*S),round(y*S)
def line(points,col=grey,width=.55):
    d.line([xy(*p) for p in points],fill=col,width=round(width*S),joint="curve")
def label(x,y,msg,size=8,c=ink,anchor='mm',bold=False):
    font=None
    for kind in (f'/System/Library/Fonts/Supplemental/Arial{" Bold" if bold else ""}.ttf',
                 'arialbd.ttf' if bold else 'arial.ttf','DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'):
        try:
            font=ImageFont.truetype(kind,round(size*S));break
        except OSError: pass
    if font is None:raise FileNotFoundError("Install Arial or DejaVu Sans")
    d.text(xy(x,y),msg,fill=c,font=font,anchor=anchor)
def dot(x,y,col,r=2.25):
    d.ellipse([xy(x-r,y-r),xy(x+r,y+r)],fill=col,outline='white',width=S//2)
def chart(l,r,t1,t2,lo,hi,ys,ts,left=True):
    top,base=25,133
    X=lambda t:l+(r-l)*(t-t1)/(t2-t1)
    Y=lambda v:base-(base-top)*(v-lo)/(hi-lo)
    if left:
        for s,e in [(25,35),(50,60)]:
            d.rectangle([xy(X(s),top),xy(X(e),base)],fill='#E9F1F6')
        for t,txt in [(30,'First 10'),(42.5,'Gap'),(55,'Last 10')]:
            label(X(t),top-6,txt,7.6,grey)
    for y in ys:
        if y!=.05:line([(l,Y(y)),(r,Y(y))],'#DAE2E6',.38)
        label(l-5,Y(y),f'{y:.3f}' if left else f'{y:.4f}',7.4,anchor='rm')
        line([(l-2.5,Y(y)),(l,Y(y))])
    for x in ts:
        line([(X(x),base),(X(x),base+2.5)])
        label(X(x),base+9,str(x),7.6)
    line([(l,top),(l,base),(r,base)])
    label((l+r)/2,156,'Model time',8.5)
    for x in range(l,r,6):
        line([(x,Y(.05)),(min(r,x+3.5),Y(.05))],red,.85)
    for row,col in ([(a,blue)] if left else [(a,blue),(b,teal)]):
        start=max(t1,float(row['W']))
        tt=[start+i*(t2-start)/1000 for i in range(1001)]
        vv=[val(row,t) for t in tt]
        coords=[(X(t),Y(v)) for t,v in zip(tt,vv)]
        line(coords,col,1.5)
        if row==a:
            line([p for p,v in zip(coords,vv) if v>.05],red,1.6)
    if left:
        for t in [35,50]:
            dot(X(t),Y(val(a,t)),blue)
        label(X(42.5),Y(.0475),'Both windows pass',7.6,blue,bold=True)
        label(X(42.5),Y(.047),'Peak exceeds 0.05',7.6,red)
    else:
        t=float(a['W'])+float(a['sv'])
        y=val(a,t)
        dot(X(t),Y(y),red,2.5)
        line([(X(t),Y(y)-3),(X(t)+5,26)],red,.65)
        label(X(t)+5,20,'Check at 42.49',7.8,red,bold=True)
        label(X(48.4),Y(.05011),'Early',7.7,blue,bold=True)
        dot(X(37.5),Y(val(b,37.5)),teal)
        label(X(44.4),Y(.04936),'Later final removal',7.8,teal,bold=True)
label(1,6,'a',10,bold=True,anchor='lm');label(30,6,'Invader density after early treatment',9,bold=True,anchor='lm')
label(242,6,'b',10,bold=True,anchor='lm');label(281,6,'Invader density in the gap',9,bold=True,anchor='lm')
chart(30,222,25,60,.0453,.0508,[.046,.047,.048,.049,.050],[25,30,35,40,45,50,55,60])
chart(281,462,35,50,.0489,.05045,[.049,.0495,.050],[35,37.5,40,42.5,45,47.5,50],False)
img.save(base/'images/cessation_gap.png',dpi=(576,576))
