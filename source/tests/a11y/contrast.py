def lin(c):
    c/=255; return c/12.92 if c<=0.03928 else ((c+0.055)/1.055)**2.4
def L(rgb): r,g,b=rgb; return 0.2126*lin(r)+0.7152*lin(g)+0.0722*lin(b)
def hx(h): h=h.lstrip('#'); return tuple(int(h[i:i+2],16) for i in (0,2,4))
def blend(fg,bg,a): return tuple(round(f*a+b*(1-a)) for f,b in zip(fg,bg))
def cr(a,b):
    la,lb=sorted((L(a),L(b)),reverse=True); return (la+0.05)/(lb+0.05)
mist,soft,ink,teal,night,red,green,amber=map(hx,["#E9EEF1","#F6F8F9","#14232B","#0E6B6B","#0F1D24","#C9372C","#1E9E57","#E8A33D"])
white=(255,255,255)
rows=[("Body text (ink on mist)",ink,mist,4.5),
("Hint/subtext (ink 70% on mist)",blend(ink,mist,.7),mist,4.5),
("Inactive tab label (ink 60% on soft)",blend(ink,soft,.6),soft,4.5),
("Link/teal text on mist",teal,mist,4.5),
("White on teal button",white,teal,4.5),
("Danger text (red on mist)",red,mist,4.5),
("White on red end-call",white,red,4.5),
("White on green call button (icon)",white,green,3.0),
("Dark text on amber warning",night,amber,4.5),
("Call screen secondary text (#B8C7CF on night)",hx("#B8C7CF"),night,4.5),
("Call screen note (white 60% on night)",blend(white,night,.6),night,4.5),
("Default placeholder (#757575 on soft)",hx("#757575"),soft,4.5)]
for n,f,b,t in rows: print(f"{cr(f,b):5.2f}  {'PASS' if cr(f,b)>=t else 'FAIL'}  (need {t})  {n}")
