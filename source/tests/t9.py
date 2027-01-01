import os, sys, types, json, asyncio, time
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"; os.environ["DATA_DIR"]="/tmp/babel_test/data9"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"faster_whisper":{"WhisperModel":type("W",(),{"__init__":lambda s,*a,**k:None})},"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
P=main.parse_command
cases=[("Babel, hang up.","en","hangup"),("babble pause","en","pause"),("Babel resume","en","resume"),("Babel, say again","en","repeat"),("babel captions on","en","caps_on"),
 ("hang up","en",None),("Babel what is the price","en",None),("Babelfish is great","en",None),("巴别 挂断","zh","hangup"),("巴别暂停","zh","pause"),("Babel kata simu","sw","hangup"),("babel Hang up please","en","hangup")]
bad=[(t,l,P(t,l),w) for t,l,w in cases if P(t,l)!=w]; print("command parsing:",len(cases)-len(bad),"of",len(cases),"ok",bad or "")
class WS:
    def __init__(s): s.j=[]
    async def send_json(s,d): s.j.append(d)
async def run():
    me=main.Peer(WS(),"en","111"); ot=main.Peer(WS(),"zh","222"); main.rooms["r"]=[me,ot]
    main.users["111"]={"name":"Ann","lang":"en","captions":True}; main.users["222"]={"name":"Bao","lang":"zh","captions":False}
    seen=[]
    async def fake_interp(room,a,b,text): seen.append(text)
    main.interpret=fake_interp
    texts=iter([("hello there",True),("Babel pause",True),("this must be dropped",True),("Babel resume",True),("back again",True)])
    async def fake_tr(x,l,h=""): return next(texts)
    main.transcribe=fake_tr
    import numpy as np
    pcm=np.zeros(16000,dtype=np.int16).tobytes()
    for _ in range(5): await main.handle_segment("r",me,pcm,b"")
    print("pause/resume: translated =",seen,"| paused flag now:",me.muted,"| client told:",[x["c"] for x in me.ws.j if x["type"]=="cmd"])
    ended=[]
    async def fake_end(cid,reason,by=None): ended.append((cid,reason,by))
    main.end_call=fake_end; main.in_call["111"]="c9"
    texts=iter([("Babel, hang up",True)])
    await main.handle_segment("r",me,pcm,b"")
    print("spoken hang up ends the call:",ended)
    await main.handle_text("r",me,"typed hello"); print("typed text goes to translation:",seen[-1])
    me.ws.j.clear(); ot.ws.j.clear()
    await main.send_caption(me,ot,"hello","你好"); print("captions: Ann (on) got",me.ws.j,"| Bao (off) got",ot.ws.j)
asyncio.run(run())
from fastapi.testclient import TestClient
def until(ws,typ,pred=lambda m:True):
    for _ in range(25):
        m=ws.receive_json()
        if m["type"]==typ and pred(m): return m
    raise AssertionError("no "+typ)
with TestClient(main.app) as c:
    R=lambda n,l: c.post("/api/register",json={"name":n,"lang":l,"agree":True}).json()
    a,b=R("Ann","en"),R("Bao","zh")
    def connect(x): return c.websocket_connect(f"/signal?token={x['token']}")
    with connect(a) as wa, connect(b) as wb:
        until(wa,"state"); until(wb,"state")
        wa.send_json({"type":"pref","captions":True}); time.sleep(0.3); print("pref saved on server:",main.users[a["number"]]["captions"])
        wa.send_json({"type":"add","to":b["number"]}); until(wb,"state",lambda m:m["req_in"])
        wb.send_json({"type":"req_accept","from":a["number"]}); until(wa,"state",lambda m:m["contacts"])
        wa.send_json({"type":"call","to":b["number"]}); until(wa,"ringing"); i=until(wb,"incoming")
        wb.send_json({"type":"accept","call":i["call"]}); until(wa,"accepted"); until(wb,"accepted")
        got=[]
        async def rec(room,me_,other,text): got.append((me_.number,text))
        main.interpret=rec
        with c.websocket_connect(f"/ws/{i['call']}?token={b['token']}") as xb, c.websocket_connect(f"/ws/{i['call']}?token={a['token']}") as xa:
            until(xb,"peer"); until(xa,"peer")
            xb.send_text(json.dumps({"type":"say_text","text":"Hello from a typed message"})); time.sleep(0.6)
            print("typed message over the call socket reached translation:",[t for _,t in got])
            wa.send_json({"type":"hangup","call":i["call"]})
print("ALL DONE")
