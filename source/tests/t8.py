import os, sys, types, json, asyncio, time
import numpy as np
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"; os.environ["DATA_DIR"]="/tmp/babel_test/data8"; os.environ["SUNBIRD_TOKEN"]="tok"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"faster_whisper":{"WhisperModel":type("W",(),{"__init__":lambda s,*a,**k:None})},"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
class Msg:
    def __init__(s,c): s.content=c
class Ch:
    def __init__(s,c): s.message=Msg(c)
class Resp:
    def __init__(s,c): s.choices=[Ch(c)]
calls={"ui":0,"fig":0}
class Comp:
    async def create(self,**k):
        sysm=k["messages"][0]["content"]
        if "interface strings" in sysm:
            calls["ui"]+=1; data=json.loads(k["messages"][1]["content"])
            out={kk:"[sw] "+vv for kk,vv in data.items()}
            first=next(iter(data)); out[first]="BROKEN {zz}"          # wrong placeholder must be rejected
            return Resp(json.dumps(out))
        if "Extract the key figures" in sysm:
            calls["fig"]+=1
            return Resp(json.dumps({"en":["5,000 pcs","$0.80 each"],"zh":["5,000 件","每件 $0.80"],"sw":["vipande 5,000"]}))
        return Resp("{}")
class Chat: completions=Comp()
class Fake: chat=Chat()
main.llm=Fake()
async def fake_sb(method, path, json=None, form_fn=None):
    if path=="/tasks/translate": return {"output":{"translated_text":"LG:"+json["text"]}}
main._sb_call=fake_sb
class WS:
    def __init__(s): s.j=[]
    async def send_json(s,d): s.j.append(d)
async def run():
    print("figs:",main._figs("5,000 boxes at 0.80"),main._figs("٥٠٠٠ و 5.000,50"),main._figs("fifty boxes"))
    me=main.Peer(WS(),"en","111"); ot=main.Peer(WS(),"zh","222")
    main.users["111"]={"name":"Ann","lang":"en","glossary":[{"term":"MOQ","hint":"minimum order quantity"},{"term":"Kasese Gold","hint":""}]}
    main.users["222"]={"name":"Bao","lang":"zh"}
    await main.readback("r",me,ot,"I want 5,000 pcs at $0.80","我要5000件，每件0.8美元",None)
    print("readback ok: speaker sees",me.ws.j[0]["items"],"| listener sees",ot.ws.j[0]["items"],"| warn",me.ws.j[0]["warn"])
    me.ws.j.clear(); ot.ws.j.clear()
    await main.readback("r",me,ot,"I want 5,000 pcs","我要500件",None)
    print("mismatch flagged:",me.ws.j[0]["warn"],ot.ws.j[0]["warn"])
    me.ws.j.clear()
    await main.readback("r",me,ot,"Hello there","你好",None); print("no figures -> no message:",me.ws.j==[])
    async def boom(**k): raise RuntimeError("down")
    main.llm.chat.completions.create=boom
    await main.readback("r",me,ot,"I want 5,000 pcs","我要5000件",None); print("LLM down -> raw digits fallback:",me.ws.j[-1]["items"])
    main.llm.chat.completions.create=Comp().create
    print("glossary prompt:", main.gloss_text("111"), "| whisper terms:", main.gloss_terms("111"))
    print("in system prompt:", "Kasese Gold (keep unchanged)" in main.system_prompt("en","zh",main.gloss_text("111")))
    # UI packs
    p=await main.ui_pack("sw"); en=main._ui_en()
    bad=next(iter(en)); print("ui sw keys:",len(p),"of",len(en),"| broken-placeholder string rejected:",bad not in p, "| sample:",list(p.items())[3])
    n=calls["ui"]; await main.ui_pack("sw"); print("cached (no new LLM call):",calls["ui"]==n)
    pl=await main.ui_pack("lg"); print("lg strings (Sunbird, placeholder strings stay English):",len(pl),"of",len(en))
    print("zh/en packs empty (hand-written):",await main.ui_pack("zh")=={} , await main.ui_pack("en")=={})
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
    print("/api/ui/sw:",len(c.get("/api/ui/sw").json()),"keys | /api/ui/zh:",c.get("/api/ui/zh").json())
    rows=c.get("/api/admin/ui",params={"key":"adm","lang":"sw"}).json()["rows"]; k=rows[5]["k"]
    c.post("/api/admin/ui",json={"key":"adm","lang":"sw","strings":{k:"OVERRIDDEN"}})
    print("admin override applied:",c.get("/api/ui/sw").json()[k]=="OVERRIDDEN", "| bad key rejected:",c.get("/api/admin/ui",params={"key":"no","lang":"sw"}).status_code)
    def connect(x): return c.websocket_connect(f"/signal?token={x['token']}")
    with connect(a) as wa, connect(b) as wb:
        until(wa,"state"); until(wb,"state")
        wa.send_json({"type":"gloss_add","term":"MOQ","hint":"minimum order quantity"}); s=until(wa,"state",lambda m:m["glossary"])
        wa.send_json({"type":"gloss_add","term":"moq","hint":"dup"}); wa.send_json({"type":"gloss_add","term":"FOB","hint":""})
        s=until(wa,"state",lambda m:len(m["glossary"])==2); print("glossary add + duplicate ignored:",[g["term"] for g in s["glossary"]])
        wa.send_json({"type":"gloss_del","i":0}); s=until(wa,"state",lambda m:len(m["glossary"])==1); print("glossary delete:",s["glossary"])
        wa.send_json({"type":"add","to":b["number"]}); until(wb,"state",lambda m:m["req_in"])
        wb.send_json({"type":"req_accept","from":a["number"]}); until(wa,"state",lambda m:m["contacts"])
        wa.send_json({"type":"call","to":b["number"]}); until(wa,"ringing"); i=until(wb,"incoming")
        wb.send_json({"type":"accept","call":i["call"]}); until(wa,"accepted"); until(wb,"accepted")
        with c.websocket_connect(f"/ws/{i['call']}?token={a['token']}") as xa, c.websocket_connect(f"/ws/{i['call']}?token={b['token']}") as xb:
            until(xa,"peer"); until(xb,"peer")
            xb.send_text(json.dumps({"type":"numbers_wrong"}))
            print("'numbers not right' reaches the speaker:",until(xa,"numbers_wrong",lambda m:True))
            wa.send_json({"type":"hangup","call":i["call"]})
print("ALL DONE")
