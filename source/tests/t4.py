import os, sys, types, json, asyncio
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"faster_whisper":{"WhisperModel":type("W",(),{"__init__":lambda s,*a,**k:None})},"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
os.environ["DATA_DIR"]="/tmp/babel_test/data"
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
class Msg:
    def __init__(s,c): s.content=c
class Ch:
    def __init__(s,c): s.message=Msg(c)
class Resp:
    def __init__(s,c): s.choices=[Ch(c)]
class Comp:
    async def create(self,**k): return Resp(json.dumps({"rows":[{"en":["Item","LED bulbs"],"zh":["商品","LED 灯泡"]}],"open":[{"en":"Delivery date?","zh":"交货日期？"}]}))
class Chat: completions=Comp()
class Fake: chat=Chat()
main.llm=Fake()
from fastapi.testclient import TestClient
def until(ws,typ,pred=lambda m:True):
    for _ in range(15):
        m=ws.receive_json()
        if m["type"]==typ and pred(m): return m
    raise AssertionError("no "+typ)
with TestClient(main.app) as c:
    R=lambda n,l: c.post("/api/register",json={"name":n,"lang":l,"agree":True}).json()
    a,b=R("Ann","en"),R("Bao","zh")
    with c.websocket_connect(f"/signal?token={a['token']}") as wa, c.websocket_connect(f"/signal?token={b['token']}") as wb:
        s=until(wa,"state"); print("start credits:",s["credits"]); until(wb,"state")
        wa.send_json({"type":"add","to":b["number"]}); until(wb,"state",lambda m:m["req_in"])
        wb.send_json({"type":"req_accept","from":a["number"]}); until(wa,"state",lambda m:m["contacts"])
        wa.send_json({"type":"call","to":b["number"]}); until(wa,"ringing"); i=until(wb,"incoming"); cid=i["call"]
        wb.send_json({"type":"accept","call":cid}); until(wa,"accepted"); until(wb,"accepted")
        main.transcripts[cid]=[{"n":a["number"],"src":"I want 5000 LED bulbs","tr":"x"}]
        wa.send_json({"type":"hangup","call":cid}); until(wb,"ended")
        ma=until(wa,"summary"); mb=until(wb,"summary")
        print("A rows (en):",ma["rec"]["rows"],"| open:",ma["rec"]["open"])
        print("B rows (zh):",mb["rec"]["rows"],"| open:",mb["rec"]["open"])
        print("caller credits now:",main.users[a["number"]]["credits"],"| callee credits:",main.users[b["number"]]["credits"])
        assert cid not in main.transcripts, "transcript not discarded"
        wb.send_json({"type":"confirm","call":cid})
        x=until(wb,"summary",lambda m:m["rec"]["conf_me"]); y=until(wa,"summary",lambda m:m["rec"]["conf_them"])
        print("confirm flows to both: ok")
        # admin
        st=c.get("/api/admin/stats",params={"key":"adm"}).json(); print("admin stats:",st["stats"]["calls"],"call,",round(st["stats"]["minutes"],2),"min")
        assert c.get("/api/admin/stats",params={"key":"no"}).status_code==403
        r=c.post("/api/admin/credit",json={"key":"adm","number":a["number"],"minutes":5}).json(); print("admin credit ->",r)
        # no credits blocks calls
        main.users[a["number"]]["credits"]=0
        wa.send_json({"type":"call","to":b["number"]}); print("no credits:",until(wa,"unavailable")["reason"])
    # summaries delivered on reconnect
    with c.websocket_connect(f"/signal?token={b['token']}") as wb2:
        l=until(wb2,"summaries"); print("summaries on reconnect:",len(l["list"]))
    assert c.get("/admin.html").status_code==200
print("ALL DONE")
