import os, sys, types
sys.modules.setdefault("pywebpush", __import__("types").ModuleType("pywebpush"))
import os, sys, types
os.environ["XAI_API_KEY"]="x"
fw=types.ModuleType("faster_whisper")
class WM:
    def __init__(self,*a,**k): pass
fw.WhisperModel=WM; sys.modules["faster_whisper"]=fw
vd=types.ModuleType("webrtcvad")
class Vad:
    def __init__(self,*a): pass
    def is_speech(self,f,sr): return False
vd.Vad=Vad; sys.modules["webrtcvad"]=vd
sys.modules["edge_tts"]=types.ModuleType("edge_tts")
oa=types.ModuleType("openai")
class AsyncOpenAI:
    def __init__(self,*a,**k): pass
oa.AsyncOpenAI=AsyncOpenAI; sys.modules["openai"]=oa
sys.path.insert(0,"/tmp/babel_test")
import babel_app as main
main.USERS_FILE=main.Path("/tmp/babel_test/users_test.json")
from fastapi.testclient import TestClient
def until(ws,typ,pred=lambda m:True):
    for _ in range(12):
        m=ws.receive_json()
        if m["type"]==typ and pred(m): return m
    raise AssertionError("no "+typ)
with TestClient(main.app) as c:
    R=lambda n,l: c.post("/api/register",json={"name":n,"lang":l,"agree":True}).json()
    a,b,d=R("Ann","en"),R("Bao","zh"),R("Dee","en")
    assert a["invite"] and c.get("/api/me",params={"token":a["token"]}).json()["invite"]==a["invite"]
    with c.websocket_connect(f"/signal?token={a['token']}") as wa, c.websocket_connect(f"/signal?token={b['token']}") as wb:
        until(wa,"state"); until(wb,"state")
        wa.send_json({"type":"call","to":b["number"]}); print("call w/o contact:",until(wa,"unavailable")["reason"])
        wa.send_json({"type":"add","to":b["number"]}); print("add:",until(wa,"add_result"))
        s=until(wb,"state",lambda m:m["req_in"]); print("B sees request from:",s["req_in"][0]["name"])
        wa.send_json({"type":"add","to":b["number"]}); print("dup add:",until(wa,"add_result")["reason"])
        wb.send_json({"type":"req_accept","from":a["number"]})
        sa=until(wa,"state",lambda m:m["contacts"]); sb=until(wb,"state",lambda m:m["contacts"])
        print("A contacts:",[(x["name"],x["online"]) for x in sa["contacts"]],"| B contacts:",[(x["name"],x["online"]) for x in sb["contacts"]])
        wa.send_json({"type":"call","to":b["number"]})
        r=until(wa,"ringing"); i=until(wb,"incoming"); print("ringing/incoming ok")
        wb.send_json({"type":"accept","call":i["call"]}); until(wa,"accepted"); until(wb,"accepted")
        wa.send_json({"type":"hangup","call":i["call"]}); print("ended:",until(wb,"ended")["reason"])
        # invite link
        with c.websocket_connect(f"/signal?token={d['token']}") as wd:
            until(wd,"state")
            wd.send_json({"type":"join_invite","code":a["invite"]}); print("invite:",until(wd,"add_result"))
            sa=until(wa,"state",lambda m:len(m["contacts"])==2); print("A now has:",sorted(x["name"] for x in sa["contacts"]))
            wd.send_json({"type":"join_invite","code":"bogus"}); print("bad code:",until(wd,"add_result")["reason"])
            wa.send_json({"type":"remove","number":d["number"]})
            sa=until(wa,"state",lambda m:len(m["contacts"])==1); print("after remove A has:",[x["name"] for x in sa["contacts"]])
with TestClient(main.app) as c:
    r=c.get("/"); assert r.status_code==200 and "emptyTitle" in r.text and "p-keypad" not in r.text
    print("page served: ok")
print("ALL DONE")
