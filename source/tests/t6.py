import os, sys, types, json, time
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"; os.environ["DATA_DIR"]="/tmp/babel_test/data6"; os.environ["CONTACT_EMAIL"]="help@example.org"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"faster_whisper":{"WhisperModel":type("W",(),{"__init__":lambda s,*a,**k:None})},"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
pushed=[]
main._send_push=lambda sub,payload: pushed.append((sub["endpoint"],payload))
from fastapi.testclient import TestClient
def until(ws,typ,pred=lambda m:True):
    for _ in range(20):
        m=ws.receive_json()
        if m["type"]==typ and pred(m): return m
    raise AssertionError("no "+typ)
with TestClient(main.app) as c:
    assert c.post("/api/register",json={"name":"x","lang":"en"}).status_code==400; print("register needs consent: ok")
    R=lambda n,l: c.post("/api/register",json={"name":n,"lang":l,"agree":True}).json()
    a,b,d=R("Ann","en"),R("Bao","zh"),R("Dee","en")
    assert len(a["recovery"])==12
    me=c.get("/api/me",params={"token":a["token"]}).json(); assert me["recovery"]==a["recovery"]
    assert c.post("/api/restore",json={"number":a["number"],"code":"WRONG"}).status_code==404
    code=a["recovery"][:4]+"-"+a["recovery"][4:8]+"-"+a["recovery"][8:]
    r=c.post("/api/restore",json={"number":a["number"],"code":code.lower()}).json(); assert r["token"]==a["token"]; print("recovery restore: ok")
    for p in ("/privacy.html","/terms.html"):
        t=c.get(p).text; assert "help@example.org" in t or p=="/terms.html"; assert c.get(p).status_code==200
    print("legal pages served: ok"); assert c.get("/api/push-key").json()["key"]; print("push key present: ok")
    def connect(x): return c.websocket_connect(f"/signal?token={x['token']}")
    with connect(a) as wa, connect(b) as wb:
        until(wa,"state"); until(wb,"state")
        wa.send_json({"type":"add","to":b["number"]}); until(wb,"state",lambda m:m["req_in"])
        wb.send_json({"type":"req_accept","from":a["number"]}); until(wa,"state",lambda m:m["contacts"])
        # top-up request + admin approval
        wb.send_json({"type":"topup_request","ref":"MOMO123"}); until(wb,"topup_ack")
        pend=c.get("/api/admin/topups",params={"key":"adm"}).json(); assert pend and pend[0]["ref"]=="MOMO123"
        c.post("/api/admin/topups/act",json={"key":"adm","id":pend[0]["id"],"approve":True,"minutes":30})
        s=until(wb,"state",lambda m:m["credits"]==50); print("top-up approved ->",s["credits"],"minutes")
        # push subscription then B goes offline
        wb.send_json({"type":"push_sub","sub":{"endpoint":"https://push.example/abc","keys":{"p256dh":"k","auth":"a"}}})
        wb.send_json({"type":"push_sub","sub":{"endpoint":"http://bad","keys":{}}}); time.sleep(0.3)
        assert len(main.users[b["number"]]["push"])==1
    time.sleep(0.3)
    with connect(a) as wa:
        until(wa,"state"); wa.send_json({"type":"call","to":b["number"]})
        r=until(wa,"ringing"); time.sleep(0.5)
        print("push sent to offline callee:",pushed[-1][0],pushed[-1][1])
        with connect(b) as wb:
            inc=until(wb,"incoming"); print("callee gets incoming on reconnect:",inc["name"])
            wb.send_json({"type":"accept","call":inc["call"]}); until(wa,"accepted"); print("call answered after push: ok")
            wa.send_json({"type":"hangup","call":inc["call"]}); until(wb,"ended")
    time.sleep(0.5)
    # block
    with connect(a) as wa, connect(b) as wb:
        until(wa,"state"); until(wb,"state")
        wb.send_json({"type":"remove","number":a["number"],"block":True}); until(wa,"state",lambda m:not m["contacts"])
        wa.send_json({"type":"add","to":b["number"]}); print("blocked add looks ok to sender:",until(wa,"add_result")["ok"])
        time.sleep(0.3); assert not main.users[b["number"]]["req_in"]; print("blocked: no request reached B: ok")
    # delete account via invite flow
    with connect(a) as wa, connect(d) as wd:
        until(wa,"state"); until(wd,"state")
        wd.send_json({"type":"join_invite","code":a["invite"]}); until(wa,"state",lambda m:m["contacts"])
        wd.send_json({"type":"delete_account"}); until(wd,"deleted")
        until(wa,"state",lambda m:not m["contacts"]); print("account deleted, contact removed: ok")
    assert c.get("/api/me",params={"token":d["token"]}).status_code==404
    main._backup(); fs=sorted(os.listdir("/tmp/babel_test/data6/backups")); print("backups:",fs)
print("ALL DONE")
