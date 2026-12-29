import os, json, urllib.request, urllib.parse
from datetime import datetime, timezone

BOT=os.environ["TLM_BOT_TOKEN"]; CHAT=os.environ["TLM_CHAT_ID"]
STATE="tlm_state.json"

def send(msg):
    data=urllib.parse.urlencode({"chat_id":CHAT,"text":msg}).encode()
    urllib.request.urlopen(f"https://api.telegram.org/bot{BOT}/sendMessage",data=data,timeout=20)

def candles():
    url="https://www.okx.com/api/v5/market/candles?instId=XAU-USDT-SWAP&bar=15m&limit=100"
    req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
    d=json.load(urllib.request.urlopen(req,timeout=20))["data"]
    rows=sorted(d,key=lambda x:int(x[0]))
    return [{"t":int(r[0]),"o":float(r[1]),"h":float(r[2]),"l":float(r[3]),"c":float(r[4])} for r in rows]

def ema(vals,span):
    k=2/(span+1); e=vals[0]; out=[e]
    for v in vals[1:]:
        e=v*k+e*(1-k); out.append(e)
    return out

def main():
    cs=candles(); closes=[x["c"] for x in cs]; e16=ema(closes,16)
    state={}
    if os.path.exists(STATE):
        state=json.load(open(STATE))
    # check open trade result on latest closed candle
    last=cs[-2]
    if state.get("open"):
        t=state["open"]; res=None
        if t["side"]>0:
            if last["l"]<=t["sl"]: res="SL HIT ❌ -1R"
            elif last["h"]>=t["tp"]: res="TP HIT ✅ +10R"
        else:
            if last["h"]>=t["sl"]: res="SL HIT ❌ -1R"
            elif last["l"]<=t["tp"]: res="TP HIT ✅ +10R"
        if res:
            send(f"[TLM 16EMA] GOLD {res}\nEntry {t['entry']:.2f} | SL {t['sl']:.2f} | Target {t['tp']:.2f}\nPaper trade only")
            state["open"]=None
    # new setup on last closed candle
    i=len(cs)-2
    if not state.get("open") and state.get("last_signal")!=cs[i]["t"]:
        side=0
        if cs[i]["c"]<e16[i] and cs[i]["h"]>=e16[i] and cs[i]["c"]>cs[i]["o"] and cs[i-2]["c"]<e16[i-2]: side=1
        elif cs[i]["c"]>e16[i] and cs[i]["l"]<=e16[i] and cs[i]["c"]<cs[i]["o"] and cs[i-2]["c"]>e16[i-2]: side=-1
        if side:
            entry=cs[i]["c"]; sl=cs[i]["l"] if side>0 else cs[i]["h"]; risk=abs(entry-sl)
            if risk>=0.5:
                tp=entry+side*10*risk
                state["open"]={"side":side,"entry":entry,"sl":sl,"tp":tp}
                state["last_signal"]=cs[i]["t"]
                send(f"[TLM 16EMA] GOLD {'BUY 🟢' if side>0 else 'SELL 🔴'}\nEntry {entry:.2f}\nSL {sl:.2f} (risk ${risk:.2f})\nTarget 1:10 → {tp:.2f}\n⚠️ Paper trade only. Win rate ~12%, lambe loss streak aate hain.")
    json.dump(state,open(STATE,"w"))

if __name__=="__main__":
    main()
