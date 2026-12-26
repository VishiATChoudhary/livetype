"""Drive the page with real key events in a throwaway headless Chrome and report latency.

usage: measure_browser.py [compare]    (server must be running; saves frames to /tmp/livetype)
"""
import asyncio, base64, json, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from websockets.asyncio.client import connect
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path("/tmp/livetype"); OUT.mkdir(exist_ok=True)
QS = [("What is the capital of Austria?", 4, "ralia?"), ("Who wrote Hamlet?", 7, "Harry Potter?"),
      ("What color is the sky?", 8, "a banana?"), ("Why is the sky blue?", 5, "red at sunset?")]

async def main():
    url = "http://127.0.0.1:8737/" + ("?compare" if "compare" in sys.argv else "")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        pr = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={prof}",
                               "--window-size=1440,900", "--no-first-run", "about:blank"], stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                await asyncio.sleep(.25)
                try: tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json")); break
                except OSError: pass
            page = next(t for t in tabs if t["type"] == "page")
            async with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
                n = 0
                async def cdp(method, **params):
                    nonlocal n; n += 1; me = n
                    await ws.send(json.dumps({"id": me, "method": method, "params": params}))
                    while (m := json.loads(await ws.recv())).get("id") != me: pass
                    if "error" in m: raise RuntimeError(m["error"])
                    return m["result"]
                async def js(x): return (await cdp("Runtime.evaluate", expression=x, returnByValue=True))["result"].get("value")
                async def shot(name):
                    (OUT / f"{name}.jpg").write_bytes(base64.b64decode((await cdp("Page.captureScreenshot", format="jpeg", quality=70))["data"]))
                async def key(ch):
                    if ch == "\b":
                        for t in ("keyDown", "keyUp"): await cdp("Input.dispatchKeyEvent", type=t, key="Backspace", code="Backspace", windowsVirtualKeyCode=8)
                    else: await cdp("Input.dispatchKeyEvent", type="char", text=ch)
                async def settle():
                    for _ in range(100):
                        await asyncio.sleep(.1)
                        if await js("settled"): return
                text = "(s=>[...document.querySelectorAll(s+' .t:not([hidden])')].map(e=>e.textContent).join(''))"
                await cdp("Page.navigate", url=url); await asyncio.sleep(1.5)
                for i, (first, back, rest) in enumerate(QS):
                    await js("q.value='';q.dispatchEvent(new Event('input'));q.focus()"); await asyncio.sleep(.4)
                    for j, ch in enumerate(first + "|" + "\b" * back + rest):
                        if ch == "|":
                            await settle(); print("  settled:", first, "->", await js(text + "('#diff')")); await shot(f"{i}-a"); continue
                        await key(ch); await asyncio.sleep(.11)
                        if j in (12, len(first) + back + 1): await shot(f"{i}-mid{j}")
                    print("  mid-typing, last key:", await js(text + "('#diff')"))
                    await settle(); print("  settled:", await js("q.value"), "->", await js(text + "('#diff')")); await shot(f"{i}-b")
                s = await js("stats")
                for k, v in s.items():
                    v = sorted(v)
                    if v: print(f"{k:8} n={len(v):3} min {v[0]:.0f}  median {v[len(v)//2]:.0f}  p90 {v[int(len(v)*.9)]:.0f}")
        finally:
            pr.terminate(); pr.wait()
asyncio.run(main())
