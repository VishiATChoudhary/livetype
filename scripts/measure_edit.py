"""Drive the edit page with real key events in a throwaway headless Chrome and report latency.

usage: measure_edit.py    (server must be running; saves frames to /tmp/livetype)
"""
import asyncio, base64, json, subprocess, tempfile, urllib.request
from pathlib import Path
from websockets.asyncio.client import connect
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path("/tmp/livetype"); OUT.mkdir(exist_ok=True)

async def main():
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
                url = "http://127.0.0.1:8737/edit"
                await cdp("Page.navigate", url=url); await asyncio.sleep(1.5)
                await js("ins.focus()")
                async def wait():
                    for _ in range(300):
                        await asyncio.sleep(.1)
                        if not await js("busy"): return
                    raise SystemExit("edit never finished")
                for i, t in enumerate(["Rename Anna to Peter.", "Change Berlin to Paris.", "Change the dog to a cat.", "Change the bread to cake.", "Change Sundays to Mondays."]):
                    await js("ins.value=''")
                    for ch in t: await key(ch)
                    if i == 2: await js("slow.click()"); await js("ins.focus()")
                    await cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13, text="\r")
                    if i == 2: await asyncio.sleep(.6); await shot("edit-noise"); await asyncio.sleep(2); await shot("edit-mid"); await js("slow.click()")
                    await wait(); await shot(f"edit-{i}")
                    for side in ("diff", "ar"):
                        print(t, side, await js(f"JSON.stringify([results.{side}.passes, Math.round(results.{side}.used), document.getElementById('i-{side}').textContent, [...document.querySelectorAll('#{side} .chg')].map(e=>e.textContent.trim()).join(' ')])"))
                await js("mine.click(); own.value='The meeting starts at nine in Room Blue. Please bring your laptop and a pen.'; ins.value='Change nine to ten.'; form.requestSubmit()")
                await asyncio.sleep(.3); await wait(); await shot("edit-own")
                print("own text:", await js("results.diff.text"), "|", await js("results.ar.text"))
                await cdp("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True); await shot("edit-phone")
                print("sideways scroll:", await js("document.documentElement.scrollWidth > innerWidth"))
        finally:
            pr.terminate(); pr.wait()
asyncio.run(main())
