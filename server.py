"""livetype server: one web page, one WebSocket, one GPU worker.

Client -> server: {"q": text, "id": n, "compare": bool}                   (/)
                  {"text": original, "ins": instruction, "id": n, "slow": bool}  (/edit)
Server -> client: one message per model step, tagged with the id of the edit it belongs to.
"""

import asyncio
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from ar import AR
from editor import AR_FORM, Editor, prompt
from engine import Engine

HOST, PORT = "127.0.0.1", 8737
ROOT = Path(__file__).parent
ORIGINS = [f"http://{h}:{PORT}" for h in ("127.0.0.1", "localhost")]
gpu = ThreadPoolExecutor(1)      # MLX work stays on a single thread
turn = asyncio.Lock()            # one browser tab drives the model at a time
current = None                   # the newest tab wins, older ones are told


def page(conn, req):
    if req.path == "/ws":
        return None
    f = {"/": "index.html", "/edit": "edit.html"}.get(req.path.split("?")[0])
    body = (ROOT / "web" / f).read_bytes() if f else b"not found"
    return Response(HTTPStatus.OK if f else HTTPStatus.NOT_FOUND, "OK" if f else "Not Found",
                    Headers({"Content-Type": "text/html; charset=utf-8", "Content-Length": str(len(body)),
                             "Cache-Control": "no-store", "Connection": "close"}), body)


async def session(ws):
    global current
    old, current = current, ws
    if old is not None:
        await old.close(4000, "another tab took over")
    async with turn:
        loop = asyncio.get_running_loop()
        run = lambda f, *a: loop.run_in_executor(gpu, f, *a)
        await run(engine.clear)
        latest, wake = {}, asyncio.Event()

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                latest.clear()
                if "text" in m:
                    latest.update(text=str(m["text"])[:1500].strip(), ins=str(m.get("ins", ""))[:200].strip(), slow=bool(m.get("slow")))
                latest.update(q=str(m.get("q", ""))[:300], id=m.get("id"), compare=bool(m.get("compare")), at=time.perf_counter())
                wake.set()

        async def race(job):
            """Both models edit the same text. They share one GPU, so whoever has used less
            compute time goes next, and each clock counts only that model's own passes."""
            def begin():
                editor.ask(job["text"], job["ins"])
                ar.start(prompt(engine.tok, job["text"], job["ins"], AR_FORM), limit=len(editor.src) * 3 // 2 + 30)
            await run(begin)
            used, passes = {"diff": 0.0, "ar": 0.0}, {"diff": 0, "ar": 0}
            while not wake.is_set():
                left = [s for s, m in (("diff", editor), ("ar", ar)) if not m.done]
                if not left:
                    return
                side = min(left, key=used.get)
                ms = (await run(editor.step))["ms"] if side == "diff" else await run(ar.step)
                used[side] += ms
                passes[side] += 1
                await ws.send(json.dumps({
                    "id": job["id"], "side": side, "used": used[side], "passes": passes[side],
                    "tokens": editor.pieces() if side == "diff" else ar.out,
                    "done": editor.done if side == "diff" else ar.done}))
                if job["slow"]:
                    await asyncio.sleep(ms * 5 / 1e3)

        async def work():
            ar_on = False
            while True:
                await wake.wait()
                wake.clear()                      # only the newest edit matters
                job = dict(latest)
                if "text" in job:
                    ar_on = False
                    if job["text"] and job["ins"]:
                        await race(job)
                    continue
                q = job["q"].strip()
                if not q:
                    await run(engine.clear)
                    await ws.send(json.dumps({"id": job["id"], "kind": "clear"}))
                    continue
                # A trailing space or a toggle does not change the question, so do not redo it.
                if q != engine.q:
                    engine.ask(q)
                    ar_on = False
                if job["compare"] and not ar_on:
                    await run(ar.ask, q)
                    ar_on = True
                n = 0
                # Both models take turns on the same GPU; each reports its own step time.
                while not wake.is_set() and (not engine.settled or (ar_on and not ar.done)):
                    if not engine.settled:
                        s = await run(engine.step)
                        n += 1
                        await ws.send(json.dumps({"id": job["id"], "side": "diff", "n": n, "tokens": engine.pieces(),
                                                  "settled": engine.settled, "wait": (time.perf_counter() - job["at"]) * 1e3, **s}))
                    if ar_on and not ar.done and not wake.is_set():
                        ms = await run(ar.step)
                        await ws.send(json.dumps({"id": job["id"], "side": "ar", "ms": ms, "tokens": ar.out, "settled": ar.done}))

        tasks = [asyncio.create_task(reader()), asyncio.create_task(work())]
        done, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in rest:
            t.cancel()
        for t in done:
            if (e := t.exception()) and not isinstance(e, ConnectionClosed):
                raise e


async def main():
    global engine, ar, editor
    loop = asyncio.get_running_loop()
    print("loading models...", flush=True)

    def boot():
        e = Engine()
        a = AR(e)
        for q in ("Hello", "What is a cat?"):   # warm up Metal kernels
            e.ask(q)
            a.ask(q)
            while not e.settled:
                e.step()
            for _ in range(4):
                a.step()
        e.clear()
        ed = Editor(e)
        ed.ask("The cat sat on the mat.", "Change the cat to a dog.")
        while not ed.done:
            ed.step()
        return e, a, ed

    engine, ar, editor = await loop.run_in_executor(gpu, boot)
    async with serve(session, HOST, PORT, process_request=page, origins=ORIGINS):
        print(f"livetype is ready: http://{HOST}:{PORT} and http://{HOST}:{PORT}/edit", flush=True)
        await asyncio.get_running_loop().create_future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
