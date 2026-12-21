#!/usr/bin/env python3
"""诊断: 订阅 ch1, 每 3 秒打印收帧数, 共 21 秒."""
import asyncio, json, struct, time, websockets

async def main():
    async with websockets.connect("ws://127.0.0.1:8000/ws", max_size=2**22) as ws:
        await ws.recv()  # hello
        await ws.send(json.dumps({"op": "sub", "ch": 1}))
        n = 0
        t0 = time.time()
        last = t0
        end = t0 + 21
        while time.time() < end:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=max(0.5, end - time.time()))
            except asyncio.TimeoutError:
                continue
            if isinstance(msg, bytes):
                n += 1
            now = time.time()
            if now - last >= 3:
                print(f"[{now - t0:5.1f}s] 累计 {n} 帧", flush=True)
                last = now
        print(f"总计 {n} 帧 / 21s", flush=True)

asyncio.run(main())
