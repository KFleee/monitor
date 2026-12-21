#!/usr/bin/env python3
"""WS 测试客户端: 支持 h264/jpeg 两种模式.
- h264: 收集 init+media 存为 fMP4 文件, 用 ffprobe 验证可解码
- jpeg: 统计帧数/帧率/JPEG 合法性
用法: ws_test.py [url] [通道列表逗号分隔]"""
import asyncio
import json
import struct
import subprocess
import sys
import time

import websockets

URL = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8000/ws"
SUBS = [int(c) for c in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "8"])]
DURATION = 14


async def main():
    media: dict[int, bytearray] = {}
    jpegs: dict[int, int] = {}
    async with websockets.connect(URL, max_size=2**24) as ws:
        hello = json.loads(await ws.recv())
        names = {c["ch"]: c["name"] for c in hello["channels"]}
        mode = hello.get("mode", "jpeg")
        print(f"hello: {len(hello['channels'])} 通道, 模式={mode}, "
              f"订阅={SUBS}")
        for ch in SUBS:
            await ws.send(json.dumps({"op": "sub", "ch": ch}))
        t0 = time.time()
        while time.time() - t0 < DURATION:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=12)
            except asyncio.TimeoutError:
                break
            if not isinstance(msg, bytes):
                continue
            ch, kind = struct.unpack("!HB", msg[:3])
            payload = msg[3:]
            if ch not in SUBS:
                continue
            if kind in (0, 1):                 # fMP4 (h264 通道)
                media.setdefault(ch, bytearray()).extend(payload)
            elif kind == 2:                    # JPEG (回退通道)
                assert payload[8:10] == b"\xff\xd8", f"ch{ch} 帧头不是 JPEG"
                jpegs[ch] = jpegs.get(ch, 0) + 1
    dt = time.time() - t0
    ok = False
    for ch in SUBS:
        data = media.get(ch)
        if data:   # h264 通道: 存文件 + ffprobe + 解码验证
            path = f"/tmp/ch{ch:02d}_mse.mp4"
            open(path, "wb").write(bytes(data))
            try:
                r = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=codec_name,width,height",
                     "-of", "json", path],
                    capture_output=True, text=True, timeout=30)
                info = json.loads(r.stdout)["streams"][0]
                subprocess.run(["ffmpeg", "-v", "error", "-i", path,
                                "-frames:v", "1", "-y", "/tmp/mse_frame.jpg"],
                               capture_output=True, timeout=30, check=True)
                print(f"ch{ch:02d} [{names.get(ch)}]: H264直通 {len(data)/1024:.0f}KB → "
                      f"{info['codec_name']} {info['width']}x{info['height']}, "
                      f"解码验证通过 ✅")
                ok = True
            except Exception as e:
                print(f"ch{ch:02d}: ffprobe/解码失败 ❌ {e}")
        elif jpegs.get(ch):
            print(f"ch{ch:02d} [{names.get(ch)}]: JPEG回退 {jpegs[ch]} 帧 / "
                  f"{dt:.1f}s ≈ {jpegs[ch]/dt:.1f} fps ✅")
            ok = True
        else:
            print(f"ch{ch:02d} [{names.get(ch)}]: 未收到任何媒体数据 ❌")
    if not ok:
        sys.exit("❌ 未验证通过")
    print("✅ 端到端验证通过")


asyncio.run(main())
