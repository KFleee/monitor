#!/usr/bin/env python3
"""RTSP 端口中继(宿主机运行): 容器 → 宿主机:554 → 录像机:554.

背景: 项目迁移后 OrbStack 容器到录像机(录像机地址)的 TCP 不通,
但宿主机直连正常; 在宿主机上做纯 TCP 转发对 ffmpeg 完全透明.
用系统 Python 即可运行(仅标准库), 无需依赖:
  NVR_RELAY_UPSTREAM=录像机地址 nohup python3 rtsp_relay.py >/tmp/rtsp_relay.log 2>&1 &
LaunchAgent 可从脚本旁的 .rtsp-upstream 读取录像机地址。
"""
import asyncio
import os
from pathlib import Path

LISTEN = ("0.0.0.0", 554)
def get_upstream_host():
    host = os.environ.get("NVR_RELAY_UPSTREAM", "").strip()
    if not host:
        config = Path(__file__).with_name(".rtsp-upstream")
        if config.is_file():
            host = config.read_text(encoding="utf-8").strip()
    if not host:
        raise SystemExit("请设置 NVR_RELAY_UPSTREAM 或填写 .rtsp-upstream")
    return host


UPSTREAM = (get_upstream_host(), 554)


async def pipe(rd, wr):
    try:
        while True:
            data = await rd.read(65536)
            if not data:
                break
            wr.write(data)
            await wr.drain()
    except (ConnectionError, asyncio.IncompleteReadError, OSError):
        pass
    finally:
        try:
            wr.close()
        except Exception:
            pass


async def handle(rd, wr):
    peer = wr.get_extra_info("peername")
    try:
        ur, uw = await asyncio.open_connection(*UPSTREAM)
    except OSError as e:
        print(f"[relay] 上游连接失败 {peer}: {e}", flush=True)
        wr.close()
        return
    print(f"[relay] {peer} → {UPSTREAM[0]}:{UPSTREAM[1]}", flush=True)
    await asyncio.gather(pipe(rd, uw), pipe(ur, wr))
    print(f"[relay] 断开 {peer}", flush=True)


async def main():
    srv = await asyncio.start_server(handle, *LISTEN)
    print(f"[relay] 监听 {LISTEN[0]}:{LISTEN[1]} → {UPSTREAM[0]}:{UPSTREAM[1]}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
