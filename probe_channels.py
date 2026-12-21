#!/usr/bin/env python3
"""探测 NVR 16 个通道:各抓 1 帧存图,判断哪些通道有真实画面."""
import cv2, os, sys
from urllib.parse import quote

# 凭据来自环境变量: export NVR_HOST='录像机IP地址' NVR_PASS='设备密码'
HOST = os.environ.get("NVR_HOST")
USER = os.environ.get("NVR_USER", "admin")
PASS = os.environ.get("NVR_PASS")
if not HOST:
    sys.exit("错误: 请先设置环境变量 NVR_HOST(录像机IP地址), 例如: export NVR_HOST='192.168.1.100'")
if not PASS:
    sys.exit("错误: 请先设置环境变量 NVR_PASS(录像机设备密码), 例如: export NVR_PASS='xxx'")
AUTH = f"{quote(USER)}:{quote(PASS)}"
OUT = "/tmp/nvr_frames"
os.makedirs(OUT, exist_ok=True)

results = []
for ch in range(1, 17):
    url = f"rtsp://{AUTH}@{HOST}:554/cam/realmonitor?channel={ch}&subtype=1"
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok = False
    # RTSP 起流前几帧可能黑/坏,多试几帧
    for attempt in range(15):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            variance = gray.var()  # 方差极低≈纯黑空通道
            if variance > 100:
                path = f"{OUT}/ch{ch:02d}.jpg"
                cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                results.append((ch, "有画面", round(variance)))
                ok = True
                break
    if not ok:
        results.append((ch, "无画面/空通道", 0))
    cap.release()
    print(f"channel {ch:2d}: {results[-1][1]} (方差={results[-1][2]})", flush=True)

live = [r[0] for r in results if r[1] == "有画面"]
print(f"\n有真实画面的通道: {live}")
print(f"帧图已保存到 {OUT}/")
