#!/bin/sh
# 主码流关键帧采集(宿主机运行, 配合容器内 SAMPLE_HD=1):
#   每个采集通道 1 个 ffmpeg, -skip_frame nokey 只解关键帧(实测 ~0.2% CPU/路),
#   持续覆盖写 dataset-capture/.hd/chXX.jpg; 容器内采样器保存瞬间读取该文件
#   替换子码流帧, 采集图即为主码流分辨率(1080p/1440p).
# 启动: nohup ./run_hd_capture.sh >/dev/null 2>&1 &   日志: hd_capture.err
cd "$(dirname "$0")"

USER=$(grep '^NVR_USER=' .env | cut -d= -f2)
PASS=$(grep '^NVR_PASS=' .env | cut -d= -f2)
# 宿主机直连录像机走真实地址(容器里的 NVR_HOST=host.docker.internal 指向本机中继)
UP=${NVR_RELAY_UPSTREAM:-$(cat .rtsp-upstream 2>/dev/null)}
if [ -z "$UP" ]; then
  echo "请设置 NVR_RELAY_UPSTREAM 或填写 .rtsp-upstream" >&2
  exit 1
fi
CHS=$(grep '^SAMPLE_HD_CHANNELS=' .env | cut -d= -f2)
: "${CHS:=2,5,6,9}"

mkdir -p dataset-capture/.hd
for ch in $(echo "$CHS" | tr ',' ' '); do
  (
    while true; do
      ffmpeg -hide_banner -loglevel error -skip_frame nokey -rtsp_transport tcp \
        -i "rtsp://$USER:$PASS@$UP:554/cam/realmonitor?channel=$ch&subtype=0" \
        -map 0:v:0 -vf "scale=1920:-2,fps=2" -q:v 2 -update 1 \
        "dataset-capture/.hd/ch$(printf '%02d' "$ch").jpg" 2>>hd_capture.err
      sleep 5   # 断流/退出后 5 秒重连
    done
  ) &
done
wait
