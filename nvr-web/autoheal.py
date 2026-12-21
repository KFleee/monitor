#!/usr/bin/env python3
"""
Docker 不健康容器自动重启看护进程 (零外部依赖, 直连 /var/run/docker.sock).

仅处理带有指定标签(默认 autoheal=true)的容器, 不影响宿主机上其他项目容器.
当目标容器 Docker HEALTHCHECK 状态变为 unhealthy 时, 按冷却周期执行 restart.
nvr-web 明确报告录像机不可达时只告警, 由应用继续重连录像机.
"""
import http.client
import json
import os
import signal
import socket
import threading
import time
import urllib.parse

SOCK_PATH = os.environ.get("DOCKER_SOCK", "/var/run/docker.sock")
LABEL = os.environ.get("AUTOHEAL_LABEL", "autoheal=true")
INTERVAL = max(3.0, float(os.environ.get("AUTOHEAL_INTERVAL", "10")))
COOLDOWN = max(15.0, float(os.environ.get("AUTOHEAL_COOLDOWN", "90")))
START_PERIOD = max(0.0, float(os.environ.get("AUTOHEAL_START_PERIOD", "15")))
STOP_TIMEOUT = max(1, int(os.environ.get("AUTOHEAL_STOP_TIMEOUT", "10")))

_stop = threading.Event()


def _log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [autoheal] {msg}", flush=True)


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float = 15.0):
        super().__init__("localhost", timeout=timeout)
        self._sock_path = sock_path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._sock_path)
        self.sock = sock


def docker_request(method: str, path: str, timeout: float = 15.0):
    conn = UnixHTTPConnection(SOCK_PATH, timeout=timeout)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body
    finally:
        conn.close()


def list_labeled_containers():
    filters = urllib.parse.quote(json.dumps({"label": [LABEL]}))
    status, body = docker_request("GET", f"/containers/json?filters={filters}")
    if status != 200:
        raise RuntimeError(f"list containers failed: HTTP {status} {body[:200]!r}")
    return json.loads(body)


def inspect_container(cid: str):
    status, body = docker_request("GET", f"/containers/{cid}/json")
    if status != 200:
        raise RuntimeError(f"inspect {cid[:12]} failed: HTTP {status}")
    return json.loads(body)


def restart_container(cid: str):
    status, body = docker_request(
        "POST", f"/containers/{cid}/restart?t={STOP_TIMEOUT}",
        timeout=STOP_TIMEOUT + 20.0)
    if status not in (200, 204):
        raise RuntimeError(f"restart {cid[:12]} failed: HTTP {status} {body[:200]!r}")


def _recorder_unreachable(name: str, health: dict) -> bool:
    """仅接受 nvr-web 最近一次检查明确返回的上游连接故障。"""
    if name != "nvr-web":
        return False
    checks = health.get("Log") or []
    if not checks or checks[-1].get("ExitCode") != 1:
        return False
    try:
        result = json.loads(checks[-1].get("Output") or "")
    except (ValueError, TypeError):
        return False
    return (isinstance(result, dict)
            and result.get("reason") == "nvr_unreachable"
            and result.get("ok") is False
            and result.get("nvrOk") is False)


def main():
    signal.signal(signal.SIGTERM, lambda *_: _stop.set())
    signal.signal(signal.SIGINT, lambda *_: _stop.set())

    _log(f"启动看护: label={LABEL} interval={INTERVAL:.0f}s "
         f"cooldown={COOLDOWN:.0f}s start_period={START_PERIOD:.0f}s")
    if START_PERIOD > 0:
        _stop.wait(START_PERIOD)

    last_restart: dict[str, float] = {}
    last_alert: dict[str, float] = {}
    while not _stop.is_set():
        try:
            for c in list_labeled_containers():
                cid = c["Id"]
                name = (c.get("Names") or [cid[:12]])[0].lstrip("/")
                info = inspect_container(cid)
                state = info.get("State") or {}
                health = state.get("Health") or {}
                if health.get("Status") != "unhealthy":
                    last_alert.pop(cid, None)
                    continue

                now = time.monotonic()
                if _recorder_unreachable(name, health):
                    # 告警单独限频，不推迟其他故障的自动恢复。
                    if cid not in last_alert or now - last_alert[cid] >= COOLDOWN:
                        _log(f"告警: {name} 录像机不可达 (nvr_unreachable), "
                             "保留 unhealthy 状态，跳过重启，继续重连")
                        last_alert[cid] = now
                    continue
                last_alert.pop(cid, None)
                prev = last_restart.get(cid, 0.0)
                if prev and now - prev < COOLDOWN:
                    rem = int(COOLDOWN - (now - prev))
                    _log(f"{name} 仍不健康, 冷却中(剩余 {rem}s)")
                    continue

                logs = health.get("Log") or []
                detail = (logs[-1].get("Output") or "").strip().replace("\n", " ")[:180] if logs else ""
                _log(f"检测到 {name} ({cid[:12]}) 状态为 unhealthy"
                     f"{f' ({detail})' if detail else ''}, 执行重启...")
                restart_container(cid)
                last_restart[cid] = time.monotonic()
                _log(f"{name} 重启指令已完成")
        except Exception as e:
            _log(f"巡检异常: {e}")

        _stop.wait(INTERVAL)

    _log("收到退出信号, 看护进程已停止")


if __name__ == "__main__":
    main()
