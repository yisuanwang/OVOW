"""文件队列 IPC:跨 conda env 安全的常驻模型服务请求/响应协议。

约定(原子性靠"最后写 .ready/.done 标记"保证):
  client 写 req_<id>.json -> 写 req_<id>.ready
  server 见 .ready -> 删 .ready,处理 -> 写 resp_<id>.json -> 写 resp_<id>.done
  client 见 .done -> 读 resp_<id>.json -> 清理
server 启动末尾写 `ready`(模型已载),client 用 wait_ready 等它。
"""
import json
import os
import time
import uuid
import traceback
from pathlib import Path


def server_loop(queue_dir, handlers, on_start=None, poll=0.2):
    qd = Path(queue_dir)
    qd.mkdir(parents=True, exist_ok=True)
    (qd / "alive").write_text(str(os.getpid()))
    if on_start is not None:
        on_start()                       # 在此一次性加载所有 ckpt
    (qd / "ready").write_text("1")       # 信号:模型已就绪,可接请求
    print(f"[server] ready, queue={qd}", flush=True)
    while True:
        markers = sorted(qd.glob("req_*.ready"))
        if not markers:
            time.sleep(poll)
            continue
        for rdy in markers:
            rid = rdy.stem[len("req_"):]
            try:
                spec = json.loads((qd / f"req_{rid}.json").read_text())
            except Exception:
                rdy.unlink(missing_ok=True)
                continue
            rdy.unlink(missing_ok=True)
            op = spec.get("op")
            if op == "shutdown":
                (qd / f"resp_{rid}.json").write_text(json.dumps({"ok": True}))
                (qd / f"resp_{rid}.done").write_text("1")
                print("[server] shutdown", flush=True)
                return
            t0 = time.time()
            try:
                result = handlers[op](spec.get("args", {}))
                resp = {"ok": True, "result": result, "elapsed": round(time.time() - t0, 1)}
            except Exception as e:  # noqa: BLE001
                resp = {"ok": False, "error": str(e), "tb": traceback.format_exc(),
                        "elapsed": round(time.time() - t0, 1)}
            (qd / f"resp_{rid}.json").write_text(json.dumps(resp))
            (qd / f"resp_{rid}.done").write_text("1")
            print(f"[server] op={op} done in {resp['elapsed']}s ok={resp['ok']}", flush=True)


def wait_ready(queue_dir, timeout=1800, poll=0.5):
    rd = Path(queue_dir) / "ready"
    t0 = time.time()
    while not rd.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"server not ready: {queue_dir}")
        time.sleep(poll)


def is_alive(queue_dir):
    return (Path(queue_dir) / "ready").exists()


def submit(queue_dir, op, args=None, timeout=7200, poll=0.3):
    qd = Path(queue_dir)
    rid = uuid.uuid4().hex[:12]
    (qd / f"req_{rid}.json").write_text(json.dumps({"op": op, "args": args or {}}))
    (qd / f"req_{rid}.ready").write_text("1")     # 标记最后写,保证 server 读到完整 json
    done = qd / f"resp_{rid}.done"
    t0 = time.time()
    while not done.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"request timeout op={op}")
        time.sleep(poll)
    resp = json.loads((qd / f"resp_{rid}.json").read_text())
    for f in (qd / f"req_{rid}.json", qd / f"resp_{rid}.json", done):
        f.unlink(missing_ok=True)
    if not resp.get("ok"):
        raise RuntimeError(f"server op={op} failed: {resp.get('error')}\n{resp.get('tb','')}")
    return resp
