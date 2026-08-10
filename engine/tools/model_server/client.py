#!/usr/bin/env python3
"""opg-server 通用客户端:提交一个 op,打印结果。供 run_steps 各 step 在 SERVER_MODE 下调用。

step6 兼容:打印 `Done. Output: <run_root>`,让 run_steps 现有的 grep 逻辑不变。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ipc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--op", required=True)
    ap.add_argument("--args", default="{}", help="JSON 字符串")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    r = ipc.submit(a.queue, a.op, json.loads(a.args), timeout=a.timeout)
    res = r.get("result", {})
    if a.op == "step6" and "run_dir" in res:
        print(f"Done. Output: {res['run_dir']}")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
