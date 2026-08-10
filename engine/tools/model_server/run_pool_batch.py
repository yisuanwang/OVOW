#!/usr/bin/env python3
"""多卡常驻批量漏斗:扫输入目录 → 每卡起 1 个常驻 opg-server(模型只载一次)→
各卡 worker 自取下一个未处理项跑完整 pipeline(step6/step8 走本卡常驻)→ 全部跑完自动收尾。

为 10 万级图片/视频设计:
  - 常驻:每卡模型只载一次,省掉 N 次重载(step6 Hi3DGen / 视频 step8 位姿)。
  - 多卡并行:k 卡线性加速,各卡独立 queue 互不干扰。
  - 断点续跑:已 .done 的项自动跳过(中断/重启安全);失败默认跳过,可 --retry-failed。
  - 失败隔离:单条挂掉只记日志、标 .failed、重试 --retries 次,不拖垮整卡。
  - 一条命令:跑完自动停所有 server。

用法:
  python run_pool_batch.py --in /path/to/folder --gpus 0,1,2,3,4,5,6,7 [--out DIR]
        [--kinds both|image|video] [--retries 1] [--retry-failed]
        [--image-steps "1 2 6 7 13 14 17 18"] [--video-steps "1 2 3 4 5 6 7 8 10 13 14 17 18"]
        [--precomputed-image-steps "6 7 13 14 17 18"]
        [--precomputed-video-steps "3 4 5 6 7 8 10 13 14 17 18"]
        [--per-gpu 1]

step2(SAM3 掩码)目前逐项在进程内跑(不常驻),仅 step6/step8 走常驻 server。
若输入目录下是已带 scene.json / masks / metadata / recon_ready 的预计算样本目录,
会自动跳过 step1/step2。
"""
import argparse
import json
import multiprocessing as mp
import os
import queue as _q
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import ipc  # noqa: E402

# 路径默认值(可由 env / OVOW configs/paths.sh 覆盖)
REPO = Path(os.environ.get("OVOW_ENGINE_DIR",
            "@ENGINE_DIR@"))
OPG_PY = os.environ.get("OPG_PY",
            "@OPG_PY@")
APIKEY_FILE = os.environ.get("APIKEY_FILE",
            "@APIKEY_FILE@")
CTL = REPO / "tools/model_server/opg_server_ctl.sh"
IMAGE_PIPELINE = REPO / "run_steps_scene_image_pipeline.sh"
VIDEO_PIPELINE = REPO / "run_steps_scene_pipeline.sh"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VID_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

# 各卡跑链路时复用的常驻提速开关(与 run_fullpipe_batch.sh 一致)
COMMON_ENV = {
    "OPG_MATCHER": "romav2", "OPG_SCALE_REFINE_ITERS": "0",
    "OPG_ROMAV2_INPROC": "1", "OPG_FP_RESIDENT": "1",
}


def slugify(name: str) -> str:
    s = re.sub(r"\s+", "_", name.strip())
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def read_api_key() -> str:
    try:
        txt = Path(APIKEY_FILE).read_text(encoding="utf-8")
        m = re.search(r"sk-[A-Za-z0-9]+", txt)
        return m.group(0) if m else ""
    except Exception:
        return ""


def _first_child_video(scene_dir: Path) -> Path | None:
    preferred = [scene_dir / f"{scene_dir.name}{ext}" for ext in sorted(VID_EXTS)]
    for p in preferred:
        if p.is_file():
            return p
    videos = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix.lower() in VID_EXTS)
    return videos[0] if videos else None


def _is_precomputed_image_scene(scene_dir: Path) -> bool:
    if not scene_dir.is_dir():
        return False
    if not (scene_dir / "scene.json").is_file():
        return False
    if not (scene_dir / "masks").is_dir():
        return False
    name = slugify(scene_dir.name)
    return (
        (scene_dir / "metadata" / f"{name}_mask_summary.json").is_file()
        and (scene_dir / "recon_ready" / name / "pipeline_config.json").is_file()
    )


def _is_precomputed_video_scene(scene_dir: Path) -> tuple[bool, Path | None]:
    if not scene_dir.is_dir():
        return False, None
    video = _first_child_video(scene_dir)
    if video is None:
        return False, None
    name = slugify(video.stem)
    ok = (
        (scene_dir / "metadata" / f"{name}_mask_summary.json").is_file()
        and (scene_dir / "recon_ready" / name / "pipeline_config.json").is_file()
        and (scene_dir / "masks" / name).is_dir()
    )
    return ok, video if ok else None


def _scan_precomputed_dir(scene_dir: Path, kinds: str):
    if kinds in ("both", "image") and _is_precomputed_image_scene(scene_dir):
        return {
            "kind": "image",
            "name": slugify(scene_dir.name),
            "path": str(scene_dir.resolve()),
            "precomputed": True,
        }
    if kinds in ("both", "video"):
        ok, video = _is_precomputed_video_scene(scene_dir)
        if ok and video is not None:
            return {
                "kind": "video",
                "name": slugify(video.stem),
                "path": str(video.resolve()),
                "scene_dir": str(scene_dir.resolve()),
                "precomputed": True,
            }
    return None


def _link_or_copy(src: Path, dst: Path) -> None:
    """Materialize large prepared inputs without duplicating them when possible."""
    src = src.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _copy_selected_metadata(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        if "step_state" in name or "step_errors" in name:
            continue
        if name.endswith(".json"):
            shutil.copy2(p, dst_dir / name)


def _rewrite_precomputed_config(cfg_path: Path, *, kind: str, name: str, scene_dir: Path,
                                media_path: Path, output_root: Path) -> None:
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["output_root"] = str(output_root.resolve())
    cfg["mask_glob"] = str(cfg.get("mask_glob", "frame_*.png"))
    if kind == "video":
        cfg["video_path"] = str(media_path.resolve())
        mask_base = scene_dir / "masks" / name
    else:
        cfg["scene_dir"] = str(scene_dir.resolve())
        cfg["scene_name"] = name
        cfg["image_path"] = str(media_path.resolve())
        mask_base = scene_dir / "masks"
    objects = cfg.get("objects", [])
    if isinstance(objects, list):
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            obj_name = str(obj.get("name") or obj.get("id") or "").strip()
            if obj_name:
                obj["masks_dir"] = str((mask_base / obj_name).resolve())
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def _rewrite_precomputed_summary(summary_path: Path, *, kind: str, name: str,
                                 scene_dir: Path, media_path: Path) -> None:
    if not summary_path.is_file():
        return
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if kind == "video":
        payload["video"] = str(media_path.resolve())
        payload["video_name"] = name
        payload["mask_root"] = str((scene_dir / "masks" / name).resolve())
    else:
        payload["scene_dir"] = str(scene_dir.resolve())
        payload["scene_name"] = name
        payload["video"] = str(media_path.resolve())
        payload["image"] = str(media_path.resolve())
        payload["image_name"] = media_path.name
        payload["mask_root"] = str((scene_dir / "masks").resolve())
    payload["labels_json"] = str((scene_dir / "metadata" / f"{name}_labels.json").resolve())
    for obj in payload.get("objects", []) if isinstance(payload.get("objects"), list) else []:
        if not isinstance(obj, dict):
            continue
        obj_name = str(obj.get("name") or obj.get("id") or "").strip()
        if obj_name:
            if kind == "video":
                obj["masks_dir"] = str((scene_dir / "masks" / name / obj_name).resolve())
            else:
                obj["masks_dir"] = str((scene_dir / "masks" / obj_name).resolve())
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def materialize_precomputed_scene(item: dict, out_dir: Path) -> tuple[Path, Path]:
    """Stage a prepared scene under output/img|video while keeping input data read-only."""
    name = item["name"]
    kind = item["kind"]
    src_scene = Path(item.get("scene_dir") or item["path"]).resolve()
    dst_scene = (out_dir / ("video" if kind == "video" else "img") / name).resolve()
    dst_scene.mkdir(parents=True, exist_ok=True)

    src_media = Path(item["path"]).resolve() if kind == "video" else None
    if kind == "image":
        image_files = sorted(p for p in src_scene.iterdir()
                             if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not image_files:
            raise FileNotFoundError(f"precomputed image scene has no image file: {src_scene}")
        src_media = image_files[0]
    assert src_media is not None
    dst_media = dst_scene / src_media.name
    _link_or_copy(src_media, dst_media)

    for fname in ("scene.json", "source_metadata.json"):
        src_file = src_scene / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst_scene / fname)
    for dname in ("frames", "masks"):
        src_child = src_scene / dname
        if src_child.exists():
            _link_or_copy(src_child, dst_scene / dname)
    _copy_selected_metadata(src_scene / "metadata", dst_scene / "metadata")

    src_cfg = src_scene / "recon_ready" / name / "pipeline_config.json"
    dst_cfg_dir = dst_scene / "recon_ready" / name
    dst_cfg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_cfg, dst_cfg_dir / "pipeline_config.json")

    _rewrite_precomputed_config(
        dst_cfg_dir / "pipeline_config.json",
        kind=kind,
        name=name,
        scene_dir=dst_scene,
        media_path=dst_media,
        output_root=dst_scene,
    )
    _rewrite_precomputed_summary(
        dst_scene / "metadata" / f"{name}_mask_summary.json",
        kind=kind,
        name=name,
        scene_dir=dst_scene,
        media_path=dst_media,
    )
    return dst_scene, dst_media.resolve()


def scan_items(in_dir: Path, kinds: str):
    """扫输入目录,按扩展名或预计算 scene 目录分流为 image/video 工作项。"""
    items, seen = [], set()
    for p in sorted(in_dir.iterdir()):
        if p.is_dir():
            item = _scan_precomputed_dir(p, kinds)
            if item is not None:
                name = item["name"]
                if name in seen:
                    print(f"[scan] 跳过重名项: {p.name} (name={name} 已存在)", flush=True)
                    continue
                seen.add(name)
                items.append(item)
                continue
            # Common prepared-data layout: root/images/<scene>, root/videos/<scene>.
            for child in sorted(x for x in p.iterdir() if x.is_dir()):
                item = _scan_precomputed_dir(child, kinds)
                if item is None:
                    continue
                name = item["name"]
                if name in seen:
                    print(f"[scan] 跳过重名项: {child.name} (name={name} 已存在)", flush=True)
                    continue
                seen.add(name)
                items.append(item)
            continue
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in IMG_EXTS and kinds in ("both", "image"):
            kind = "image"
        elif ext in VID_EXTS and kinds in ("both", "video"):
            kind = "video"
        else:
            continue
        name = slugify(p.stem)
        if name in seen:
            print(f"[scan] 跳过重名项: {p.name} (name={name} 已存在)", flush=True)
            continue
        seen.add(name)
        items.append({"kind": kind, "name": name, "path": str(p.resolve()), "precomputed": False})
    return items


def build_cmd_env(item, gpu, queue_dir, out_dir, scenes_root, args, api_key):
    env = {**os.environ, **COMMON_ENV,
           "CUDA_VISIBLE_DEVICES": str(gpu),
           "OPG_SERVER_QUEUE": str(queue_dir),
           "DASHSCOPE_API_KEY": api_key}
    name = item["name"]
    if item["kind"] == "video":
        if item.get("precomputed"):
            if out_dir:
                scene_dir, video_path = materialize_precomputed_scene(item, out_dir)
            else:
                scene_dir = Path(item.get("scene_dir") or Path(item["path"]).parent).resolve()
                video_path = Path(item["path"]).resolve()
            cmd = ["bash", str(VIDEO_PIPELINE), "--name", name, "--video", str(video_path)]
            cmd += ["--out", str(scene_dir), "--workspace-root", str(scene_dir)]
        elif out_dir:
            cmd = ["bash", str(VIDEO_PIPELINE), "--name", name, "--video", item["path"]]
            cmd += ["--out", str(out_dir)]
        else:
            cmd = ["bash", str(VIDEO_PIPELINE), "--name", name, "--video", item["path"]]
        cmd += ["--recon-backbone", "uplegacy",
                "--new-workspace", "0" if item.get("precomputed") else "1",
                "--deform-force-scale", "1", "--deform-force-poses", "1"]
        if args.video_extra_args:
            cmd += shlex.split(args.video_extra_args)
        steps = args.precomputed_video_steps if item.get("precomputed") else args.video_steps
        cmd += steps.split()
    else:
        if item.get("precomputed"):
            if out_dir:
                scene_dir, _ = materialize_precomputed_scene(item, out_dir)
            else:
                scene_dir = Path(item["path"]).resolve()
        else:
            # 每图一个 scene 目录(symlink 原图,避免拷贝 10 万张)
            scene_dir = scenes_root / name
            scene_dir.mkdir(parents=True, exist_ok=True)
            link = scene_dir / Path(item["path"]).name
            if not link.exists():
                try:
                    link.symlink_to(item["path"])
                except FileExistsError:
                    pass
        cmd = ["bash", str(IMAGE_PIPELINE), "--scene-dir", str(scene_dir), "--name", name]
        if item.get("precomputed"):
            cmd += ["--out", str(scene_dir)]
        elif out_dir:
            cmd += ["--out", str(out_dir / name)]
        cmd += ["--recon-backbone", "legacy"]
        if args.image_extra_args:
            cmd += shlex.split(args.image_extra_args)
        steps = args.precomputed_image_steps if item.get("precomputed") else args.image_steps
        cmd += steps.split()
    return cmd, env


def worker(gpu, queue_dir, jobq, state_dir, log_dir, out_dir, scenes_root, args, api_key):
    api_key = api_key or read_api_key()
    while True:
        try:
            item = jobq.get_nowait()
        except _q.Empty:
            return
        name = item["name"]
        done_mk = state_dir / f"{name}.done"
        fail_mk = state_dir / f"{name}.failed"
        if done_mk.exists():
            continue
        cmd, env = build_cmd_env(item, gpu, queue_dir, out_dir, scenes_root, args, api_key)
        log_path = log_dir / f"{name}.log"
        rc = 1
        for attempt in range(1, args.retries + 2):  # 首次 + retries 次重试
            with open(log_path, "ab") as lf:
                lf.write(f"\n===== [gpu{gpu}] {name} attempt {attempt} {time.strftime('%F %T')} =====\n"
                         .encode())
                lf.flush()
                rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO))
            if rc == 0:
                break
            print(f"[gpu{gpu}] {name} attempt {attempt} FAIL rc={rc}", flush=True)
        if rc == 0:
            fail_mk.unlink(missing_ok=True)
            done_mk.write_text(time.strftime("%F %T"))
            print(f"[gpu{gpu}] {name} OK", flush=True)
        else:
            fail_mk.write_text(f"{time.strftime('%F %T')} rc={rc} log={log_path}")
            print(f"[gpu{gpu}] {name} FAILED (见 {log_path})", flush=True)


def start_servers(gpus, queues, server_backend):
    """并发起每卡 server(各自阻塞等模型载入),返回时全部 ready。"""
    procs = []
    for g, q in zip(gpus, queues):
        Path(q).mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OPG_SERVER_QUEUE": str(q)}
        print(f"[pool] 起 opg-server gpu={g} queue={q} backend={server_backend}", flush=True)
        procs.append(subprocess.Popen(
            ["bash", str(CTL), "ensure", "--gpu", str(g), "--backend", server_backend], env=env))
    for p in procs:
        p.wait()
    for q in queues:
        ipc.wait_ready(str(q), timeout=3600)
    print("[pool] 所有卡 server 就绪", flush=True)


def stop_servers(queues):
    for q in queues:
        env = {**os.environ, "OPG_SERVER_QUEUE": str(q)}
        subprocess.call(["bash", str(CTL), "stop"], env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True, help="输入文件夹(扫一层)")
    ap.add_argument("--gpus", required=True, help="逗号分隔,如 0,1,2,3,4,5,6,7")
    ap.add_argument("--out", default="", help="输出根目录(可空,用 pipeline 默认)")
    ap.add_argument("--kinds", default="both", choices=["both", "image", "video"])
    ap.add_argument("--retries", type=int, default=1, help="失败重试次数(默认 1)")
    ap.add_argument("--retry-failed", action="store_true", help="重跑上次标记 .failed 的项")
    ap.add_argument("--per-gpu", type=int, default=1, help="每卡并发 worker 数(默认 1)")
    ap.add_argument("--image-steps", default="1 2 6 7 13 14 17 18")
    ap.add_argument("--video-steps", default="1 2 3 4 5 6 7 8 10 13 14 17 18")
    ap.add_argument("--precomputed-image-steps", default="6 7 13 14 17 18",
                    help="Steps for image scene dirs that already contain masks/config")
    ap.add_argument("--precomputed-video-steps", default="3 4 5 6 7 8 10 13 14 17 18",
                    help="Steps for video scene dirs that already contain masks/config")
    ap.add_argument("--video-extra-args", default="",
                    help="Extra args inserted before video pipeline steps, e.g. '--lock-static-mode off'")
    ap.add_argument("--image-extra-args", default="",
                    help="Extra args inserted before image pipeline steps")
    ap.add_argument("--state-dir", default="", help="进度/标记目录(默认 <out|in>/_pool_state)")
    ap.add_argument("--queue-prefix", default="/tmp/ovow_pool_q", help="每卡 queue 目录前缀")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    assert in_dir.is_dir(), f"--in 不是目录: {in_dir}"
    gpus = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    out_dir = Path(args.out).expanduser().resolve() if args.out else None
    base = out_dir if out_dir else in_dir
    state_dir = Path(args.state_dir).resolve() if args.state_dir else base / "_pool_state"
    log_dir = base / "_pool_logs"
    scenes_root = base / "_pool_scenes"
    for d in (state_dir, log_dir, scenes_root):
        d.mkdir(parents=True, exist_ok=True)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    items = scan_items(in_dir, args.kinds)
    n_img = sum(1 for it in items if it["kind"] == "image")
    n_vid = sum(1 for it in items if it["kind"] == "video")
    n_pre = sum(1 for it in items if it.get("precomputed"))

    # 续跑过滤
    pending = []
    skipped_done = skipped_failed = 0
    for it in items:
        if (state_dir / f"{it['name']}.done").exists():
            skipped_done += 1
            continue
        if (state_dir / f"{it['name']}.failed").exists() and not args.retry_failed:
            skipped_failed += 1
            continue
        pending.append(it)

    print(f"=== pool batch | 扫到 {len(items)} 项 (图{n_img}/视频{n_vid}/预计算{n_pre}) | "
          f"已完成跳过 {skipped_done} | 失败跳过 {skipped_failed} | 待跑 {len(pending)} ===")
    print(f"=== GPU {gpus} | 每卡 {args.per_gpu} worker | "
          f"retries={args.retries} ===")
    print(f"=== out={out_dir} state={state_dir} logs={log_dir} ===")
    if args.dry_run:
        for it in pending[:20]:
            tag = " precomputed" if it.get("precomputed") else ""
            print(f"  [{it['kind']}{tag}] {it['name']}  <- {it['path']}")
        if len(pending) > 20:
            print(f"  ... 及另外 {len(pending) - 20} 项")
        return
    if not pending:
        print("没有待跑项,结束。")
        return

    queues = [f"{args.queue_prefix}_gpu{g}" for g in gpus]
    server_backend = "none"
    api_key = read_api_key()
    if not api_key:
        print("[warn] 未读到 sk- API key,step1(Qwen 标注)可能失败", flush=True)

    t0 = time.time()
    start_servers(gpus, queues, server_backend)
    try:
        jobq = mp.Queue()
        for it in pending:
            jobq.put(it)
        procs = []
        for g, q in zip(gpus, queues):
            for _ in range(args.per_gpu):
                p = mp.Process(target=worker,
                               args=(g, q, jobq, state_dir, log_dir, out_dir, scenes_root, args, api_key))
                p.start()
                procs.append(p)
        # 进度监控
        total = len(pending)
        while any(p.is_alive() for p in procs):
            time.sleep(15)
            done = len(list(state_dir.glob("*.done")))
            failed = len(list(state_dir.glob("*.failed")))
            acc = done + failed
            pct = int(100 * acc / max(total, 1))
            el = int(time.time() - t0)
            print(f"[pool] {pct}% done={done} failed={failed} 待={max(total - acc, 0)} "
                  f"用时 {el // 60}m{el % 60}s", flush=True)
        for p in procs:
            p.join()
    finally:
        stop_servers(queues)

    done = len(list(state_dir.glob("*.done")))
    failed = sorted(p.stem for p in state_dir.glob("*.failed"))
    el = int(time.time() - t0)
    print("==================================================")
    print(f"pool batch 完成 | 总墙钟 {el // 60}m{el % 60}s | done={done} failed={len(failed)}")
    if failed:
        print(f"失败项({len(failed)}),清单见 {state_dir}/*.failed:")
        for n in failed[:30]:
            print(f"  {n}")
        if len(failed) > 30:
            print(f"  ... 及另外 {len(failed) - 30} 项 (重跑: 加 --retry-failed)")


if __name__ == "__main__":
    main()
