#!/usr/bin/env python3
"""Print or run a suite of NavChat memory evaluation configs."""

from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


def _count_episodes(benchmark_dir: str) -> int:
    """Count benchmark episode directories."""
    p = Path(benchmark_dir)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[1] / p
    return sum(1 for d in p.iterdir() if d.is_dir())


def _build_command(args: argparse.Namespace, cfg_path: Path) -> List[str]:
    cmd = [
        args.python,
        "run_navchat_memory_evaluation.py",
        "--cfg_file",
        str(cfg_path),
        "--benchmark_dir",
        args.benchmark_dir,
    ]
    if not getattr(args, "cache_only", False):
        cmd += ["--task", args.task]
    if getattr(args, "_episode_offset", 0):
        cmd += ["--episode_offset", str(args._episode_offset)]
    if getattr(args, "_max_episodes_override", 0):
        cmd += ["--max_episodes", str(args._max_episodes_override)]
    elif args.max_episodes:
        cmd += ["--max_episodes", str(args.max_episodes)]
    if args.max_items_per_episode:
        cmd += ["--max_items_per_episode", str(args.max_items_per_episode)]
    if args.max_qa_items_per_episode:
        cmd += ["--max_qa_items_per_episode", str(args.max_qa_items_per_episode)]
    if args.max_nav_items_per_episode:
        cmd += ["--max_nav_items_per_episode", str(args.max_nav_items_per_episode)]
    if args.item_sampling != "head":
        cmd += ["--item_sampling", args.item_sampling]
    if args.item_sampling_seed != 77:
        cmd += ["--item_sampling_seed", str(args.item_sampling_seed)]
    if args.item_manifest:
        cmd += ["--item_manifest", args.item_manifest]
    if args.resume:
        cmd += ["--resume"]
    if args.cache_only:
        cmd += ["--cache_only"]
    if args.snapshot_cache_dir:
        cmd += ["--snapshot_cache_dir", args.snapshot_cache_dir]
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_glob", default="cfg/navchat_memory_suite/*.yaml")
    parser.add_argument(
        "--configs",
        nargs="*",
        default=[],
        help="Explicit config files under 3D-Mem/. If set, --config_glob is ignored.",
    )
    parser.add_argument(
        "--benchmark_dir",
        default="/path/to/benchmark",
    )
    parser.add_argument("--task", choices=("qa", "nav", "both"), default="both")
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument("--max_items_per_episode", type=int, default=0)
    parser.add_argument("--max_qa_items_per_episode", type=int, default=0)
    parser.add_argument("--max_nav_items_per_episode", type=int, default=0)
    parser.add_argument("--item_sampling", choices=("head", "random", "stratified"), default="head")
    parser.add_argument("--item_sampling_seed", type=int, default=77)
    parser.add_argument(
        "--item_manifest",
        default="",
        help="Fixed subset manifest passed to each evaluation run.",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--execute", action="store_true", help="Run commands instead of only printing them.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run configs concurrently. One process is launched per available GPU slot.",
    )
    parser.add_argument(
        "--gpus",
        default="",
        help="Comma-separated physical GPU ids for --parallel, e.g. 0,1,2,3,4. "
        "Each child sees one GPU as cuda:0 via CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--parallel_per_gpu",
        type=int,
        default=1,
        help="Number of concurrent jobs per listed GPU. Keep this at 1 for heavy VLM runs.",
    )
    parser.add_argument(
        "--job_log_dir",
        default="results_smoke/navchat_memory_suite_job_logs",
        help="Directory under 3D-Mem/ for per-config stdout/stderr logs.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Continue launching queued jobs after a job fails.",
    )
    parser.add_argument(
        "--stagger_seconds",
        type=float,
        default=5.0,
        help="Delay between parallel launches to reduce simultaneous model-load pressure.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Pass --resume to each evaluation run (resume from existing results).",
    )
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Pass --cache_only to each run: build snapshot cache only, skip inference.",
    )
    parser.add_argument(
        "--snapshot_cache_dir",
        default="",
        help="Shared phase1 snapshot cache directory passed to all evaluation runs. "
             "Configs with identical observation params share cached YOLO/SAM/CLIP results.",
    )
    return parser.parse_args()


def _gpu_slots(args: argparse.Namespace) -> List[str]:
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        gpus = ["0"]
    slots: List[str] = []
    for gpu in gpus:
        slots.extend([gpu] * max(1, int(args.parallel_per_gpu)))
    return slots


def _format_cmd(cmd: List[str]) -> str:
    return " ".join(shlex.quote(x) for x in cmd)


def _run_parallel(args: argparse.Namespace, repo_root: Path, cfg_paths: List[Path]) -> None:
    slots = _gpu_slots(args)
    log_dir = repo_root / args.job_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    queue = list(enumerate(cfg_paths, 1))
    running: Dict[subprocess.Popen, Tuple[int, Path, str, Path, object]] = {}
    failures: List[Tuple[int, Path, int]] = []

    def launch(slot_gpu: str) -> None:
        idx, cfg_path = queue.pop(0)
        rel_cfg = cfg_path.relative_to(repo_root)
        cmd = _build_command(args, rel_cfg)
        log_path = log_dir / f"{cfg_path.stem}.log"
        log_file = log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = slot_gpu
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        print(
            f"[launch {idx}/{len(cfg_paths)} gpu={slot_gpu}] {_format_cmd(cmd)} "
            f"> {log_path.relative_to(repo_root)}",
            flush=True,
        )
        proc = subprocess.Popen(
            cmd,
            cwd=repo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        running[proc] = (idx, cfg_path, slot_gpu, log_path, log_file)

    for gpu in slots:
        if not queue:
            break
        launch(gpu)
        if args.stagger_seconds > 0 and queue:
            time.sleep(args.stagger_seconds)

    while running:
        finished = []
        for proc, meta in running.items():
            returncode = proc.poll()
            if returncode is None:
                continue
            finished.append((proc, returncode, meta))

        if not finished:
            time.sleep(2.0)
            continue

        for proc, returncode, (idx, cfg_path, slot_gpu, log_path, log_file) in finished:
            log_file.close()
            del running[proc]
            status = "ok" if returncode == 0 else f"failed rc={returncode}"
            print(
                f"[done {idx}/{len(cfg_paths)} gpu={slot_gpu}] {cfg_path.name}: {status} "
                f"log={log_path.relative_to(repo_root)}",
                flush=True,
            )
            if returncode != 0:
                failures.append((idx, cfg_path, returncode))
                if not args.continue_on_error:
                    for other_proc, other_meta in list(running.items()):
                        _, other_cfg, other_gpu, other_log, other_log_file = other_meta
                        print(f"[terminate gpu={other_gpu}] {other_cfg.name} log={other_log.relative_to(repo_root)}", flush=True)
                        other_proc.terminate()
                        other_log_file.close()
                    raise subprocess.CalledProcessError(returncode, str(cfg_path))

            if queue:
                launch(slot_gpu)
                if args.stagger_seconds > 0 and queue:
                    time.sleep(args.stagger_seconds)

    if failures:
        print("Failures:", flush=True)
        for idx, cfg_path, returncode in failures:
            print(f"  [{idx}/{len(cfg_paths)}] {cfg_path.name}: rc={returncode}", flush=True)
        raise SystemExit(1)


def _run_cache_parallel(args: argparse.Namespace, repo_root: Path, cfg_paths: List[Path]) -> None:
    """Parallel cache build: split episodes across GPU slots, one process per slot per config."""
    slots = _gpu_slots(args)
    n_slots = len(slots)
    total_episodes = _count_episodes(args.benchmark_dir)
    chunk = math.ceil(total_episodes / n_slots)

    log_dir = repo_root / args.job_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    # Build one job per (cfg, gpu_slot) with episode range.
    jobs: List[Tuple[int, Path, str, int, int]] = []  # (job_idx, cfg, gpu, offset, count)
    job_idx = 0
    for cfg_path in cfg_paths:
        for slot_i, gpu in enumerate(slots):
            offset = slot_i * chunk
            count = min(chunk, total_episodes - offset)
            if count <= 0:
                break
            job_idx += 1
            jobs.append((job_idx, cfg_path, gpu, offset, count))

    total_jobs = len(jobs)
    print(
        f"Cache build: {total_episodes} episodes → {n_slots} GPU slots × {len(cfg_paths)} config(s) "
        f"= {total_jobs} jobs (~{chunk} ep/slot)",
        flush=True,
    )

    running: Dict[subprocess.Popen, Tuple[int, Path, str, Path, object]] = {}
    failures: List[Tuple[int, Path, int]] = []

    def launch(job: Tuple[int, Path, str, int, int]) -> None:
        idx, cfg_path, gpu, offset, count = job
        import copy
        fake_args = copy.copy(args)
        fake_args._episode_offset = offset
        fake_args._max_episodes_override = count
        rel_cfg = cfg_path.relative_to(repo_root)
        cmd = _build_command(fake_args, rel_cfg)
        log_path = log_dir / f"{cfg_path.stem}_gpu{gpu}_ep{offset}-{offset+count-1}.log"
        log_file = log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        print(
            f"[launch {idx}/{total_jobs} gpu={gpu} ep={offset}..{offset+count-1}] "
            f"{_format_cmd(cmd)} > {log_path.relative_to(repo_root)}",
            flush=True,
        )
        proc = subprocess.Popen(
            cmd, cwd=repo_root, env=env,
            stdout=log_file, stderr=subprocess.STDOUT, text=True,
        )
        running[proc] = (idx, cfg_path, gpu, log_path, log_file)

    # Launch all jobs immediately (one per slot).
    for job in jobs:
        launch(job)
        if args.stagger_seconds > 0 and job != jobs[-1]:
            time.sleep(args.stagger_seconds)

    while running:
        finished = []
        for proc, meta in running.items():
            returncode = proc.poll()
            if returncode is not None:
                finished.append((proc, returncode, meta))
        if not finished:
            time.sleep(2.0)
            continue
        for proc, returncode, (idx, cfg_path, gpu, log_path, log_file) in finished:
            log_file.close()
            del running[proc]
            status = "ok" if returncode == 0 else f"failed rc={returncode}"
            print(f"[done {idx}/{total_jobs} gpu={gpu}] {cfg_path.name}: {status}", flush=True)
            if returncode != 0:
                failures.append((idx, cfg_path, returncode))
                if not args.continue_on_error:
                    for p, m in list(running.items()):
                        p.terminate()
                        m[4].close()
                    raise subprocess.CalledProcessError(returncode, str(cfg_path))

    if failures:
        print(f"\n{len(failures)} job(s) failed:", flush=True)
        for idx, cfg_path, rc in failures:
            print(f"  [{idx}] {cfg_path.name} rc={rc}", flush=True)
        raise SystemExit(1)
    print(f"\nAll {total_jobs} cache jobs completed.", flush=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.configs:
        cfg_paths = []
        for config in args.configs:
            path = Path(config)
            if not path.is_absolute():
                path = repo_root / path
            cfg_paths.append(path)
    else:
        cfg_paths = sorted(repo_root.glob(args.config_glob))
    if args.limit:
        cfg_paths = cfg_paths[: args.limit]
    if not cfg_paths:
        raise SystemExit(f"No configs matched {args.config_glob!r}. Run tools/make_navchat_memory_experiment_configs.py first.")

    if args.cache_only and args.parallel:
        # Preview: show per-GPU episode splits.
        slots = _gpu_slots(args)
        total_episodes = _count_episodes(args.benchmark_dir)
        chunk = math.ceil(total_episodes / len(slots))
        import copy
        job_idx = 0
        for cfg_path in cfg_paths:
            for slot_i, gpu in enumerate(slots):
                offset = slot_i * chunk
                count = min(chunk, total_episodes - offset)
                if count <= 0:
                    break
                job_idx += 1
                fake_args = copy.copy(args)
                fake_args._episode_offset = offset
                fake_args._max_episodes_override = count
                cmd = _build_command(fake_args, cfg_path.relative_to(repo_root))
                print(
                    f"[{job_idx} gpu={gpu} ep={offset}..{offset+count-1}] "
                    f"CUDA_VISIBLE_DEVICES={gpu} {_format_cmd(cmd)}",
                    flush=True,
                )
    else:
        for idx, cfg_path in enumerate(cfg_paths, 1):
            cmd = _build_command(args, cfg_path.relative_to(repo_root))
            if args.parallel:
                gpu_preview = ",".join(_gpu_slots(args))
                print(
                    f"[{idx}/{len(cfg_paths)} gpu_slots={gpu_preview}] "
                    f"CUDA_VISIBLE_DEVICES=<slot> {_format_cmd(cmd)}",
                    flush=True,
                )
            else:
                print(f"[{idx}/{len(cfg_paths)}] {_format_cmd(cmd)}", flush=True)

    if args.execute and args.parallel:
        if args.cache_only:
            _run_cache_parallel(args, repo_root, cfg_paths)
        else:
            _run_parallel(args, repo_root, cfg_paths)
        return

    for idx, cfg_path in enumerate(cfg_paths, 1):
        cmd = _build_command(args, cfg_path.relative_to(repo_root))
        if args.execute:
            subprocess.run(cmd, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
