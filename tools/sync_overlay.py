#!/usr/bin/env python3
"""同步并校验 MemT 覆盖层与 SGLang 运行树。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"
MANIFEST = ROOT / "manifest.json"
DEFAULT_TARGET = ROOT.parent / "1211" / "sglang-0.5.16"


class SyncError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def overlay_files() -> dict[str, Path]:
    files = {}
    for path in OVERLAY.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix == ".pyc" or any(part.endswith(".egg-info") for part in path.parts):
            continue
        relative = path.relative_to(OVERLAY)
        if relative.is_absolute() or ".." in relative.parts:
            raise SyncError(f"非法覆盖层路径：{relative}")
        files[relative.as_posix()] = path
    if not files:
        raise SyncError(f"覆盖层为空：{OVERLAY}")
    return dict(sorted(files.items()))


def refresh() -> None:
    files = overlay_files()
    data = {
        "format": 1,
        "sglang_version": "0.5.16",
        "source_of_truth": "overlay",
        "file_count": len(files),
        "files": {relative: sha256(path) for relative, path in files.items()},
    }
    MANIFEST.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已更新 {MANIFEST}：{len(files)} 个文件")


def verify_overlay() -> dict[str, Path]:
    if not MANIFEST.is_file():
        raise SyncError("缺少 manifest.json，请先执行 refresh")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if data.get("format") != 1 or data.get("sglang_version") != "0.5.16":
        raise SyncError("manifest 格式或 SGLang 版本不匹配")
    expected = data.get("files")
    if not isinstance(expected, dict):
        raise SyncError("manifest.files 必须是对象")

    files = overlay_files()
    actual_names = set(files)
    expected_names = set(expected)
    errors = []
    for relative in sorted(expected_names - actual_names):
        errors.append(f"覆盖层缺少：{relative}")
    for relative in sorted(actual_names - expected_names):
        errors.append(f"未登记文件：{relative}（请执行 refresh）")
    for relative in sorted(actual_names & expected_names):
        if sha256(files[relative]) != expected[relative]:
            errors.append(f"清单已过期：{relative}（请执行 refresh）")
    if errors:
        raise SyncError("\n".join(errors))
    return files


def check_target(target: Path, files: dict[str, Path]) -> int:
    if not (target / "python/sglang/srt").is_dir():
        raise SyncError(f"不是有效的 SGLang 源码树：{target}")
    mismatches = []
    for relative, source in files.items():
        destination = target / relative
        if not destination.is_file():
            mismatches.append(f"运行树缺少：{relative}")
        elif sha256(destination) != sha256(source):
            mismatches.append(f"运行树不一致：{relative}")
    if mismatches:
        raise SyncError("\n".join(mismatches))
    print(f"校验通过：{len(files)} 个文件与 {target} 一致")
    return 0


def apply(target: Path, files: dict[str, Path]) -> None:
    if not (target / "python/sglang/srt").is_dir():
        raise SyncError(f"不是有效的 SGLang 源码树：{target}")
    copied = 0
    for relative, source in files.items():
        destination = target / relative
        if destination.is_file() and sha256(destination) == sha256(source):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    check_target(target, files)
    print(f"同步完成：复制 {copied} 个，未变化 {len(files) - copied} 个")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("apply", "check", "refresh"))
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    try:
        if args.command == "refresh":
            refresh()
            return 0
        files = verify_overlay()
        if args.command == "check":
            return check_target(args.target, files)
        apply(args.target, files)
        return 0
    except (SyncError, OSError, json.JSONDecodeError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
