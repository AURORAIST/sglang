"""Download the three benchmark corpora into ``dataset/``.

Idempotent: a dataset whose folder already holds files is skipped, so the
script can be rerun after adding or moving a corpus without pulling gigabytes
again. Paths and repos come from ``dataset_registry.py``.
"""

import os

from huggingface_hub import snapshot_download

from dataset_registry import DATASETS, DATASET_ROOT


def populated(folder):
    return folder.is_dir() and any(folder.iterdir())


def download_dataset(name, spec):
    target = DATASET_ROOT / spec["folder"]
    if populated(target):
        print(f"skip {name}: {target} already holds data")
        return True
    print(f"downloading {spec['repo']} -> {target}")
    try:
        snapshot_download(
            repo_id=spec["repo"],
            repo_type="dataset",
            local_dir=str(target),
            max_workers=8,
        )
    except Exception as error:  # noqa: BLE001 - report every corpus, not just the first
        print(f"failed {name} ({spec['repo']}): {error}")
        return False
    print(f"done {name}")
    return True


def main():
    os.makedirs(DATASET_ROOT, exist_ok=True)
    failed = [name for name, spec in DATASETS.items() if not download_dataset(name, spec)]
    if failed:
        raise SystemExit(f"missing corpora: {', '.join(failed)}")


if __name__ == "__main__":
    main()
