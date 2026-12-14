"""Download VQA-RAD or Path-VQA from the Hugging Face Hub and write the layout used by ``medvqa``.

    python scripts/prepare_data.py --dataset vqa-rad --root data/vqa-rad

Output (``--root``): ``images/<hash>.png`` plus ``trainset.json``, ``testset.json`` and, for
datasets with an official validation split, ``valset.json``. Images are named after a hash of their
pixels, so identical images share one file name and the image-level split stays leak-free.

Licences: VQA-RAD is CC0-1.0, Path-VQA is MIT. Check the dataset cards before redistributing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DATASETS = {"vqa-rad": "flaviagiammarino/vqa-rad", "path-vqa": "flaviagiammarino/path-vqa"}
SPLIT_FILES = {"train": "trainset.json", "validation": "valset.json", "test": "testset.json"}


def answer_type(answer: str) -> str:
    return "CLOSED" if answer.strip().lower() in {"yes", "no"} else "OPEN"


def export_split(split, images_dir: Path) -> list[dict]:
    records = []
    for item in split:
        image = item["image"].convert("RGB")
        name = hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()[:16] + ".png"
        target = images_dir / name
        if not target.exists():
            image.save(target)
        answer = str(item["answer"]).strip()
        records.append({"image_name": name, "question": str(item["question"]).strip(),
                        "answer": answer, "answer_type": answer_type(answer)})
    return records


def main() -> None:
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    images_dir = args.root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset(DATASETS[args.dataset])
    for split_name, file_name in SPLIT_FILES.items():
        if split_name not in data:
            continue
        records = export_split(data[split_name], images_dir)
        (args.root / file_name).write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"{split_name}: {len(records)} questions -> {args.root / file_name}")


if __name__ == "__main__":
    main()
