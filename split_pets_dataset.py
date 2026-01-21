import os
import random
import shutil
from pathlib import Path

random.seed(7)

SRC_ROOT = Path("/opt/app-root/src") / "cat-dogs"  # where Cat/ Dog folders exist
OUT_ROOT = Path("/opt/app-root/src") / "pets_split"

TRAIN_RATIO = 0.90
MAX_PER_CLASS = 1200  # demo subset, set None for full


def copy_files(files: list[Path], dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(str(f), str(dst_dir / f.name))


def main():
    if not SRC_ROOT.exists():
        raise FileNotFoundError(f"SRC_ROOT does not exist: {SRC_ROOT.resolve()}")

    # Expect exactly two dirs: Cat and Dog (case-sensitive to your current state)
    cat_dir = SRC_ROOT / "Cat"
    dog_dir = SRC_ROOT / "Dog"

    if not cat_dir.exists() or not dog_dir.exists():
        raise FileNotFoundError(
            "Expected folders Cat/ and Dog/ under SRC_ROOT. "
            f"Found: {list(SRC_ROOT.iterdir())}"
        )

    cats = sorted([p for p in cat_dir.iterdir() if p.is_file()])
    dogs = sorted([p for p in dog_dir.iterdir() if p.is_file()])

    if MAX_PER_CLASS is not None:
        cats = cats[:MAX_PER_CLASS]
        dogs = dogs[:MAX_PER_CLASS]

    random.shuffle(cats)
    random.shuffle(dogs)

    def split(items: list[Path]):
        n_train = int(len(items) * TRAIN_RATIO)
        return items[:n_train], items[n_train:]

    cats_train, cats_val = split(cats)
    dogs_train, dogs_val = split(dogs)

    # Clear output
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    (OUT_ROOT / "train" / "cat").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "train" / "dog").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "val" / "cat").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "val" / "dog").mkdir(parents=True, exist_ok=True)

    copy_files(cats_train, OUT_ROOT / "train" / "cat")
    copy_files(dogs_train, OUT_ROOT / "train" / "dog")
    copy_files(cats_val, OUT_ROOT / "val" / "cat")
    copy_files(dogs_val, OUT_ROOT / "val" / "dog")

    print("Split done.")
    print("Output folder:", OUT_ROOT)
    print("train/cat:", len(cats_train))
    print("train/dog:", len(dogs_train))
    print("val/cat:", len(cats_val))
    print("val/dog:", len(dogs_val))
    print("Next: upload pets_split/ to MinIO bucket 'dataset' under prefix 'pets/'")


if __name__ == "__main__":
    main()
