"""
Build the v2 dataset from your existing data/processed/trashcan_yolo:
  - splits the old 'val' into val + test, BY VIDEO (no video in two splits)
  - optionally merges the classes that the model can never tell apart

Usage (from the project root):
    python src/make_dataset_v2.py --variant 8class
    python src/make_dataset_v2.py --variant merged6
"""
import argparse, random, re, shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "trashcan_yolo"
OUT_BASE = ROOT / "data" / "processed"

NAMES8 = ["trash_etc", "trash_plastic", "trash_metal", "trash_wood",
          "trash_fabric", "trash_fishing_gear", "trash_paper", "trash_rubber"]

# merged6: fabric (4) and rubber (7) are merged into trash_etc (0).
# They were never detected correctly and were confused with etc/plastic/metal.
MERGED6_NAMES = ["trash_etc", "trash_plastic", "trash_metal", "trash_wood",
                 "trash_fishing_gear", "trash_paper"]
MERGED6_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 4, 6: 5, 7: 0}


def video_of(name):
    m = re.search(r"(vid_\d+)", name)
    if not m:
        raise ValueError(f"no video id in {name}")
    return m.group(1)


def copy_one(img, split, out, cmap):
    lbl = SRC / "labels" / img.parent.name / (img.stem + ".txt")
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, out / "images" / split / img.name)
    lines = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            cid = cmap[int(p[0])] if cmap else int(p[0])
            lines.append(" ".join([str(cid)] + p[1:]))
    (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["8class", "merged6"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = NAMES8 if args.variant == "8class" else MERGED6_NAMES
    cmap = None if args.variant == "8class" else MERGED6_MAP
    out = OUT_BASE / f"trashcan_v2_{args.variant}"
    if out.exists():
        raise SystemExit(f"{out} already exists - delete it first")

    train_imgs = sorted((SRC / "images" / "train").iterdir())
    val_imgs = sorted((SRC / "images" / "val").iterdir())

    # old val -> new val + test, by video
    by_vid = defaultdict(list)
    for p in val_imgs:
        by_vid[video_of(p.name)].append(p)
    vids = sorted(by_vid)
    random.Random(args.seed).shuffle(vids)
    half = len(vids) // 2
    val_v, test_v = set(vids[:half]), set(vids[half:])

    for p in train_imgs:
        copy_one(p, "train", out, cmap)
    for v in vids:
        for p in by_vid[v]:
            copy_one(p, "val" if v in val_v else "test", out, cmap)

    yaml = f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n"
    yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    (out / "data.yaml").write_text(yaml)

    n = lambda s: len(list((out / "images" / s).iterdir()))
    print(f"train={n('train')}  val={n('val')}  test={n('test')}")
    print(f"val videos={len(val_v)}  test videos={len(test_v)}")
    print("data.yaml:", out / "data.yaml")


if __name__ == "__main__":
    main()
