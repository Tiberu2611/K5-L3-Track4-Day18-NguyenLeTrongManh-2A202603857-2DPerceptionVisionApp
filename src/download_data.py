"""Lọc SWG Camera Traps (LILA BC) về 3 lớp chim / khi / chon, chia split theo location,
tải ảnh và ghi nhãn YOLO.

    python src/download_data.py --dry-run          # chỉ in thống kê + ghi manifest
    python src/download_data.py --per-class 2000   # tải ảnh (~0.6 MB/ảnh)
    python src/download_data.py --splits test      # chỉ tải test, đủ để chạy app và đo

train: 1 frame / sequence. val, test: mọi frame của sequence + thêm sequence trống (đo luật đếm).

Đầu ra trong data/: swg_3class.json, manifest.csv, data.yaml, images/<split>/, labels/<split>/
"""
import argparse
import csv
import io
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/"
IMAGE_SOURCES = {"gcp": BASE_URL, "azure": "https://lilawildlife.blob.core.windows.net/lila-wildlife/swg-camera-traps/"}
CLASSES = ["chim", "khi", "chon"]

BIRDS = {
    "silver_pheasant", "grey_peacock_pheasant", "red_junglefowl", "blue_whistling_thrush",
    "necklaced_laughingthrush_sp", "scaly_thrush", "crested_argus", "rufous_cheeked_laughingthrush",
    "siberian_thrush", "orange_headed_thrush", "brown_wood_owl", "emerald_dove",
    "white_crowned_forktail", "blue_pitta", "crested_serpent_eagle", "japanese_thrush",
    "bar_bellied_pitta", "lesser_yellownape", "silver_eared_mesia", "laughingthrush",
    "white-winged_magpie", "eurasian_woodcock", "large_scimitar_babbler", "blue_fronted_robin",
    "orange_breasted_trogon", "red_tailed_laughingthrush", "asian_fairy_bluebird", "forktail_sp",
    "eyebrowed_thrush", "rufous_eared_laughingthrush", "golden_babbler", "gray_laughingthrush",
    "red_collared_woodpecker", "indochinese_green_magpie", "common_green_magpie",
    "mountain_hawk_eagle", "rufous_necked_hornbill", "mountain_imperial_pigeon", "striated_heron",
    "black_throated_laughingthrush", "barred_cuckoo_dove", "white_tailed_robin",
    "grey_headed_canary_flycatcher", "unidentified_bird", "unidentified_partridge",
    "unidentified_pheasant", "unidentified_pitta", "unidentified_owl",
}
PRIMATES = {"red_shanked_douc", "phayres_langur", "hatinh_langur", "francois_langur", "gibbon"}
# "chon" gộp họ chồn (Mustelidae) và họ cầy / cầy lỏn theo quyết định của nhóm
MUSTELIDS_CIVETS = {
    "ferret_badger", "yellow_throated_marten", "hog_badger", "back_striped_weasel",
    "yellow_bellied_weasel", "unidentified_weasel", "spotted_linsang", "binturong",
    "crab_eating_mongoose",
}


def class_of(name):
    if name in BIRDS:
        return 0
    if "macaque" in name or name in PRIMATES:
        return 1
    if "civet" in name or name in MUSTELIDS_CIVETS:
        return 2
    return None


SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_splits(rows, ratios=SPLITS, seed=0):
    """Gán split theo location (cả camera nằm trọn trong một split), bám tỷ lệ số ảnh của từng lớp."""
    loc_counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        loc_counts[r["location"]][r["class"]] += 1
    totals = defaultdict(int)
    for r in rows:
        totals[r["class"]] += 1
    have = {s: defaultdict(int) for s in ratios}
    locs = sorted(loc_counts)
    random.Random(seed).shuffle(locs)
    locs.sort(key=lambda l: -sum(loc_counts[l].values()))  # location lớn xếp trước để dễ bù
    chosen = {}
    for loc in locs:
        # chọn split đang thiếu nhiều nhất (tính theo các lớp location này có)
        deficit = lambda s: sum(n * (ratios[s] - have[s][c] / totals[c]) for c, n in loc_counts[loc].items())
        s = max(ratios, key=deficit)
        chosen[loc] = s
        for c, n in loc_counts[loc].items():
            have[s][c] += n
    for r in rows:
        r["split"] = chosen[r["location"]]
    return rows


def yolo_line(cls, bbox, w, h):
    x, y, bw, bh = bbox
    clip = lambda v: min(max(v, 0.0), 1.0)
    return f"{cls} {clip((x + bw / 2) / w):.6f} {clip((y + bh / 2) / h):.6f} {clip(bw / w):.6f} {clip(bh / h):.6f}"


# nhãn mơ hồ (có thể là chim / khỉ / chồn) không được dùng làm ảnh âm
AMBIGUOUS = {"unidentified_animal", "unidentified_mammal", "unidentified_small_mammal",
             "unidentified_small_animal", "problem", "ignore", "blurred", "human"}


def select(data, per_class, seed, empty_ratio=0.2, train_negatives=0):
    names = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"] if not i.get("corrupt")}
    boxes = defaultdict(list)
    nonempty, other_imgs, ambiguous_imgs = set(), set(), set()
    for a in data["annotations"]:
        n = names[a["category_id"]]
        if n != "empty":
            nonempty.add(a["image_id"])
        if n in AMBIGUOUS:
            ambiguous_imgs.add(a["image_id"])
        elif n != "empty" and class_of(n) is None:
            other_imgs.add(a["image_id"])
        cls = class_of(names[a["category_id"]])
        if cls is not None and "bbox" in a and a["image_id"] in images:
            boxes[a["image_id"]].append((cls, a["bbox"], a))

    def make_row(iid, cls_name, split=None):
        im = images[iid]
        return {
            "image_id": iid,
            "file_name": im["file_name"],
            "class": cls_name,
            "split": split,
            "location": im["location"],
            "seq_id": im["seq_id"],
            "datetime": im["datetime"],
            "labels": [yolo_line(c, b, im["width"], im["height"]) for c, b, _ in boxes[iid]],
            "image": im,
            "annotations": [dict(a, category_id=c, original_category=names[a["category_id"]])
                            for c, _, a in boxes[iid]],
        }

    # 1 ảnh ngẫu nhiên / sequence để các frame gần giống nhau không chiếm chỗ
    by_seq = defaultdict(list)
    for iid in boxes:
        by_seq[images[iid]["seq_id"]].append(iid)
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for seq in sorted(by_seq):
        iid = rng.choice(sorted(by_seq[seq]))
        by_class[min(b[0] for b in boxes[iid])].append(iid)

    rows = []
    for cls, ids in sorted(by_class.items()):
        rng.shuffle(ids)
        rows += [make_row(iid, CLASSES[cls]) for iid in (ids[:per_class] if per_class else ids)]
    rows = assign_splits(rows, seed=seed)

    # val/test: giữ đủ mọi frame của sequence đã chọn và thêm sequence trống, để đo được luật đếm
    frames = defaultdict(list)
    for im in images.values():
        frames[im["seq_id"]].append(im["id"])
    out = [r for r in rows if r["split"] == "train"]
    for r in rows:
        if r["split"] != "train":
            out += [make_row(i, r["class"], r["split"]) for i in sorted(frames[r["seq_id"]])]
    loc_split = {r["location"]: r["split"] for r in rows}
    for split in ("val", "test"):
        n_seq = sum(r["split"] == split for r in rows)
        empty = sorted(s for s, ids in frames.items()
                       if loc_split.get(images[ids[0]]["location"]) == split and not nonempty.intersection(ids))
        for seq in rng.sample(empty, min(len(empty), int(n_seq * empty_ratio))):
            out += [make_row(i, "empty", split) for i in sorted(frames[seq])]

    # train: thêm ảnh âm (nhãn rỗng) ở camera thuộc train, một nửa ảnh trống, một nửa loài khác.
    # RNG riêng để val/test giữ nguyên, so sánh với baseline mới công bằng.
    if train_negatives:
        neg_rng = random.Random(seed + 1)
        has3 = {images[i]["seq_id"] for i in boxes}
        pools = {"empty": [], "khac": []}
        for s in sorted(frames):
            ids = frames[s]
            if loc_split.get(images[ids[0]]["location"]) != "train" or s in has3 or ambiguous_imgs.intersection(ids):
                continue
            if not nonempty.intersection(ids):
                pools["empty"].append(sorted(ids))
            elif other_imgs.intersection(ids):
                pools["khac"].append(sorted(i for i in ids if i in other_imgs))
        for name, pool in pools.items():
            for ids in neg_rng.sample(pool, min(len(pool), train_negatives // 2)):
                out.append(make_row(neg_rng.choice(ids), name, "train"))
    return out


def download(row, out, resize=0, base_url=BASE_URL):
    stem = row["file_name"].replace("/", "__").rsplit(".", 1)[0]
    img = out / "images" / row["split"] / f"{stem}.jpg"
    lbl = out / "labels" / row["split"] / f"{stem}.txt"
    lbl.write_text("\n".join(row["labels"]) + "\n", encoding="utf-8")
    if img.exists() and img.stat().st_size > 0:
        return "skip"
    tmp = img.with_suffix(".part")
    try:
        with urllib.request.urlopen(base_url + row["file_name"], timeout=30) as response:
            content = response.read()
        if resize:
            from PIL import Image

            with Image.open(io.BytesIO(content)) as im:  # nhãn YOLO đã chuẩn hoá nên thu nhỏ ảnh không đổi nhãn
                im.thumbnail((resize, resize))
                im.save(tmp, "JPEG", quality=90)
        else:
            tmp.write_bytes(content)
        tmp.replace(img)
        return "ok"
    except Exception as e:  # lỗi mạng một ảnh không dừng cả lượt tải; chạy lại sẽ tải tiếp
        tmp.unlink(missing_ok=True)
        return f"fail {row['file_name']}: {e}"


def load_metadata(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read(next(n for n in z.namelist() if n.endswith(".json"))))
    return json.loads(path.read_text(encoding="utf-8"))


def write_yolo_splits(rows, out):
    # Các ảnh âm của thí nghiệm cũ có thể vẫn còn trên đĩa khi chạy lại baseline.
    lists = {s: [] for s in SPLITS}
    for r in rows:
        stem = r["file_name"].replace("/", "__").rsplit(".", 1)[0]
        image = f"images/{r['split']}/{stem}.jpg"
        if (out / image).is_file():
            lists[r["split"]].append(f"./{image}\n")
    for split, lines in lists.items():
        (out / f"{split}.txt").write_text("".join(lines), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        f"names: {dict(enumerate(CLASSES))}\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=ROOT / "swg_camera_traps.bounding_boxes.with_species.zip", type=Path,
                   help="file .json hoặc .zip chứa file .json gốc")
    p.add_argument("--out", default=ROOT / "data", type=Path)
    p.add_argument("--per-class", type=int, default=2000, help="0 = lấy hết")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS),
                   help="chỉ tải các split này, ví dụ --splits test để chạy app trên máy")
    p.add_argument("--resize", type=int, default=1280, help="cạnh dài tối đa khi lưu ảnh, 0 = giữ nguyên (~0.6 MB/ảnh)")
    p.add_argument("--image-source", choices=IMAGE_SOURCES, default="gcp", help="máy chủ ảnh SWG")
    p.add_argument("--train-negatives", type=int, default=0,
                   help="thêm N ảnh âm vào train (N/2 ảnh trống + N/2 ảnh loài khác, nhãn rỗng)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    data = load_metadata(args.json)
    rows = select(data, args.per_class, args.seed, train_negatives=args.train_negatives)
    args.out.mkdir(parents=True, exist_ok=True)
    # ngày hoạt động của camera tính trên TOÀN BỘ ảnh gốc (kể cả loài khác, ảnh trống), làm mẫu số cho RAI
    span = {}
    for im in data["images"]:
        lo, hi = span.get(im["location"], (im["datetime"], im["datetime"]))
        span[im["location"]] = (min(lo, im["datetime"]), max(hi, im["datetime"]))
    with open(args.out / "cameras.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("camera", "first", "last")] + [(k, *v) for k, v in sorted(span.items())])
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image_id", "file_name", "class", "split", "location", "seq_id", "datetime"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    # JSON con theo định dạng gốc (COCO Camera Traps), chỉ 3 lớp và các ảnh đã chọn
    subset = {
        "info": {"description": "SWG Camera Traps (LILA BC), lọc 3 lớp chim/khi/chon", "source": BASE_URL},
        "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)],
        "images": [dict(r["image"], split=r["split"]) for r in rows],
        "annotations": [a for r in rows for a in r["annotations"]],
    }
    (args.out / "swg_3class.json").write_text(json.dumps(subset, ensure_ascii=False, indent=1), encoding="utf-8")

    stats = defaultdict(int)
    for r in rows:
        stats[(r["split"], r["class"])] += 1
    for s in SPLITS:
        kinds = CLASSES + ["empty", "khac"]
        print(f"{s:5} {sum(stats[(s, c)] for c in kinds):5} ảnh", {c: stats[(s, c)] for c in kinds})
    todo = [r for r in rows if r["split"] in args.splits]
    print(f"{len(rows)} ảnh tổng; tải {len(todo)} ảnh ({','.join(args.splits)}), lưu lượng tải ~{len(todo) * 0.6 / 1024:.1f} GB")
    if args.dry_run:
        return

    for s in ("train", "val", "test"):
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    fails = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(lambda r: download(r, args.out, args.resize, IMAGE_SOURCES[args.image_source]), todo), 1):
            if res.startswith("fail"):
                fails.append(res)
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    write_yolo_splits(rows, args.out)
    print(f"xong, lỗi {len(fails)}")
    if fails:
        (args.out / "failed.txt").write_text("\n".join(fails), encoding="utf-8")


if __name__ == "__main__":
    main()
