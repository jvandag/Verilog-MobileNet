"""Build paired MobileNet datasets from Open Images and the ESP32 RGB565 path.

From the Open Images V7 download page, save the boxable class names as
classes.csv. Save the Boxes and Image IDs downloads for each official split
as {split}-boxes.csv and {split}-images.csv in the --annotations directory.
See https://storage.googleapis.com/openimages/web/download_v7.html.

The output contains lossless PNGs under {320,64,128}/{split}/{class}/.
The 320-pixel crops are square, centered on the annotated object, and resized
with Lanczos when needed. The smaller PNGs both model the uploader's default
RGB565 path. The 128-pixel area resize is a software reference for future RTL.
The manifest records pairing, crop coordinates, and source photo attribution.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_HOST = "https://open-images-dataset.s3.amazonaws.com"
SIZE = 320
CLASSES = ("bird", "cat", "dog", "horse")
SPLITS = {"test": 200, "validation": 100, "train": 1000}
SIZES = (320, 64, 128)
ATTRIBUTION = ("OriginalLandingURL", "Author", "AuthorProfileURL", "Title", "License", "OriginalMD5")
ROTATIONS = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}


def to_rgb565(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.uint16, copy=False), -1, 0)
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def from_rgb565(pixels):
    r = (pixels >> 11) & 31
    g = (pixels >> 5) & 63
    b = pixels & 31
    return np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)), axis=-1).astype(np.uint8)


def open_images_candidates(annotations, split, classes):
    boxes = {}
    mixed = set()
    labels = {key.encode(): value for key, value in classes.items()}
    with (annotations / f"{split}-boxes.csv").open("rb") as source:
        next(source)
        for line in source:
            image_id, _, label, rest = line.split(b",", 3)
            if label not in labels:
                continue
            name = labels[label]
            confidence, x0, x1, y0, y1, occluded, truncated, group, depiction, inside, *_ = rest.rstrip().split(b",")
            if depiction != b"0" or inside != b"0" or confidence != b"1":
                continue
            previous = boxes.get(image_id)
            if previous and previous[0] != name:
                mixed.add(image_id)
            box = tuple(map(float, (x0, y0, x1, y1)))
            area = (box[2] - box[0]) * (box[3] - box[1])
            # Remember the class for group-only images to filter mixed labels.
            area = area if group == b"0" else 0
            if previous is None or area > previous[1]:
                boxes[image_id] = (name, area, box, occluded == b"1", truncated == b"1")

    candidates = {name: [] for name in CLASSES}
    with (annotations / f"{split}-images.csv").open("rb") as source:
        header = next(source).decode("utf-8-sig")
        relevant = (line.decode("utf-8-sig") for line in source if line[:16] in boxes and line[:16] not in mixed)
        for row in csv.DictReader(relevant, fieldnames=next(csv.reader([header]))):
            image_id = row["ImageID"]
            name, area, box, occluded, truncated = boxes[image_id.encode()]
            if area <= 0 or not row["License"] or not row["Author"]:
                continue
            metadata = {field: row[field] for field in ATTRIBUTION}
            rotation = row["Rotation"].removesuffix(".0")
            metadata["rotation_ccw"] = int(rotation) if rotation in ("90", "180", "270") else 0
            metadata["occluded"] = occluded
            metadata["truncated"] = truncated
            candidates[name].append((image_id, box, metadata))
    return candidates


def coco_train_candidates(archive):
    """Read the official COCO training boxes and keep unambiguous animal photos."""
    with zipfile.ZipFile(archive) as zipped, zipped.open("annotations/instances_train2017.json") as source:
        data = json.load(source)
    labels = {row["id"]: row["name"] for row in data["categories"] if row["name"] in CLASSES}
    licenses = {row["id"]: row["url"] for row in data["licenses"]}
    boxes, image_classes = {}, {}
    for ann in data["annotations"]:
        kind = ann["category_id"]
        if kind not in labels:
            continue
        image_id = ann["image_id"]
        image_classes.setdefault(image_id, set()).add(kind)
        x, y, width, height = ann["bbox"]
        area = width * height
        if not ann["iscrowd"] and (image_id not in boxes or area > boxes[image_id][0]):
            boxes[image_id] = (area, x, y, width, height)
    candidates = {name: [] for name in CLASSES}
    for photo in data["images"]:
        image_id = photo["id"]
        width, height = photo["width"], photo["height"]
        if min(width, height) < SIZE or image_id not in boxes or len(image_classes[image_id]) != 1:
            continue
        _, x, y, w, h = boxes[image_id]
        if max(w, h) < 96:
            continue
        name = labels[next(iter(image_classes[image_id]))]
        box = (x / width, y / height, (x + w) / width, (y + h) / height)
        metadata = {
            "data_source": "COCO 2017",
            "hosted_image": f"http://images.cocodataset.org/train2017/{photo['file_name']}",
            "OriginalLandingURL": photo["flickr_url"],
            "License": licenses[photo["license"]],
            "OriginalMD5": "",
            "rotation_ccw": 0,
            "coco_id": image_id,
            "native_320": width == height == SIZE,
        }
        candidates[name].append((f"coco-{image_id:012d}", box, metadata))
    return candidates


def flickr_id(url):
    parts = urlsplit(url)
    if parts.hostname and parts.hostname.endswith(".staticflickr.com"):
        match = re.fullmatch(r"(\d+)_.*", parts.path.rsplit("/", 1)[-1])
    elif parts.hostname in ("www.flickr.com", "flickr.com"):
        match = re.match(r"/photos/[^/]+/(\d+)(?:/|$)", parts.path)
    else:
        return None
    return match[1] if match else None


def crop_320(image, box):
    """Center the upload-sized crop around the annotated animal."""
    # Open Images boxes use the hosted JPEG's unrotated coordinates.
    image = image.convert("RGB")
    width, height = image.size
    if min(width, height) < SIZE:
        return None
    x0, y0, x1, y1 = (coord * extent for coord, extent in zip(box, (width, height) * 2))
    animal_size = max(x1 - x0, y1 - y0)
    if animal_size < 96:
        return None
    side = min(width, height, max(SIZE, math.ceil(1.25 * animal_size)))
    left = min(width - side, max(0, round((x0 + x1 - side) / 2)))
    top = min(height - side, max(0, round((y0 + y1 - side) / 2)))
    crop = (left, top, left + side, top + side)
    overlap_width = max(0, min(x1, crop[2]) - max(x0, crop[0]))
    overlap_height = max(0, min(y1, crop[3]) - max(y0, crop[1]))
    if overlap_width * overlap_height < 0.8 * (x1 - x0) * (y1 - y0):
        return None
    resized = image.crop(crop).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    resized.info.clear()
    return resized, crop, (width, height)


def downscale_64(rgb):
    """Match the FPGA's 5x5 box filter and integer rounding."""
    sums = rgb.reshape(64, 5, 64, 5, 3).sum(axis=(1, 3), dtype=np.uint16)
    return ((sums + 12) // 25).astype(np.uint8)


def two_area_sums(pixels):
    """Integrate two 2.5-pixel output bins in each group of five pixels."""
    paired = np.empty((*pixels.shape[:-2], 2, 3), dtype=np.uint16)
    paired[..., 0, :] = 2 * pixels[..., 0, :] + 2 * pixels[..., 1, :] + pixels[..., 2, :]
    paired[..., 1, :] = pixels[..., 2, :] + 2 * pixels[..., 3, :] + 2 * pixels[..., 4, :]
    return paired


def downscale_128(rgb):
    """Reference 5:2 area filter using half-pixel units and one final rounding."""
    horizontal = two_area_sums(rgb.astype(np.uint16).reshape(320, 64, 5, 3))
    columns = horizontal.reshape(320, 128, 3).transpose(1, 0, 2).reshape(128, 64, 5, 3)
    totals = two_area_sums(columns).reshape(128, 128, 3).transpose(1, 0, 2)
    return ((totals + 12) // 25).astype(np.uint8)


def fetch_crop(split, candidate):
    image_id, box, metadata = candidate
    url = metadata.get("hosted_image", f"{IMAGE_HOST}/{split}/{image_id}.jpg")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=12) as response:
                content = response.read()
            with Image.open(io.BytesIO(content)) as image:
                return crop_320(image, box)
        except HTTPError as exc:
            if exc.code in (403, 404):
                return None
            error = exc
        except UnidentifiedImageError:
            return None
        except (URLError, OSError) as exc:
            error = exc
    print(f"Skipped {image_id} after download retries: {error}", flush=True)
    return None


def save_example(output, split, name, candidate, result, sizes):
    image_id, box, metadata = candidate
    image, crop, original_size = result
    relative = Path(split) / name / f"{image_id}.png"
    rgb = from_rgb565(to_rgb565(np.asarray(image, dtype=np.uint16)))
    image.save(output / "320" / relative, compress_level=1)
    for size, downscale in ((64, downscale_64), (128, downscale_128)):
        if size in sizes:
            Image.fromarray(downscale(rgb)).save(output / str(size) / relative, compress_level=1)
    return {
        "split": split,
        "class": name,
        "class_id": CLASSES.index(name),
        "image_id": image_id,
        "relative_path": relative.as_posix(),
        "source_size": original_size,
        "crop_xyxy": crop,
        "bbox_xyxy_normalized": box,
        "hosted_image": f"{IMAGE_HOST}/{split}/{image_id}.jpg",
        **metadata,
    }


def copy_base_dataset(base, output, sizes):
    rows = [json.loads(line) for line in (base / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        relative = row["relative_path"]
        for size in sizes:
            shutil.copyfile(base / str(size) / relative, output / str(size) / relative)
    return rows


def order_candidates(candidates, prioritize_harder):
    if not prioritize_harder:
        return candidates
    # Reserve roughly one in four candidate slots for occluded, truncated, or
    # smaller animals. Each group has already been shuffled with the same seed.
    hard, regular = [], []
    for candidate in candidates:
        _, (x0, y0, x1, y1), metadata = candidate
        difficult = metadata["occluded"] or metadata["truncated"] or (x1 - x0) * (y1 - y0) < 0.12
        (hard if difficult else regular).append(candidate)
    ordered = []
    for i, candidate in enumerate(hard):
        offset = 3 * i
        ordered.extend(regular[offset:offset + 3])
        ordered.append(candidate)
    ordered.extend(regular[3 * len(hard):])
    return ordered


def build(annotations, output, limits, workers, base=None, sizes=SIZES, coco_archive=None):
    with (annotations / "classes.csv").open(encoding="utf-8-sig", newline="") as source:
        classes = {key: label.lower() for key, label in csv.reader(source) if label.lower() in CLASSES}
    if set(classes.values()) != set(CLASSES):
        raise ValueError("All four Open Images class names must be present")
    for size in sizes:
        for split in SPLITS:
            for name in CLASSES:
                (output / str(size) / split / name).mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    seen_ids, seen_hashes, seen_originals, seen_flickr = set(), set(), set(), set()
    counts = Counter()
    manifest_path = output / "manifest.jsonl"
    if manifest_path.exists():
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    else:
        rows = []
        if base:
            print("Copying original training images and both holdout splits", flush=True)
            rows = copy_base_dataset(base, output, sizes)
            manifest_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for row in rows:
        seen_ids.add(row["image_id"])
        if row["OriginalMD5"]:
            seen_originals.add(row["OriginalMD5"])
        photo_id = flickr_id(row["OriginalLandingURL"])
        if photo_id:
            seen_flickr.add(photo_id)
        with Image.open(output / "320" / row["relative_path"]) as image:
            seen_hashes.add(hashlib.sha256(image.tobytes()).digest())
        counts[row["split"], row["class"]] += 1
    if coco_archive:
        print("Reading COCO 2017 training annotations", flush=True)
        coco = coco_train_candidates(coco_archive)
    else:
        coco = {}
    with ThreadPoolExecutor(max_workers=workers) as pool, manifest_path.open(
        "a", encoding="utf-8", newline="\n"
    ) as manifest:
        for split in ("train",) if base else SPLITS:
            print(f"Reading Open Images {split} annotations", flush=True)
            for name, candidates in open_images_candidates(annotations, split, classes).items():
                rng.shuffle(candidates)
                candidates = [c for c in candidates if c[0] not in seen_ids and c[2]["OriginalMD5"] not in seen_originals]
                candidates = order_candidates(candidates, base is not None and name in ("cat", "dog"))
                if split == "train" and coco:
                    additional = coco[name]
                    rng.shuffle(additional)
                    native = [c for c in additional if c[2]["native_320"]]
                    larger = [c for c in additional if not c[2]["native_320"]]
                    print(f"{name}: {len(native)} native COCO candidates, {len(larger):,} larger COCO candidates", flush=True)
                    # Alternate between both sources where available.
                    combined = [c for pair in zip(larger, candidates) for c in pair]
                    shared = min(len(larger), len(candidates))
                    candidates = native + combined + larger[shared:] + candidates[shared:]
                key = (split, name)
                target = limits[split]
                print(f"{split:10} {name:5} {counts[key]:4}/{target}, {len(candidates):,} available candidates", flush=True)
                next_update = counts[key] + 250
                for offset in range(0, len(candidates), workers):
                    if counts[key] >= target:
                        break
                    batch = [c for c in candidates[offset:offset + workers]
                             if c[0] not in seen_ids and flickr_id(c[2]["OriginalLandingURL"]) not in seen_flickr]
                    results = pool.map(lambda candidate: fetch_crop(split, candidate), batch)
                    for candidate, result in zip(batch, results):
                        if counts[key] >= target or result is None:
                            continue
                        image_id, _, metadata = candidate
                        original = metadata["OriginalMD5"]
                        photo_id = flickr_id(metadata["OriginalLandingURL"])
                        image, crop, original_size = result
                        rotation = ROTATIONS.get(metadata["rotation_ccw"])
                        if rotation is not None:
                            image = image.transpose(rotation)
                        digest = hashlib.sha256(image.tobytes()).digest()
                        if image_id in seen_ids or digest in seen_hashes or original in seen_originals or photo_id in seen_flickr:
                            continue
                        seen_ids.add(image_id)
                        seen_hashes.add(digest)
                        if original:
                            seen_originals.add(original)
                        if photo_id:
                            seen_flickr.add(photo_id)
                        example = save_example(output, split, name, candidate, (image, crop, original_size), sizes)
                        manifest.write(json.dumps(example) + "\n")
                        counts[key] += 1
                        if counts[key] >= next_update:
                            print(f"{split:10} {name:5} {counts[key]:4}/{target}", flush=True)
                            next_update += 250
                    manifest.flush()
                print(f"{split:10} {name:5} {counts[key]:4}/{target}", flush=True)
    summary = {
        "classes": CLASSES,
        "source": "Open Images V7 bounding boxes and official image splits",
        "upload_depth": "RGB565",
        "resolutions": list(sizes),
        "counts": {split: {name: counts[split, name] for name in CLASSES} for split in SPLITS},
    }
    if base:
        summary["expanded_from"] = str(base)
    if coco_archive:
        summary["source"] += " and COCO 2017 training bounding boxes"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if any(counts[split, name] == 0 for split in SPLITS for name in CLASSES):
        raise RuntimeError("At least one split is missing a class. See summary.json.")
    if base and any(counts["train", name] < limits["train"] for name in CLASSES):
        raise RuntimeError("At least one class fell short of the expanded training target. See summary.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--extend-from", type=Path, help="Copy an existing dataset, then add training photos only")
    parser.add_argument("--only-128", action="store_true", help="Save 320px crops and 128px model inputs only")
    parser.add_argument("--coco-archive", type=Path, help="Use COCO 2017 training photos alongside Open Images")
    parser.add_argument("--resume", action="store_true", help="Continue from the output manifest")
    for split, count in SPLITS.items():
        parser.add_argument(f"--{split}-per-class", type=int, default=count)
    args = parser.parse_args()
    limits = {split: getattr(args, f"{split}_per_class") for split in SPLITS}
    if args.workers < 1 or min(limits.values()) < 1:
        parser.error("worker count and per-class limits must be positive")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("choose an empty output directory")
    if args.resume and not (args.output / "manifest.jsonl").is_file():
        parser.error("--resume requires an existing output manifest")
    if args.extend_from is not None and args.output.resolve() == args.extend_from.resolve():
        parser.error("--extend-from and --output must be different")
    if args.coco_archive and args.extend_from is None:
        parser.error("--coco-archive requires --extend-from")
    sizes = (320, 128) if args.only_128 else SIZES
    build(args.annotations, args.output, limits, args.workers, args.extend_from, sizes, args.coco_archive)


if __name__ == "__main__":
    main()
