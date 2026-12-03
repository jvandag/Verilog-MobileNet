"""Screen additions to the 16,000-photo MobileNet training set using fixed validation photos."""

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from train_animal_photo_models import (
    DEFAULT_CLASSES, configure_phase, export_model, fit_model, float_evaluate, load_split, make_dataset, sample, tensorflow,
    write_json,
)


SEED = 42
TRIALS = 16
GROUPS = 8
GROUP_SIZE = 250


def manifest(path):
    return [json.loads(line) for line in (path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]


def source_and_framing(row):
    x0, y0, x1, y1 = row["bbox_xyxy_normalized"]
    w, h = row["source_size"]
    x_min, _, x_max, _ = row["crop_xyxy"]
    subject_fraction = max((x1 - x0) * w, (y1 - y0) * h) / (x_max - x_min)
    return row.get("data_source", "Open Images V7"), subject_fraction


def trial_design():
    """Each group appears six times and each within-class pair appears once or twice."""
    base = np.array([[(x + i) % GROUPS for x in triple]
                     for triple in ((0, 1, 3), (0, 1, 4)) for i in range(GROUPS)])
    incidence = np.eye(GROUPS, dtype=int)[base].sum(axis=1)
    rng = np.random.default_rng(SEED)
    design, preceding = [], []
    for _ in DEFAULT_CLASSES:
        permutations = [rng.permutation(TRIALS) for _ in range(500)]

        def confounding(permutation):
            cross = np.concatenate(preceding, axis=1).T @ incidence[permutation]
            return np.square(cross - 2.25).sum()

        order = min(permutations, key=confounding) if preceding else permutations[0]
        preceding.append(incidence[order])
        design.append(base[order])
    return np.stack(design, axis=1)


def prepare(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    base, larger = manifest(args.base), manifest(args.larger)
    base_ids = {row["image_id"] for row in base}
    larger_by_id = {row["image_id"]: row for row in larger}
    if len(larger_by_id) != len(larger) or any(larger_by_id.get(row["image_id"]) != row for row in base):
        raise ValueError("The larger dataset must include the full base manifest")
    extra = [row for row in larger if row["image_id"] not in base_ids]
    if len(extra) != 8000 or any(row["split"] != "train" for row in extra):
        raise ValueError("Expected exactly 8,000 new training photos")

    cohorts = {}
    for label in DEFAULT_CLASSES:
        rows = sorted((row for row in extra if row["class"] == label),
                      key=lambda row: (*source_and_framing(row), row["image_id"]))
        if len(rows) != GROUPS * GROUP_SIZE:
            raise ValueError(f"Expected {GROUPS * GROUP_SIZE} new photos for {label}")
        cohorts[label] = []
        for index in range(GROUPS):
            group = rows[index * GROUP_SIZE:(index + 1) * GROUP_SIZE]
            sizes = [source_and_framing(row)[1] for row in group]
            cohorts[label].append({
                "group": index + 1, "source_counts": dict(Counter(source_and_framing(row)[0] for row in group)),
                "subject_fraction_range": [min(sizes), max(sizes)], "ids": [row["image_id"] for row in group],
            })
    design = trial_design()
    trials = [{label: sorted((trial[i] + 1).tolist()) for i, label in enumerate(DEFAULT_CLASSES)} for trial in design]
    write_json(out / "groups.json", cohorts)
    write_json(out / "trials.json", trials)
    with (out / "trial-plan.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", *DEFAULT_CLASSES])
        for index, trial in enumerate(trials, start=1):
            writer.writerow([index, *(" ".join(map(str, trial[label])) for label in DEFAULT_CLASSES)])
    for label in DEFAULT_CLASSES:
        exposure = Counter(group for trial in trials for group in trial[label])
        pairs = Counter(pair for trial in trials for pair in combinations(trial[label], 2))
        assert set(exposure.values()) == {6} and len(pairs) == 28 and set(pairs.values()) == {1, 2}
    print("Built 32 groups of 250 photos and 16 balanced trials", flush=True)

    train_x, train_y, train_ids = load_split(args.larger, 128, "train")
    val_x, val_y, _ = load_split(args.base, 128, "validation")
    np.savez(out / "screening-inputs.npz", train_x=train_x, train_y=train_y, train_ids=train_ids,
             base_indices=np.flatnonzero([image_id in base_ids for image_id in train_ids]),
             val_x=val_x, val_y=val_y)
    print("Packed the 24,000 training and 400 validation images for the GPU run", flush=True)


def run_screen(args):
    out = args.output
    cohorts = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    trials = json.loads((out / "trials.json").read_text(encoding="utf-8"))
    confirm_dir = out / f"confirmation-seed-{args.seed}"
    if args.confirm:
        confirm_dir.mkdir(parents=True, exist_ok=True)
    result_path = (confirm_dir / "confirmation.json") if args.confirm else (out / "screen-results.json")
    results = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    os.environ.setdefault("KERAS_HOME", str((out / "keras-cache").resolve()))
    tf = tensorflow(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not devices:
        raise RuntimeError("TensorFlow did not find a GPU")
    for gpu in devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("Screening on", tf.config.experimental.get_device_details(devices[0]).get("device_name", devices[0].name)
          if devices else "CPU", flush=True)
    with np.load(out / "screening-inputs.npz", allow_pickle=False) as archive:
        train_x, train_y, train_ids = (archive[key] for key in ("train_x", "train_y", "train_ids"))
        val_x, val_y, core = (archive[key] for key in ("val_x", "val_y", "base_indices"))
    lookup = {image_id: i for i, image_id in enumerate(train_ids)}
    group_indices = {label: [[lookup[image_id] for image_id in group["ids"]] for group in records]
                     for label, records in cohorts.items()}
    extra_per_class = 3 * GROUP_SIZE
    rng = np.random.default_rng(args.seed)
    replay = np.concatenate([rng.choice(core[train_y[core] == i], extra_per_class, replace=False)
                             for i in range(len(DEFAULT_CLASSES))])
    model = tf.keras.models.load_model(args.checkpoint, compile=False)
    configure_phase(model, True)
    optimizer = tf.keras.optimizers.Adam(0.00003)
    model.compile(optimizer=optimizer, loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    optimizer.build(model.trainable_variables)
    original_weights = model.get_weights()
    original_optimizer = [var.numpy().copy() for var in optimizer.variables]
    if "checkpoint" not in results:
        results["checkpoint"] = float_evaluate(model, val_x, val_y, DEFAULT_CLASSES)
        write_json(result_path, results)
    def selected_indices(trial):
        return np.concatenate([group_indices[label][group - 1]
                               for label in DEFAULT_CLASSES for group in trial[label]])

    ordered = [("control", replay)]
    if args.confirm:
        selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))["kept_groups"]
        ordered.append(("pruned", selected_indices(selection)))
        calibration_indices, _ = sample(core, train_y[core], 256, SEED + 1)
    else:
        ordered.extend((f"trial-{n:02}", selected_indices(trial)) for n, trial in enumerate(trials, start=1))
    for name, additions in ordered:
        if name in results:
            continue
        print(f"{name}: {len(core) + len(additions):,} images, {args.epochs} epochs", flush=True)
        model.set_weights(original_weights)
        for variable, desired in zip(optimizer.variables, original_optimizer, strict=True):
            variable.assign(desired)
        indices = np.concatenate([core, additions])
        data = make_dataset(tf, train_x[indices], train_y[indices], args.seed, training=True)
        if args.confirm:
            run = confirm_dir / name / "128"
            validation = make_dataset(tf, val_x, val_y, args.seed)
            fit = fit_model(model, data, validation, run / "finetune", epochs=args.epochs,
                            monitor="val_accuracy", patience=args.patience, lr_patience=3, min_delta=0.001)
            if fit["stop_reason"] == "cancelled":
                raise RuntimeError("Confirmation stopped before completing training")
        else:
            model.fit(data, epochs=args.epochs, verbose=2)
        score = float_evaluate(model, val_x, val_y, DEFAULT_CLASSES)
        if args.confirm:
            model.save(run / "model.keras")
            export_model(model, train_x[calibration_indices], DEFAULT_CLASSES, run / "integer")
            score.update({"seed": args.seed, "epochs_run": len(fit["history"]["val_accuracy"]),
                          "best_epoch": fit["best_epoch"], "stop_reason": fit["stop_reason"],
                          "checkpoint": str(args.checkpoint), "batch_updates": fit["training_batches_completed"]})
        results[name] = score
        write_json(result_path, results)
        print(f"{name} validation accuracy: {results[name]['float_accuracy']:.2%}", flush=True)


def select(args):
    out = args.output
    if args.pruned.exists() and any(args.pruned.iterdir()):
        raise ValueError("Choose an empty directory for the pruned dataset")
    cohorts = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    trials = json.loads((out / "trials.json").read_text(encoding="utf-8"))
    results = json.loads((out / "screen-results.json").read_text(encoding="utf-8"))
    trial_results = [results[f"trial-{i:02}"] for i in range(1, TRIALS + 1)]
    overall = np.array([r["float_accuracy"] for r in trial_results])
    selected, scores = {}, []
    for i, label in enumerate(DEFAULT_CLASSES):
        recalls = np.array([r["float_confusion_matrix"][i][i] / sum(r["float_confusion_matrix"][i])
                            for r in trial_results])
        estimates = []
        for group in cohorts[label]:
            number = group["group"]
            included = np.array([number in trial[label] for trial in trials])
            estimates.append({"class": label, "group": number, "trials_included": int(included.sum()),
                              "recall_when_included": float(recalls[included].mean()),
                              "recall_when_omitted": float(recalls[~included].mean()),
                              "recall_effect_pp": float(100 * (recalls[included].mean() - recalls[~included].mean())),
                              "overall_effect_pp": float(100 * (overall[included].mean() - overall[~included].mean())),
                              "sources": group["source_counts"]})
        ranked = sorted(estimates, key=lambda row: (row["recall_effect_pp"], row["overall_effect_pp"]), reverse=True)
        selected[label] = sorted(row["group"] for row in ranked[:3])
        for row in estimates:
            row["kept"] = row["group"] in selected[label]
        scores.extend(estimates)
    write_json(out / "selection.json", {"kept_groups": selected, "scores": scores})
    with (out / "group-scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    retained = {image_id for label, groups in selected.items()
                for group in groups for image_id in cohorts[label][group - 1]["ids"]}
    base = manifest(args.base)
    additions = [row for row in manifest(args.larger) if row["image_id"] in retained]
    if len(additions) != 3000:
        raise ValueError("Expected 3,000 retained training photos")
    for row in base + additions:
        for size in (320, 128):
            source = args.larger / str(size) / row["relative_path"]
            destination = args.pruned / str(size) / row["relative_path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    with (args.pruned / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in base + additions:
            file.write(json.dumps(row) + "\n")
    counts = Counter((row["split"], row["class"]) for row in base + additions)
    write_json(args.pruned / "summary.json", {"resolutions": [320, 128], "kept_groups": selected,
                                           "counts": {split: {label: counts[split, label] for label in DEFAULT_CLASSES}
                                                      for split in ("train", "validation", "test")}})
    print("Selected groups:", selected, flush=True)
    print("Built the pruned 19,000-photo training set", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_parser = commands.add_parser("prepare")
    select_parser = commands.add_parser("select")
    for subparser in (prepare_parser, select_parser):
        subparser.add_argument("--base", type=Path, required=True)
        subparser.add_argument("--larger", type=Path, required=True)
    select_parser.add_argument("--pruned", type=Path, required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--checkpoint", type=Path, required=True)
    run_parser.add_argument("--epochs", type=int, default=2)
    run_parser.add_argument("--patience", type=int, default=12)
    run_parser.add_argument("--seed", type=int, default=SEED)
    run_parser.add_argument("--threads", type=int, default=8)
    run_parser.add_argument("--require-gpu", action="store_true")
    run_parser.add_argument("--confirm", action="store_true", help="Train and export the selected subset and matched control")
    args = parser.parse_args()
    if args.action == "run" and args.confirm and args.epochs <= args.patience:
        parser.error("Set confirmation --epochs above --patience so it can reach a plateau")
    {"prepare": prepare, "run": run_screen, "select": select}[args.action](args)


if __name__ == "__main__":
    main()
