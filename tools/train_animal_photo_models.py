"""Train and compare MobileNetV1-0.25 models on the paired animal photo datasets."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


SUBMODULE = Path(__file__).resolve().parents[1]
ROOT = SUBMODULE.parent if (SUBMODULE.parent / "final_project.xpr").is_file() else SUBMODULE
BASELINE = SUBMODULE / "models" / "mobilenet025-cifar4" / "integer" / "model.tflite"
DEFAULT_DATASET = ROOT / "build" / "animal-photo-datasets" / "dataset"
DEFAULT_OUTPUT = ROOT / "build" / "animal-photo-training"
sys.path.insert(0, str(SUBMODULE / "software"))

from animal_cnn import DEFAULT_CLASSES
from animal_cnn.data import sample
from animal_cnn.io import write_json
from animal_cnn.mobilenet import configure_phase, float_evaluate, tensorflow
from animal_cnn.mobilenet_export import export_model, integer_predictions, load_bundle
from animal_cnn.training import fit_model


def load_split(root, size, split):
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    selected = sorted((row for row in rows if row["split"] == split), key=lambda row: row["image_id"])
    images = np.empty((len(selected), size, size, 3), dtype=np.uint8)
    labels = np.empty(len(selected), dtype=np.int64)
    for i, row in enumerate(selected):
        path = root / str(size) / row["relative_path"]
        with Image.open(path) as image:
            if image.size != (size, size) or image.mode != "RGB":
                raise ValueError(f"Expected {size}x{size} RGB at {path}")
            images[i] = np.asarray(image)
        labels[i] = DEFAULT_CLASSES.index(row["class"])
        if (i + 1) % 4000 == 0:
            print(f"Loaded {i + 1:,}/{len(selected):,} {split} images at {size}x{size}", flush=True)
    return images, labels, [row["image_id"] for row in selected]


def make_dataset(tf, images, labels, seed, training=False):
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    data = tf.data.Dataset.from_tensor_slices((images, labels)).with_options(options)
    if training:
        data = data.shuffle(len(images), seed=seed)
    flip = tf.keras.layers.RandomFlip("horizontal", seed=seed)

    def prepare(rgb, label):
        rgb = tf.cast(rgb, tf.float32) / 127.5 - 1.0
        return (flip(rgb, training=True) if training else rgb), label

    return data.batch(64).map(prepare, num_parallel_calls=1).prefetch(1)


def build_model(tf, size, weights):
    base = tf.keras.applications.MobileNet(
        input_shape=(size, size, 3), alpha=0.25, include_top=False, weights=None, pooling="avg"
    )
    base.load_weights(weights)
    logits = tf.keras.layers.Dense(len(DEFAULT_CLASSES), name="logits")(base.output)
    return tf.keras.Model(base.input, logits, name=f"mobilenet025_animals_{size}")


def train(args):
    tf = tensorflow(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpus:
        raise RuntimeError("TensorFlow did not find a GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    device = tf.config.experimental.get_device_details(gpus[0]).get("device_name", gpus[0].name) if gpus else "CPU"
    print(f"TensorFlow {tf.__version__} training on {device}", flush=True)
    out = args.output / str(args.size)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty run directory: {out}")
    weights_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    original = json.loads((BASELINE.parents[1] / "training.json").read_text(encoding="utf-8"))
    if weights_sha256 != original["pretrained_sha256"]:
        raise ValueError("Pretrained weights do not match the original ImageNet checkpoint")
    model = build_model(tf, args.size, args.weights)
    print(f"Loading {args.size}x{args.size} training and validation images from {args.dataset}", flush=True)
    train_x, train_y, _ = load_split(args.dataset, args.size, "train")
    val_x, val_y, _ = load_split(args.dataset, args.size, "validation")
    print(f"Loaded {len(train_x):,} training images and {len(val_x):,} validation images", flush=True)
    validation = make_dataset(tf, val_x, val_y, args.seed)
    phases = {}
    best_weights, best_accuracy, best_phase = None, -1.0, None
    write_json(out / "classes.json", list(DEFAULT_CLASSES))
    for phase, epochs, learning_rate in (("head", 5, 0.001), ("finetune", args.epochs, 0.00003)):
        print(f"Starting {phase} for {args.size}x{args.size}, up to {epochs} epochs", flush=True)
        configure_phase(model, phase == "finetune")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        training = make_dataset(tf, train_x, train_y, args.seed, training=True)
        result = fit_model(model, training, validation, out / phase, epochs=epochs,
                           monitor="val_accuracy", patience=8, lr_patience=3, min_delta=0.001)
        phases[phase] = {key: value for key, value in result.items() if key != "history"}
        accuracy = float_evaluate(model, val_x, val_y, DEFAULT_CLASSES)["float_accuracy"]
        if accuracy >= best_accuracy:
            best_weights, best_accuracy, best_phase = model.get_weights(), accuracy, phase
        if result["stop_reason"] == "cancelled":
            raise RuntimeError("Training stopped before completion")
    model.set_weights(best_weights)
    model.save(out / "model.keras")
    write_json(out / "float_validation.json", float_evaluate(model, val_x, val_y, DEFAULT_CLASSES))
    write_json(out / "training.json", {
        "architecture": "MobileNetV1", "alpha": 0.25, "input_shape": [args.size, args.size, 3],
        "pretrained_sha256": weights_sha256, "seed": args.seed, "dataset": str(args.dataset),
        "train_samples": len(train_x), "validation_samples": len(val_x), "batch_size": 64,
        "selected_phase": best_phase, "phases": phases, "tensorflow": tf.__version__,
        "keras": tf.keras.__version__, "parameters": model.count_params(), "device": device,
    })
    calibration, _ = sample(train_x, train_y, 256, args.seed + 1)
    print(f"Exporting {args.size}x{args.size} model to int8 TFLite", flush=True)
    export_model(model, calibration, DEFAULT_CLASSES, out / "integer")
    print(f"Finished {args.size}x{args.size}, selected {best_phase}, validation {best_accuracy:.2%}", flush=True)


def report(labels, scores):
    predictions = scores.argmax(axis=1)
    n_classes = len(DEFAULT_CLASSES)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return {
        "correct": int(np.sum(labels == predictions)),
        "accuracy": float(np.mean(labels == predictions)),
        "recall_by_class": dict(zip(DEFAULT_CLASSES, (confusion.diagonal() / confusion.sum(axis=1)).tolist())),
        "confusion_matrix": confusion.tolist(),
    }, predictions


def paired_comparison(labels, left, right):
    left_correct, right_correct = left == labels, right == labels
    left_only = int(np.sum(left_correct & ~right_correct))
    right_only = int(np.sum(right_correct & ~left_correct))
    discordant = left_only + right_only
    p_value = min(1.0, 2.0 * sum(math.comb(discordant, k) / 2**discordant
                                  for k in range(min(left_only, right_only) + 1)))
    return {"left_only_correct": left_only, "right_only_correct": right_only, "mcnemar_exact_p": p_value}


def compare(args):
    tensorflow()
    inputs128, labels, ids = load_split(args.dataset, 128, args.split)

    def model_path(run, size):
        return run / str(size) / "integer" / "model.tflite"

    if args.only_128:
        variants = {name: (model_path(Path(run), 128), inputs128) for name, run in args.reference_128}
        if len(variants) != len(args.reference_128) or "current128" in variants:
            raise ValueError("Give each reference model a unique label other than current128")
        pairs = [("current128", name) for name in variants]
        variants["current128"] = (model_path(args.output, 128), inputs128)
    else:
        load_bundle(BASELINE.parent)
        inputs64, labels64, ids64 = load_split(args.dataset, 64, args.split)
        if ids != ids64 or not np.array_equal(labels, labels64):
            raise ValueError("Evaluation images must be paired and have matching labels")
        variants = {"original_cifar64": (BASELINE, inputs64)}
        pairs = []
        current = "open_images"
        if args.previous_output:
            variants["open_images64"] = (model_path(args.previous_output, 64), inputs64)
            variants["open_images128"] = (model_path(args.previous_output, 128), inputs128)
            current = "expanded"
            pairs.extend([("expanded64", "open_images64"), ("expanded128", "open_images128")])
        variants[f"{current}64"] = (model_path(args.output, 64), inputs64)
        variants[f"{current}128"] = (model_path(args.output, 128), inputs128)
        pairs.extend([(f"{current}128", f"{current}64"), (f"{current}64", "original_cifar64"),
                      (f"{current}128", "original_cifar64")])
    metrics, predictions = {}, {}
    for name, (path, inputs) in variants.items():
        scores = integer_predictions(inputs, path)
        metrics[name], predictions[name] = report(labels, scores)
        metrics[name]["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        bundle = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        metrics[name]["macs_per_image"] = bundle["macs_per_image"]
        print(f"{name}: {metrics[name]['correct']}/{len(labels)} = {metrics[name]['accuracy']:.2%}", flush=True)
    comparisons = {
        f"{left}_vs_{right}": paired_comparison(labels, predictions[left], predictions[right])
        for left, right in pairs
    }
    prefix = "" if args.split == "test" else f"{args.split}_"
    write_json(args.output / f"{prefix}comparison.json", {
        "dataset": str(args.dataset), "split": args.split, "images": len(ids), "classes": list(DEFAULT_CLASSES),
        "inference": "full-integer TFLite without default delegates",
        "confusion_matrix_axes": "rows=true, columns=predicted", "models": metrics,
        "paired_comparisons": comparisons,
    })
    with (args.output / f"{prefix}predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "actual", *variants])
        for i, image_id in enumerate(ids):
            writer.writerow([image_id, DEFAULT_CLASSES[labels[i]],
                             *(DEFAULT_CLASSES[values[i]] for values in predictions.values())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--size", type=int, choices=(64, 128), required=True)
    train_parser.add_argument("--weights", type=Path, required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--threads", type=int, default=8)
    train_parser.add_argument("--require-gpu", action="store_true")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--previous-output", type=Path, help="Include both models from an earlier run")
    compare_parser.add_argument("--only-128", action="store_true", help="Evaluate 128px checkpoints only")
    compare_parser.add_argument("--reference-128", action="append", nargs=2, default=[],
                                metavar=("LABEL", "RUN_DIR"), help="Include a named 128px checkpoint")
    compare_parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    if args.command == "compare" and (args.only_128 and args.previous_output or args.reference_128 and not args.only_128):
        parser.error("--reference-128 requires --only-128, which excludes --previous-output")
    os.environ.setdefault("KERAS_HOME", str((args.output / "keras-cache").resolve()))
    if args.command == "train":
        train(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
