"""Build xsim fixtures for sim/tb_wb_cnn.sv without TensorFlow.

compile_hardware.py makes fixtures by running the TFLite interpreter.  This
script makes the same five frames from data already in the repository:

  frame 0      the bundled trace image; its golden is every TFLite tensor in
               models/.../integer/trace.npz (all 30 operator outputs)
  frames 1-4   sim/images/{bird,cat,dog,horse}.png, PIL-bilinear 64x64; their
               per-layer goldens are recorded from a reference RTL run
               (run.ps1 -Record), and their final scores are checked against
               the TFLite scores below while recording

Outputs in build/fixtures/: constants.mem (the ROM image the RTL is built
with), image_N.mem, golden_0.mem, scores_N.mem (TFLite scores), count.txt.

Usage (from the submodule):  py -3 -I tools/make_sim_fixtures.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'models/mobilenet025-cifar4/integer'
OUT = ROOT / 'build/fixtures'
CLASSES = ['bird', 'cat', 'dog', 'horse']

# raw RGB SHA-256 and TFLite int8 scores of the five fixtures (the values the
# board test sw/apps/cnn_test_images.h is checked against).
SHA256 = [
    '1bd30ef3be5b9a135d9f9e02caf21ad519920737dfa36d9f4207a0c25a2141eb',
    '519d966f8ed0b74a43f40050bf5957b41e0e5699557e63926a802b5a8924f23f',
    '1500c885c8ae5a31fe24a79f74a9c005d15c93b32385bee56e3bd277324c8f8f',
    'cfe7fadc986f6a177d7197c48cf808dddf32af837451bf281bf66da68545b26a',
    '3a255b7ed23d6cdc1e6e0a149656d74c9735e8c0731da4967a3209fbae3af0bc',
]
SCORES = [[-35, -42, -46, -19], [46, -1, -11, -20], [-67, 27, 10, -75],
          [-72, -10, -8, -36], [-71, -58, -35, 15]]


def hexmem(path, values, digits):
    mask = (1 << (4 * digits)) - 1
    path.write_text(''.join(f'{int(v) & mask:0{digits}x}\n' for v in values), encoding='ascii')


def main():
    trace = np.load(BUNDLE / 'trace.npz')
    samples = [trace['raw_rgb']]
    for name in CLASSES:
        with Image.open(ROOT / 'sim/images' / f'{name}.png') as im:
            samples.append(np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize(
                (64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)[None])
    for n, s in enumerate(samples):
        if hashlib.sha256(s.tobytes()).hexdigest() != SHA256[n]:
            sys.exit(f'frame {n}: image hash mismatch (Pillow version?)')

    tensors = [trace[k] for k in sorted((k for k in trace.files if k.startswith('tensor_')),
                                        key=lambda k: int(k.split('_')[1]))]
    assert len(tensors) == 30, len(tensors)
    golden0 = np.concatenate([t.reshape(-1) for t in tensors]).astype(np.int8)
    assert golden0[-4:].tolist() == SCORES[0], golden0[-4:]

    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'rtl/generated/weights.mem', OUT / 'constants.mem')
    for n, s in enumerate(samples):
        hexmem(OUT / f'image_{n}.mem', np.frombuffer(s.tobytes(), dtype='<u4'), 8)
        hexmem(OUT / f'scores_{n}.mem', SCORES[n], 2)
    hexmem(OUT / 'golden_0.mem', golden0, 2)
    (OUT / 'count.txt').write_text(str(len(samples)))
    print(f'{len(samples)} frames in {OUT}; golden_0 has {golden0.size} tensor bytes '
          '(frames 1-4: record with run.ps1 -Record)')


if __name__ == '__main__':
    main()
