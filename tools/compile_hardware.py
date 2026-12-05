"""Compile the pinned graph into a fixed-profile RTL ROM and xsim fixtures.

Run from the submodule: python tools/compile_hardware.py [--image photo.jpg ...]
Configuration and immutable constants are compiled into the bitstream.
"""
import argparse
import hashlib
import json
import math
import zlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'models/mobilenet025-animals128-seed7/integer'


def multiplier(scale):
    fraction, shift = math.frexp(float(scale))
    q = int(math.floor(fraction * (1 << 31) + .5))
    if q == 1 << 31:
        q //= 2
        shift += 1
    assert -31 <= shift <= 0, (scale, shift)
    return q, shift


def requantize(x, q, shift):
    # TensorFlow 2.20.0 wheel's single-rounding integer kernel.
    total_shift = 31-shift
    return (int(x)*int(q)+(1 << (total_shift-1))) >> total_shift


LANES = 16  # output channels per RTL MAC group (rtl/cnn_core.sv)


def lane_layout(raw, regions):
    """Interleave CONV_2D / FC weights for the LANES-wide MAC array.

    TFLite stores them [out_channel][kernel position][in_channel].  The RTL
    reads 128 bits of ROM per MAC cycle holding the weights of LANES
    consecutive output channels for the same (kernel position, in_channel),
    so each group of LANES output channels becomes [position][in][lane]:

        new[wbase + g*per*LANES + j*LANES + l] = old[wbase + (g*LANES + l)*per + j]

    A layer with fewer than LANES output channels (the first CONV_2D's 8, the
    4-class FC) uses lanes = oc: 8 or 4 bytes per input channel.
    The block keeps its size and offset, so biases and depthwise weights
    (already [position][channel]) are untouched.  The ROM therefore no longer
    equals constants.bin byte for byte; host readback sees this layout.
    """
    rom = bytearray(raw)
    for wbase, oc, per in regions:
        lanes = min(LANES, oc)
        block = np.frombuffer(raw, dtype=np.uint8, count=oc * per, offset=wbase)
        block = block.reshape(oc // lanes, lanes, per).transpose(0, 2, 1)
        rom[wbase:wbase + oc * per] = block.tobytes()
    return bytes(rom)


def mem(path, values, bits=8):
    path.write_text(''.join(f'{int(v) & ((1 << bits)-1):0{bits//4}x}\n'
                            for v in np.asarray(values).reshape(-1)), encoding='ascii', newline='\n')


def compile_profile():
    m = json.loads((BUNDLE / 'manifest.json').read_text())
    raw = (BUNDLE / 'constants.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == m['constants_sha256']
    assert hashlib.sha256((BUNDLE / 'model.tflite').read_bytes()).hexdigest() == m['model_sha256']
    assert m['input_shape'] == [1, 128, 128, 3] and len(m['operators']) == 30
    assert m['constant_bytes'] == len(raw) == 219592
    assert m['classes'] == ['bird','cat','dog','horse']
    assert m['macs_per_image'] == 13315072
    assert len(m['input_pixel_lut']) == 256 and all(0 <= v <= 255 for v in m['input_pixel_lut'])
    t = {v['index']: v for v in m['tensors']}
    dest = ROOT / 'rtl/generated'
    dest.mkdir(parents=True, exist_ok=True)
    fields = 'kind,src_bank,dst_bank,ih,iw,ic,oh,ow,oc,kh,kw,stride,pady,padx,iz,oz,wbase,bbase,qbase,clo,chi,lgiw,lgic,lgow,lgoc'
    cases = []
    qparams = []
    biases = []         # int32 bias per output channel, same index as qparams
    descriptors = []
    lane_regions = []   # (offset, oc, bytes per output channel) of CONV_2D / FC weights
    for n, op in enumerate(m['operators']):
        expected_kind = 'QUANTIZE' if n==0 else 'MEAN' if n==28 else 'FULLY_CONNECTED' if n==29 else 'DEPTHWISE_CONV_2D' if n%2==0 else 'CONV_2D'
        assert op['kind'] == expected_kind
        if n: assert op['inputs'][0] == m['operators'][n-1]['outputs'][0]
        inp, out = t[op['inputs'][0]], t[op['outputs'][0]]
        kind = {'QUANTIZE': 0, 'CONV_2D': 1, 'DEPTHWISE_CONV_2D': 2,
                'MEAN': 3, 'FULLY_CONNECTED': 4}[op['kind']]
        ish, osh = inp['shape'], out['shape']
        ih, iw, ic = ish[1:] if len(ish) == 4 else (1, 1, ish[-1])
        oh, ow, oc = osh[1:] if len(osh) == 4 else (1, 1, osh[-1])
        src = 0 if n <= 1 else (1 if n % 2 == 0 else 2)
        dst = 0 if n == 0 else (1 if n % 2 else 2)
        assert oh * ow * oc <= [49152, 65536, 32768][dst]
        kh = kw = stride = 1
        wb = bb = 0
        qb = len(qparams)
        iz, oz = inp['zero_points'][0], out['zero_points'][0]
        lo, hi = -128, 127
        if kind in (1, 2, 4):
            w, b = (t[i] for i in op['inputs'][1:])
            assert all(z == 0 for z in w['zero_points'])
            if kind != 4:
                kh, kw = w['shape'][1:3]
                stride = op['StrideH']
                assert stride == op['StrideW'] and op['DilationHFactor'] == op['DilationWFactor'] == 1
                assert kind != 2 or op['DepthMultiplier'] == 1
            wb, bb = w['constant_offset'], b['constant_offset']
            weights = np.frombuffer(raw, dtype=np.int8, count=w['constant_bytes'], offset=wb)
            weights = weights.reshape(-1, oc).T if kind == 2 else weights.reshape(oc, -1)
            # The RTL computes LANES consecutive output channels at once and
            # reads their weights as 128 bits from an 8-byte aligned address
            # (8 channels: the first CONV_2D and DEPTHWISE; the FC's 4: half of 64).
            assert (oc % LANES == 0 or (kind in (1, 2) and oc == 8) or (kind == 4 and oc == 4)) \
                and wb % 8 == 0, (n, oc, wb)
            if kind in (1, 4):
                lane_regions.append((wb, oc, w['constant_bytes'] // oc))
            bias = np.frombuffer(raw, dtype='<i4', count=oc, offset=bb).astype(np.int64)
            bound = np.abs(bias) + np.abs(weights.astype(np.int64)).sum(axis=1) * max(abs(-128-iz), abs(127-iz))
            assert np.all(bound <= 2147483647), 'int32 partial sum could overflow'
            for c in range(oc):
                q, s = multiplier(inp['scales'][0] * w['scales'][c] / out['scales'][0])
                qparams.append(((s & 255) << 32) | q)
                biases.append(int(bias[c]))
            if op['fused_activation'] == 'RELU6':
                lo = max(-128, oz)
                hi = min(127, int(math.floor(6 / out['scales'][0] + .5)) + oz)
            else:
                assert op['fused_activation'] == 'NONE'
        elif kind == 3:
            assert (ih, iw) == (4, 4) and inp['scales'] == out['scales'] and iz == oz == -128
        else:
            assert inp['scales'] == out['scales'] and iz - oz == 128
        py = max(0, (oh-1)*stride+kh-ih)//2 if kind in (1, 2) else 0
        px = max(0, (ow-1)*stride+kw-iw)//2 if kind in (1, 2) else 0
        assert all(v & (v-1)==0 for v in (iw,ic,ow,oc)) or n in (0,1)
        vals = [kind, src, dst, ih, iw, ic, oh, ow, oc, kh, kw, stride, py, px, iz, oz, wb, bb, qb, lo, hi,
                iw.bit_length()-1,ic.bit_length()-1,ow.bit_length()-1,oc.bit_length()-1]
        descriptors.append(dict(zip(fields.split(','), vals)))
        cases.append(f"{n}: begin " + ' '.join(f'{k} <= {v};' for k, v in zip(fields.split(','), vals)) + ' end')
    (dest / 'cnn_profile.vh').write_text('case (layer)\n' + '\n'.join(cases) + '\ndefault: kind <= 7;\nendcase\n', newline='\n')
    assert len(qparams) == len(biases) == 2740
    mem(dest / 'qparams.mem', qparams, 40)
    # Biases are added in the requantizer from this LUT ROM (indexed like
    # qparams), so the MAC lanes never stop to fetch them.  MEAN has none.
    mem(dest / 'biases.mem', biases, 32)
    raw = lane_layout(raw, lane_regions)
    mem(dest / 'weights.mem', np.frombuffer(raw,dtype='<u4'), 32)
    # Explicit 4 KiB banks keep synthesis from rounding the whole payload up
    # to a 256 KiB bank.  Simple dual port: 512 x 64-bit reads with the output
    # register (DO_REG) on.  The 64-bit words alternate between two sets of
    # banks, E (even word index) and O (odd), so any two consecutive words
    # (one 128-bit read) come from one E and one O bank in the same clock.
    # The engine and host readback share the read port.
    words64 = [raw[i:i+8].ljust(8, b'\0') for i in range(0, len(raw), 8)]
    banks=[]
    for half, sel, adr in (('e', 0, 'ea'), ('o', 1, 'oa')):
      data = b''.join(words64[sel::2])
      for bank in range((len(data)+4095)//4096):
        block=data[bank*4096:(bank+1)*4096].ljust(4096,b'\0')
        init=',\n'.join(f"    .INIT_{i:02X}(256'h{block[i*32:(i+1)*32][::-1].hex()})" for i in range(128))
        banks.append(f'''RAMB36E1 #(
    .RAM_MODE("SDP"),.SIM_DEVICE("7SERIES"),
    .READ_WIDTH_A(72),.WRITE_WIDTH_B(72),
    .DOA_REG(1),.DOB_REG(1),
{init}
) bank_{half}{bank} (
    .CLKARDCLK(clk),.CLKBWRCLK(clk),
    .ADDRARDADDR({{1'b0,{adr}[8:0],6'b0}}),
    .ADDRBWRADDR(16'b0),
    .ENARDEN({adr}[13:9]==5'd{bank}),
    .ENBWREN(1'b0),
    .DOADO({half}words[{bank}][31:0]),.DOBDO({half}words[{bank}][63:32]),
    .DOPADOP(),.DOPBDOP(),.DIADI(32'b0),.DIBDI(32'b0),.DIPADIP(4'b0),.DIPBDIP(4'b0),
    .WEA(4'b0),.WEBWE(8'b0),.REGCEAREGCE(1'b1),.REGCEB(1'b1),
    .RSTRAMARSTRAM(1'b0),.RSTRAMB(1'b0),.RSTREGARSTREG(1'b0),.RSTREGB(1'b0),
    .CASCADEINA(1'b0),.CASCADEINB(1'b0),.CASCADEOUTA(),.CASCADEOUTB(),
    .INJECTDBITERR(1'b0),.INJECTSBITERR(1'b0),.DBITERR(),.SBITERR(),.ECCPARITY(),.RDADDRECC()
);''')
    assert len(banks) == 54, len(banks)   # rtl/cnn_weights.sv: 27 E + 27 O banks
    (dest/'cnn_weight_banks.vh').write_text('\n'.join(banks)+'\n', newline='\n')
    # Simulation: start of each operator's output in the flat tensor stream
    # (golden_N.mem), so the testbench can check stores by address.
    bases, total = [], 0
    for d in descriptors:
        bases.append(total)
        total += d['oh'] * d['ow'] * d['oc']
    (dest/'cnn_tensors.vh').write_text(
        f"localparam integer TENSOR_BYTES = {total};\n"
        "localparam integer TENSOR_BASE [0:29] = '{" + ','.join(map(str, bases)) + "};\n", newline='\n')
    mem(dest / 'pixels.mem', np.asarray(m['input_pixel_lut'], dtype=np.int32)-128)
    (dest / 'profile.json').write_text(json.dumps(dict(model_sha256=m['model_sha256'], descriptors=descriptors,
        qparam_count=len(qparams), configuration='fixed ROM; rebuild bitstream to change profile'), indent=2)+'\n', newline='\n')
    return m, descriptors


def fixtures(m, images, cifar_test=None):
    import sys
    sys.path.insert(0, str(ROOT / 'software'))
    from animal_cnn.mobilenet_export import interpreter, pixel_lut
    from PIL import Image, ImageOps
    out = ROOT / 'build/fixtures'
    out.mkdir(parents=True, exist_ok=True)
    samples = [np.load(BUNDLE / 'trace.npz')['raw_rgb']]
    if not images and not cifar_test:
        images = [ROOT / 'sim/images/animals128' / f'{name}.png' for name in m['classes']]
    if cifar_test:
        import pickle
        # Only use the trusted CIFAR-10 Python distribution's test_batch file.
        with open(cifar_test, 'rb') as f:
            dataset = pickle.load(f, encoding='bytes')
        rgb = dataset[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
        labels = np.asarray(dataset[b'labels'])
        for label in (2,3,5,7):
            index = int(np.where(labels == label)[0][0])
            samples.append(np.asarray(Image.fromarray(rgb[index]).resize(
                (128,128), Image.Resampling.BILINEAR), dtype=np.uint8)[None])
    for filename in images:
        with Image.open(filename) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            if im.size != (128, 128):
                raise ValueError(f"Expected a preprocessed 128x128 CNN input: {filename}")
            samples.append(np.asarray(im, dtype=np.uint8)[None])
    runner = interpreter(BUNDLE / 'model.tflite', preserve=True)
    runner.allocate_tensors()
    inp = runner.get_input_details()[0]
    # Host readback returns the ROM as built (lane_layout), not constants.bin.
    rom_words = [int(v, 16) for v in (ROOT / 'rtl/generated/weights.mem').read_text().split()]
    constants = np.asarray(rom_words, dtype='<u4')
    mem(out / 'constants.mem', constants, 32)
    expected_scores = []
    for n, image in enumerate(samples):
        runner.set_tensor(inp['index'], pixel_lut(inp)[image])
        runner.invoke()
        mem(out / f'image_{n}.mem', np.frombuffer(image.tobytes(), dtype='<u4'), 32)
        flat = []
        for op in m['operators']:
            a = runner.get_tensor(op['outputs'][0])
            flat.extend(a.reshape(-1).tolist())
        mem(out / f'golden_{n}.mem', flat)
        mem(out / f'scores_{n}.mem', flat[-4:])
        expected_scores.append(flat[-4:])
    (out / 'count.txt').write_text(str(len(samples)), newline='\n')
    c_images=[]
    for image in samples:
        flat_image=image.reshape(-1).tolist()
        c_images.append('{\n'+',\n'.join(','.join(str(v) for v in flat_image[i:i+32]) for i in range(0,len(flat_image),32))+'\n}')
    (out/'cnn_test_images.h').write_text('#ifndef CNN_TEST_IMAGES_H\n#define CNN_TEST_IMAGES_H\n'
        +f'#define CNN_TEST_IMAGE_COUNT {len(samples)}U\n'
        +f'#define CNN_TEST_MODEL_CRC32 0x{zlib.crc32(constants.tobytes()[:219592]):08x}U\n'
        +'static const signed char cnn_test_scores[CNN_TEST_IMAGE_COUNT][4] = {\n'
        +',\n'.join('{'+','.join(str(v) for v in scores)+'}' for scores in expected_scores)+'\n};\n'
        +'static const unsigned char cnn_test_images[CNN_TEST_IMAGE_COUNT][49152] = {\n'
        +',\n'.join(c_images)+'\n};\n#endif\n', newline='\n')
    (out / 'metadata.json').write_text(json.dumps(dict(model_sha256=m['model_sha256'],
        raw_rgb_sha256=[hashlib.sha256(s.tobytes()).hexdigest() for s in samples],
        tensor_bytes=len(flat),tensorflow='2.20.0', delegates=False), indent=2)+'\n', newline='\n')
    print(f'Compiled 30 operators; generated {len(samples)} image fixtures at {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--image', action='append', default=[])
    p.add_argument('--cifar-test', help='Trusted CIFAR-10 test_batch file; selects one image per deployed class')
    p.add_argument('--rom-only', action='store_true',
                   help='Regenerate rtl/generated only (no TensorFlow needed); skip the image fixtures')
    args = p.parse_args()
    manifest, _ = compile_profile()
    if not args.rom_only:
        fixtures(manifest, args.image, args.cifar_test)
