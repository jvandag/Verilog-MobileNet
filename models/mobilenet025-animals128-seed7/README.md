# MobileNetV1-0.25, 128×128, seed 7

This is the int8 export of the fine-tuned seed 7 checkpoint from the pruned
animal-photo dataset. It used 19,000 training and 400 validation images and
scored 746/800 (93.25%) on the held-out test split. The dataset uses RGB565
channel expansion followed by the integer 320×320 to 128×128 area filter.
The class order is bird, cat, dog, horse.

`integer/model.tflite` is the software reference. Its SHA-256 is
`9a1128ab01852c3c3fc716d23b441667ce6c7a97d10d67fb384bd139c2caf490`.
From the submodule root, use `python tools/compile_hardware.py` to regenerate
the hardware ROM and TFLite fixtures, or add `--rom-only` to skip fixtures.

The trace retains one calibration input. The simulator also uses four
test inputs under `sim/images/animals128/`. These Open Images photos were
cropped, resized and processed through the RGB565 path.

| Fixture | Source | License |
| --- | --- | --- |
| Calibration trace | [D60_8051-2 b less vignette by Noel Pennington](https://www.flickr.com/photos/noelpenn/14310490913) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| Bird | [Slaty-backed Gull, Republic Landfill, Bay Co., MI, December 15, 2011 by Caleb Putnam](https://www.flickr.com/photos/27846187@N07/6517787561) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| Cat | [Cat Seeks Forbidden Knowledge by Elizabeth](https://www.flickr.com/photos/table4five/138805025) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| Dog | [Rufo by minimia*](https://www.flickr.com/photos/minimiapics/5589760101) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| Horse | [IMG_0057 by skeddy in NYC](https://www.flickr.com/photos/scottkeddy/536643341) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
