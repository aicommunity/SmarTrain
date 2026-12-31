# Third-party notices

## NPU-BOLT photographs and annotations

Learn includes a selection of 76 photographs and their annotations from
[NPU-BOLT, version 3](https://www.kaggle.com/datasets/yartinz/npu-bolt/versions/3)
by Yadian Zhao, Zhenglin Yang and Chao Xu (2022). The publisher lists the dataset
under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
Only the authors' own AUT series is used. Section 2.1 of the
[authors' paper](https://arxiv.org/abs/2205.11191) explains the source identifiers.
The teaching subset excludes web images and CAD renders. Photographs were resized,
re-encoded without EXIF and grouped by capture date. One photograph was cropped to
show background only. Annotations were converted from VOC to YOLO for two classes.
See [the dataset notes](smartrain/courses/assets/learn_real/README.md) for the
selection, original archive fingerprint and verification instructions.

## VirtualComputer

SmartTrain Learn's local editor interactions, process session management, save/conflict flow, and browser smoke approach were adapted from corresponding implementation patterns in the VirtualComputer project, especially `src/vcomputer/learning.py`, `src/vcomputer/learn_ui/app.js`, and `tools/browser_matrix_smoke.py`.

The Windows installer and launcher infrastructure under `installer/windows/` and `installer/build/` is adapted from VirtualComputer's installer sources under `installer/windows/` and `installer/build/`, including process launching, install records, tray control, downloading, setup UI, and build tooling. It is being adapted to SmarTrain's runtime, workspaces, model profiles, and course catalog; it does not depend on the VirtualComputer package.

The Learn and installer code is adapted to SmartTrain's project manifests, attempt model, checks, and result artifacts; it does not depend on the VirtualComputer package.

VirtualComputer is distributed under the MIT License. Copyright (c) 2026 Александр Бахшиев.

## Ultralytics YOLO11 checkpoint

The Windows distribution includes the pinned `yolo11n.pt` pretrained checkpoint (Ultralytics assets release `v8.3.0`, also downloaded on demand via `smartrain learn doctor --prefetch` for PyPI installs) and the Ultralytics `8.3.196` Python wheel. Both the Python wheel and Windows distribution include `smartrain-learn-reference.pt`, fine-tuned from that checkpoint on the generated Learn reference dataset. Both checkpoints are distributed under the applicable AGPL-3.0 terms; the full license text is included with the course assets and in the installed Windows documentation. Ultralytics identifies YOLO11 models as available under AGPL-3.0 and Enterprise licensing; see the [official YOLO11 licensing information](https://docs.ultralytics.com/models/yolo11/). This notice records the source license and does not grant rights beyond that license.

The installed documentation also contains license files extracted from the exact CPU and CUDA wheels used for the distribution.

> MIT License
>
> Copyright (c) 2026 Александр Бахшиев
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
