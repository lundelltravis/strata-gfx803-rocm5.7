# Third-party notices

This repository's own files are released under the MIT License (see `LICENSE`).
It also contains, or builds on, the third-party material listed below.

## Strata (modified files in `patches/`)

`patches/kernels.cu` and `patches/gemm.cu` are modified copies of files from
**Strata** (https://github.com/Niko1221/Strata). They remain subject to Strata's
license, reproduced below. Any copyright or license header present in the
original files has been kept at the top of each patched file.

The Dockerfile also downloads Strata (pinned by `STRATA_REF`) and applies
build-time edits to it. The resulting Docker image therefore contains the full
Strata source tree, including Strata's own `LICENSE` and notices, under
`/opt/strata`.

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Strata itself bundles or fetches further third-party components (for example a
pinned llama.cpp). Their licenses are listed in Strata's own documentation and
`notices/` directory and are not redistributed in this repository.

## Not redistributed here

The following are used or referenced but are **not** included in this
repository. Each is obtained by the user directly from its source and is
governed by its own license:

- ROCm and the `rocm/pytorch` base Docker image (downloaded at build time).
- llama.cpp (fetched by Strata's CMake configure step).
- Model weights, e.g. `lethalbeats/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Strata-GGUF`
  and its upstream sources. Check the model card and upstream licenses before use.

## Acknowledgements (no code copied)

- xxDoman/strata-gfx906: documented the wave64 HIP build recipe this port follows.
- robertrosenbusch/gfx803_rocm57_pt23: source of the gfx803 environment variable settings.
