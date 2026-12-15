# Source and licenses

The CUDA solver and its modifications are distributed under [GPL version 3](LICENSE). This repository includes the source and build scripts. No NVIDIA drivers, toolkit files, wallet software, or stock miner executable are distributed here.

## TCASH Desktop

Based on [TCASH Desktop v0.5.1](https://git.tcash.one/tcash/tcash-desktop/src/tag/v0.5.1), copyright (c) 2026 TCASH. See the [MIT license](licenses/TCASH-MIT).

- The Stratum implementation in `src/core/pool.js` was adapted on 2026-12-15 for standalone use. `src/core/pool-stats.js` and `cuda/embed.js` come from the same Desktop release.
- `worker.cpp` incorporates the device self-test, proof ordering, and encoding from Desktop's `miners/vendor/cuda_djezo/cuda_djezo.cpp` and `miners/gpu/worker.cpp`. Changes on 2026-12-14 and 2026-12-15 include two pinned buffers, CUDA Graph capture and replay, four-header batches, and device listing.
- `cuda/equi_miner.cu` and `cuda/eqcuda.hpp` are derived from the GPL-3.0 CUDA-DJEZO solver by djeZo for NiceHash via Desktop. Desktop identifies the source revision as tcash-internal 8494fdb2dbd601850962672a909ccf1faa607994. On 2026-12-14 the last bucket capacity was increased and the shared scratch layout updated. On 2026-12-15, v0.2 added tiled bucket storage, aligned R2 records, compressed R3 references, an R5 predecessor-chain queue, shared first-column processing in the round-0 helper, and independent GPU workspaces. Original notices, including the MIT notices for John Tromp and Marc Bevand, are retained.
- `cuda/tcash_round0.cuh` and `cuda/tcash_eh_blake3.h` are TCASH's MIT-licensed helpers. See [nheqminer MIT](licenses/nheqminer-MIT). The compression function is adapted from BLAKE3 1.8.9 by Jack O'Connor and Samuel Neves, used under [CC0](licenses/BLAKE3-CC0).
- The public verification fixtures are derived from [TCASH Equihash test vectors](https://git.tcash.one/tcash/tcash-desktop/src/tag/v0.5.1/miners/vendor/equihash/src/test_vectors/tcash_blake3.rs). See [Equihash MIT](licenses/Equihash-MIT). Desktop lists copyright (c) 2016 John Tromp, The Zcash developers, copyright (c) 2020-2022 The Zcash developers and copyright (c) 2026 The Zakura developers.

The optional Python verifier installs its own external dependencies from `lab/verify/requirements.txt`.
