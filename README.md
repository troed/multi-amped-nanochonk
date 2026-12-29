# Multi-Amped NanoChonk

Multi-Amped NanoChonk is troed's fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).
It is a C++/CUDA inference engine focused on Mistral 5 Nano and the changes made here. It is not a
mirror of upstream's README.

[Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/) ·
[Mistral 5 Nano guide](docs/mistral5.md#run) · [Full changelog](CHANGELOG)

## Performance vs upstream

Several stages of optimizations have been made in this fork. The first two data columns are a historical
matched comparison, not current production performance, on three NVIDIA RTX A2000 12 GB cards (`sm_86`)
with host-resident experts. The final column is a separate 2026-12-27 fork-only run with a different
build and preset.

| Measurement | Raw upstream | Fork, earlier run | Fork, 2026-12-27 |
|---|---:|---:|---:|
| Short-prompt decode (tok/s) | 36.92 | 62.24 | 62.51 |
| Prompt prefill, ~2,866 tokens (tok/s) | 1,396.23 | 1,492.95 | 1,689.71 |
| Three-request aggregate (tok/s) | 57.40 | 86.51 | 95.20 |
| Three-request per-request (tok/s) | 24.96 | 40.05 | 39.52 |
| Three-request wall time (s) | 6.69 | 4.44 | 4.03 |
| Shared context capacity (tokens) | 786,432 | 786,432 | 786,432 |

The historical columns used raw-upstream build `1c8961410` and fork source `ab1567b0f7`; that source comparison
did not record a separate dense binary hash. The preset used `--devices 0,1,2`, `--tensor-parallel`,
`--expert-residency host`, `--expert-host-mib 48000`, `--expert-locked-mib 0`, `--expert-dma-share 1`,
`--max-context 262144`, `--max-concurrency 3`, `--spec none`, `--kv-dtype rk4v4-e8`,
`--prefill-chunk 2048`, `--vision`, and `--vision-residency overlay`.

The 2026-12-27 run used build
`2026-12-24.3+2026-12-24.3-35-g3a419fe5d-dirty` and preset `d1-auto-chunk3072.ini`, with
`--devices 0,1,2`, `--tensor-parallel`, `--expert-residency host`, `--expert-fxs`,
`--expert-dma-share auto`, `--max-context 262144`, `--max-concurrency 3`, `--kv-dtype rk4v4-e8`,
`--prefill-chunk 3072`, `--vision`, `--vision-residency overlay`, and no `spec` (MTP off).

Throughput values are medians of three runs with greedy `temperature=0` and fresh prompts; shared context
capacity is reported KV capacity, not a throughput measurement.
The 2026-12-27 run used fresh unique nonces, cold prompt KV caches, and `ignore_eos`.
Workloads were short-prompt single-request decode, fresh prefill of approximately 2,866 tokens, and
three-request decode.

MTP has not produced a consistent performance increase because it uses VRAM that competes with experts.
The separate 2026-12-27 run is not matched to the historical columns: its three-request per-request median
was 39.52 tok/s versus 40.05 tok/s for the earlier fork run.

## Changes in Multi-Amped NanoChonk

- **Host-expert placement.** Profile-ordered pinned host placement and exclusive VRAM↔host slots
  with `--expert-fxs`.
- **Prompt and expert exchange overlap.** Peer expert delivery and asynchronous reply receipt
  overlap transfers with computation; matched checks produced byte-identical outputs.
- **Disabled-thinking template.** The Mistral 5 chat template closes an empty thinking block when
  thinking is disabled.
- **Optional file-backed token embedding.** `--embedding-residency file` stages Mistral 5 Nano's
  token rows from the artifact file in bounded 256-row buffers, saving about 1.5 GiB of host RSS
  with identical output. On the balanced production A/B (host experts, no drafts), short decode
  and filler prefill were within 1% of the mapped host table, 5.8k random-token prefill was 1.1%
  slower (pair medians -1.8% and -0.4%, within the host arm's 2.8% repeat spread, while reading
  2.3–9.1 MB from storage per request, with best-effort row page readahead), and three-request
  decode was 1.7% slower inside the host range; every workload met the 1.5%/3% gate. The
  production service was restored to the baseline binary after measurement.
- **Dense tensor parallelism (experimental).** Mistral 5 Nano dense tensor-parallel work is
  included, but is not presented as a validated production configuration.
- **Selected upstream changes.** Selected upstream fixes and performance changes are integrated as
  they are reviewed and ported. Upstream's current documentation may describe changes not present
  in this fork.

## Documentation and license

- [Mistral 5 Nano guide and quick start](docs/mistral5.md#run)
- [Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/)
- [Full changelog](CHANGELOG)
- [Contributors](CONTRIBUTORS.md)

The engine is Apache-2.0; model artifacts retain their own licenses.
