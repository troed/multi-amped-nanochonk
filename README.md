<p align="center"><img src="logo.jpg" alt="Multi-Amped NanoChonk logo" width="256"></p>

# Multi-Amped NanoChonk

Multi-Amped NanoChonk is troed's fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).
It is a C++/CUDA inference engine focused on Mistral 5 Nano and the changes made here. It is not a
mirror of upstream's README.

[Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/) ·
[Mistral 5 Nano guide](docs/mistral5.md#run) · [Full changelog](CHANGELOG)

## Performance vs upstream

Reference measurements on three NVIDIA RTX A2000 12 GB cards (`sm_86`) with host-resident experts,
greedy `temperature=0`, fresh prompts and medians of three runs. The historical columns are a matched
comparison and ran without MTP; the 2026-12-27 and 2026-12-29 columns are separate fork-only runs
with later builds and presets. The 2026-12-29 column uses the production preset with automatic MTP
(two drafts a round) and the divided proposal head.

| Measurement | Raw upstream | Fork, earlier run | Fork, 2026-12-27 | Fork, 2026-12-29 |
|---|---:|---:|---:|---:|
| Short-prompt decode (tok/s) | 36.92 | 62.24 | 62.51 | 76.40 |
| Prompt prefill, ~2,866 tokens (tok/s) | 1,396.23 | 1,492.95 | 1,689.71 | 1,543.65 |
| Three-request aggregate (tok/s) | 57.40 | 86.51 | 95.20 | 73.20 |
| Three-request per-request (tok/s) | 24.96 | 40.05 | 39.52 | 34.44 |
| Three-request wall time (s) | 6.69 | 4.44 | 4.03 | 5.25 |
| Shared context capacity (tokens) | 786,432 | 786,432 | 786,432 | 786,432 |

Shared context capacity is reported KV capacity, not a throughput measurement. On the 2026-12-29
build, freeing rank-0 proposal-head memory widens the automatic prompt chunk from 768 to 1536 rows;
`--prefill-chunk 768` pins the earlier chunk and its greedy answers.

## Changes in Multi-Amped NanoChonk

- **Host-expert placement.** Profile-ordered pinned host placement and exclusive VRAM↔host expert
  slots with `--expert-fxs`. The slot pool protects nine tenths of its cache slots, keeps empty host
  chunks pinned for reuse, and biases expert delivery toward the rank with the largest cache.
  After two quiet narrow passes the two layer banks are lent as duplicate device slots of
  host-resident experts, avoiding D2H victim writes on narrow FXS misses while wide calls reclaim
  the banks for next-layer prefetch.
- **Prompt and expert exchange overlap.** Peer expert delivery and reply receipt overlap
  computation; peer products are written directly into rank 0, small stage-link payloads are written
  directly between cards, and one-kernel exchanges skip publish fences.
- **Mistral 5 prompt and decode execution.** Prompt spans up to 16,384 tokens beside an elastic
  expert cache, any chunk count fits a span, concurrent prefills run in lockstep dense-parallel
  bands, and decode graphs cover up to three slots.
- **Streaming sparse-attention indexer.** For calls wider than eight tokens, the indexer scores
  8,192-key slices and keeps only each token's top candidates in a compact workspace, preserving
  exact selection.
- **Disabled-thinking template.** The Mistral 5 chat template closes an empty thinking block when
  thinking is disabled.
- **Vibe chat template.** The Mistral 5 chat template injects the
  [Vibe-derived operating contract](https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Vibe-Chat-Template)
  into `[SYSTEM_PROMPT]`, after a leading system message or as its own block otherwise, while
  keeping canonical tool, reasoning, media and response-format encoding. The crunch production
  preset serves `Mistral-5-Nano` with `chat-template = /path/to/ninfer-models/mistral5.jinja`
  (a copy of `tools/chat_templates/mistral5.jinja`), so existing artifacts use it without repacking.
- **Optional file-backed token embedding.** `--embedding-residency file` stages Mistral 5 Nano's
  1.5 GiB token table from the artifact in bounded buffers instead of host RAM, saving about 1.5 GiB
  of host RSS with identical output. `auto` selects it beside host or disk experts when mapping is
  available and the resolved speculative backend is not MTP; the production preset sets `file`
  explicitly alongside automatic MTP.
- **Model server metrics.** `/metrics` reports `ninfer:model_prefill_tokens_per_second`,
  `ninfer:model_decode_tokens_per_second`, `ninfer:model_requests_running` and
  `ninfer:model_requests_waiting` per served model.
- **Dense tensor parallelism and divided proposal head.** With `--tensor-parallel`, Mistral 5 Nano
  splits its dense target GDN heads, attention query heads, shared/MLP rows, target head rows and
  stored Q4_0 proposal-head rows across the GPUs; calls up to 64 tokens and each MTP draft step use
  those shares, while the MTP block's own attention/FFN and vision stay on the first GPU and longer
  target calls run whole there. This is the configuration used by our three-card production preset.
- **Selected upstream changes.** Selected upstream fixes and performance changes are integrated as
  they are reviewed and ported. Upstream's current documentation may describe changes not present
  in this fork.

## Our preset

This is the production preset used on our three-card host:

```ini
; Production NInfer router preset for the 3-GPU setup (GPUs 0,1,2; GPU2 also serves starfleet).
; Mistral runs with automatic MTP (two drafts a round) from the stored Q4_0 proposal head.
; Switch models by requesting their public model id; models-max 1 unloads the idle model first.

[Mistral-5-Nano]
model = /path/to/ninfer-models/nemochonk/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP-overlay.ninfer
chat-template = /path/to/ninfer-models/mistral5.jinja
devices = 0,1,2
tensor-parallel = true
expert-residency = host
embedding-residency = file
expert-fxs = true
expert-dma-share = auto
max-context = 262144
max-concurrency = 3
kv-dtype = rk4v4-e8
prefill-chunk = 3072
vision = true
vision-residency = overlay
load-on-startup = true
```

## Undervolting and overclocking

The cards use [nvuv](https://github.com/doums/nvuv) for an indirect undervolt: lock the maximum
core clock and apply a positive clock offset. The power limit (`-w`) is untouched; the 75 W VIX
stack owns power.

Production uses a uniform **+300 offset at lock 210..1500**. Rates were measured on the production
preset above (3-GPU tensor parallelism, Mistral-5-Nano): three concurrent 2048-token decode
requests and two ~44.8K-token prefill prompts, using engine `/metrics` deltas after warmup.
Single runs; decode noise is ±2–3%, and prefill varies by a few percent between engine instances.

![Decode and prefill vs clock locks and offsets](docs/assets/undervolt-clock-matrix.svg)

| Configuration | Decode (tok/s) | Prefill (tok/s) | Box power (W) | J/token |
|---|---:|---:|---:|---:|
| Default, no lock | 109.2 | 1892 | ~219 | 2.01 |
| Lock 210..1600 | 108.0 | 1887 | ~198 | 1.83 |
| Lock 210..1500 | 104.9 | 1893 | ~180 | 1.72 |
| Lock 210..1400 | 100.2 | 1896 | ~164 | 1.64 |
| Lock 1500, offset 0 | 106.6 | 1837 | ~181 | 1.70 |
| Lock 1500, offset +200 | 105.9 | 1965 | ~158 | 1.49 |
| **Lock 1500, offset +300 — production** | **106.5** | **1966** | **~158** | **1.48** |
| Lock 1500, offset +350 | 106.5 | 2044 | ~147 | 1.38 |
| Lock 1500, offset +400 (cold only) | 104.1 | 2006 | ~137 | 1.31 |

Lock-only rows: 2026-12-27. Offset rows: 2026-12-29. +400 is warm-unstable (Xid 13/31 crashes),
so it is not used.

**Prefill is currently GPU0-limited.** In the 3-GPU tensor-parallel setup, GPU0 handles the long
prompts: during the measured prefill it draws 72 W and peaks at 80 °C, versus 39.6 W / 72 °C and
32.8 W / 63 °C on the other cards. The offset improves prefill throughput, but this single-GPU
path remains the bottleneck.

## Documentation and license

- [Mistral 5 Nano guide and quick start](docs/mistral5.md#run)
- [Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/)
- [Full changelog](CHANGELOG)
- [Contributors](CONTRIBUTORS.md)

The engine is Apache-2.0; model artifacts retain their own licenses.
