# NInfer-all fork

This is troed's fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). It is a
C++/CUDA inference engine, but this fork is focused on Mistral 5 Nano and the changes we have made
here. It is not a mirror of upstream's README.

[Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/) ·
[Mistral 5 Nano guide](docs/mistral5.md) · [Full changelog](CHANGELOG)

## Testing scope

The quick start below is the only preset we use ourselves, and the only preset we claim to have run
and tested ourselves: Mistral 5 Nano on three NVIDIA RTX A2000 12 GB cards (`sm_86`), with
host-resident experts. The other configurations in the measurements are historical experiments, not
additional supported presets. Other models, GPUs, APIs, and options in upstream's documentation are
references, not verified claims for this fork.

The quick start records the preset used with binary `1c8961410`. This README change is
documentation-only and does not add a new GPU test run.

## Fork differences and developments

### Mistral 5 Nano

- **Host-expert placement.** The fork adds profile-ordered pinned host placement and exclusive
  VRAM↔host slots with `--expert-fxs`. The measured exclusive-slot setup reduces duplicate expert
  storage and avoids steady artifact-file reads.
- **Prompt and expert exchange overlap.** Peer expert delivery and asynchronous reply receipt can
  overlap transfers with computation instead of serializing them on the compute stream. Matched
  checks produced byte-identical outputs.
- **Disabled-thinking template.** The Mistral 5 chat template closes an empty thinking block when
  thinking is disabled instead of producing malformed output.
- **Dense tensor parallelism (experimental).** The fork also contains dense tensor-parallel work for
  Mistral 5 Nano. The quick start's `--tensor-parallel` also selects this path in the current source.
  A recorded three-card experiment had a prefill regression and a parity failure, so we do not present
  it as a validated production configuration.
- **Selected upstream changes.** The fork integrates selected upstream fixes and performance changes
  as they are reviewed and ported. Upstream's current documentation may describe changes that are not
  present in this fork.

### Measurements on our hardware

These are reference measurements, not promises for other hardware. Both comparisons used fresh
prompts, greedy `temperature=0`, MTP off, and the median of three runs on three RTX A2000 12 GB cards
with 62 GiB of RAM.

The host-slot comparison used matched test presets (`expert-host-mib=31000`, `expert-lock=true`
versus `expert-fxs=true`):

| Measurement | Pinned host (`--expert-lock`) | Exclusive slots (`--expert-fxs`) |
|---|---:|---:|
| Short-prompt decode (tok/s) | 55.35 | 54.57 |
| Prompt prefill, ~2,866 tokens (tok/s) | 1,420.68 | 1,466.15 |
| Three-request aggregate (tok/s) | 73.63 | 78.05 |
| Three-request per-request (tok/s) | 36.19 | 35.13 |
| Three-request wall time (s) | 5.22 | 4.92 |
| Process RSS after model load (GiB) | 43.50 | 41.90 |
| Artifact reads during 128-token decode | 2,098,987,008 B, 5,079 calls | 0 B, 0 calls |

Short-prompt decode ranges overlapped, and startup was not a controlled comparison.

The asynchronous reply receipt comparison used the production host-expert preset with `cache_n = 0`
and matched prompt tokens; the production binary was `20aeced0` against this branch:

| Prompt length | Production (tok/s) | Async reply receipt (tok/s) |
|---|---:|---:|
| ~2,866 tokens | 1,487.00 | 1,554.25 |
| ~7,573 tokens | 1,681.22 | 1,816.09 |
| ~15,760 tokens | 1,650.76 | 1,774.75 |
| ~31,466 tokens | 1,618.80 | 1,747.85 |

A short 200-character prompt was inconclusive (+0.44% paired median); concurrent-decode ranges varied
by about 2% with the decode path unchanged.

### Current performance vs theoretical ceilings on our hardware

Measured on 2026-12-25 with build `7ca6a74ad` and the production preset (`--expert-fxs`, preset
sha256 `8fd2a0de...`) on the three RTX A2000 12 GB cards and 62 GiB host RAM. Throughput values are
greedy cold-prompt medians of three runs (range in parentheses); MTP is off and max concurrency is
three.

| Workload | Measured | Range |
|---|---:|---:|
| Short-prompt single decode (tok/s) | 54.70 | 54.32–54.83 |
| Short-prompt 3-request decode, aggregate (tok/s) | 76.85 | 76.70–76.97 |
| Short-prompt 3-request decode, per request (tok/s) | 34.43 | 34.41–34.61 |
| Long (~2,844-token prompt) single decode (tok/s) | 54.57 | 53.14–58.47 |
| Long 3-request decode, aggregate wall (tok/s) | 36.83 | 36.28–37.03 |
| Long 3-request decode, per request (tok/s) | 29.21 | 29.13–30.04 |
| Fresh prefill, ~2,866 tokens (tok/s) | 1,526.44 | 1,525.71–1,540.05 |
| Seed prefill, 52,431 tokens (tok/s) | 1,714.82 | — |
| Cached follow-up turn, median prefill (new tok/s) | 559.6 | 499.8–1,154.4 |
| Cached follow-up turn, median decode (tok/s) | 56.18 | 52.26–56.20 |

On 2026-12-26, build `3f68c549f` (FXS SLRU 90%, `expert-dma-share = auto`, peer-write stage
links, the cache-room-biased expert split, 3-slot decode graphs and 16k prompt spans at chunk 3072)
measured greedy medians of 62.0 tok/s short single decode, 92.9 tok/s short 3-request aggregate,
62.8 tok/s long single decode, 39.6 tok/s long 3-request aggregate, 1,632 tok/s fresh prefill,
1,774 tok/s 52k seed prefill, 561 tok/s cached follow-up prefill and 58.9 tok/s cached follow-up
decode. The cached follow-up turn dropped from 4,034 to 2,661 FXS swaps. The single-request decode
rows are clock-sensitive; the 62.0 tok/s row ran about 2-3% below the clock state of the 62.6-63.1
tok/s rows of the same split.

The hardware limits are:

- **HBM bandwidth:** 3 cards × 288 GB/s = **864 GB/s** theoretical.
- **PCIe:** Gen3, GPU 0/1 x16 and GPU 2 x8: **15.75 / 15.75 / 7.88 GB/s** per direction theoretical.
  Traces measured ~10.2–10.4 GB/s per direction on x16 and ~5.0–5.2 GB/s on x8 (~65% of
  theoretical). The links are not bandwidth-saturated on average, but their copies and staging sit
  on the decode critical path.
- **Power and compute:** 70 W per card, 26 SM per card; host CPU is a 6-core/12-thread i7-6850K and
  host RAM is the binding limit for expert residency (62 GiB, no swap).

#### Decode

The dense projections are already at the memory roofline. Each decode token streams ~1.45–1.51 GiB
of dense weights on each rank (~4.5 GiB across the three ranks; startup reports dense weights of
4590/1506/1450 MiB, with rank 0 also holding the whole-prompt copy). In the 2026-12-24 `off_single`
nsys trace the dense projection phase took 5.2–6.0 ms per card per token, which is **~91% of the
864 GB/s theoretical aggregate bandwidth** (about 89–102% of 288 GB/s per card). That phase cannot be
materially faster without removing dense weight bytes.

The rest of the 19.1 ms/token wall time in that trace (52.3 tok/s) is distributed across the other
phases:

| Phase per decode token | Summed over 3 cards | Share of summed kernel time | Per-card average |
|---|---:|---:|---:|
| Dense projection (`project_kernel`, `mxfp8_words`) | 16.5 ms | 47.4% | 5.5 ms |
| Routed experts (`narrow_kernel`, `route`, `split_routes`, `keep_experts`) | 7.0 ms | 20.1% | 2.3 ms |
| Expert-delivery wait (`wait_phase`) | 4.8 ms | 13.9% | 1.6 ms |
| Dense TP exchange | 3.0 ms | 8.5% | 1.0 ms |
| GDN/recurrence/attention/other | 3.5 ms | 10.1% | 1.2 ms |

The per-token copy traffic was ~216 MB (107/74/37 MB on devices 0/1/2) from expert cache misses
and swaps, partly overlapping kernels. An idealized all-overlapped floor from weight streaming
alone is ~6–8 ms/token (>120 tok/s); a realistic non-overlapped kernel floor is
~10–11 ms/token (~90–100 tok/s). Current single-stream decode is therefore **~55–60% of an
idealized ceiling** and **~73% of the bandwidth-scaled published RTX 3090 result** (81 tok/s on
936 GB/s scales to ~75 tok/s at 864 GB/s). The remaining gap is multi-rank
orchestration—exchange, delivery waits, staged copies and scheduling gaps—not dormant HBM
bandwidth. Three short concurrent requests report 76.85 tok/s wall aggregate (34.43 tok/s per
request from first token to last; during their overlapping decode phase the three together deliver
~103 tok/s) because the dense stream is shared; the wall rate includes the prompt TTFT. The long
3-request aggregate (36.83 tok/s) is lower because its ~2.8k-token prompts serialize before decode.

#### Prefill

Prompt chunks above 64 rows run their dense path wholly on rank 0; the other two cards only process
their expert shares. In the 2026-12-25 15,761-token prefill trace (9.43 s, 1,686 tok/s on the build
before the asynchronous reply-receipt change), rank 0 was busy 97% of the wall time: 7.63 s kernel
union + 3.34 s copy union − 1.83 s overlap = 9.14 s. Peers finished early and waited. The
now-deployed asynchronous reply receipt (#4) moved peer reply H2D off rank 0's compute stream; on
HEAD, fresh ~2.9k prefill is +2.6% and the 52k seed +7.5% over the previous binary. Remaining
rank-0 gaps were ~140 ms delivery wait and ~73 ms span drains (~2% of that trace).

Prefill is thus near the practical ceiling of the current **whole-dense-on-rank-0** design, but
well below the 3-card aggregate compute peak: two of three cards' dense compute is unused on prompts
longer than 64 rows. Against the published RTX 3090 prompt rates (2,610 tok/s at 4k, 3,880 at 64k),
current rates are ~58% at ~2.9k and ~44% at ~52k. Splitting prompt dense work across ranks was
rejected because it needs 84 FP32 partial exchanges per chunk (25 MB each at 2,048 rows) over PCIe
Gen3 and measured a prefill regression. MTP was investigated and failed the reliability gates
(round cost 1.60× for 0.488 accepted tokens/round, below the 0.604 break-even).

#### Evidence and caveats

Throughput is from `~/ninfer-bench/fxs_ab_20261225/latest_fxs` (`fixed3`, `long_single`,
`long_concurrent`, `long_cached`). The phase attribution and copy/bandwidth figures are derived from
the earlier `off_single` trace (`~/ninfer-bench/profiles/mistral5/mtp_investigation/nsys/analysis.json`,
128 tokens in 2.447 s = 52.3 tok/s, binary `20aeced0`) and the 15,761-token prefill trace
(`~/ninfer-bench/profiles/mistral5/prefill_exchange_overlap`, binary pre-#4); there is no fresh nsys
or ncu trace of `7ca6a74ad`, and no hardware counter measurement of achieved bandwidth (the earlier
ncu replay failed). Single-request decode varies with GPU clock state, so ranges are shown; prefill
and three-request aggregate are more stable.

## Quick start: our Mistral 5 Nano preset

This is the single-model preset we use. It does not start a router or serve any other model.

```bash
MODEL="$HOME/ninfer-models/nemochonk/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP-overlay.ninfer"
ninfer-serve "$MODEL" \
  --model-id Mistral-5-Nano \
  --devices 0,1,2 \
  --tensor-parallel \
  --expert-residency host \
  --expert-fxs \
  --expert-dma-share auto \
  --max-context 262144 \
  --max-concurrency 3 \
  --spec none \
  --kv-dtype rk4v4-e8 \
  --prefill-chunk 3072 \
  --vision \
  --vision-residency overlay
```

After the server reports readiness, send a chat request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Mistral-5-Nano","messages":[{"role":"user","content":"Hello"}]}'
```

## Documentation and license

- [Mistral 5 Nano guide](docs/mistral5.md)
- [Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/)
- [Full changelog](CHANGELOG)
- [Contributors](CONTRIBUTORS.md)

The engine is Apache-2.0; model artifacts retain their own licenses.
