# Final statistical phone benchmark

Controlled five-run statistics on a physical Samsung `SM-S938B` (`arm64-v8a`),
each model measured in both mmap baseline and physical-streaming mode.

Prompt `Explain in one sentence why the sky is blue.`, `-n 16 -c 128 -t 4`,
streaming runs with `--expert-cache-mb 2048`. Runs are driven by
`scripts/run-phone-benchmark.ps1`, with a cool-down and a device state snapshot
before and after each run. Per-run records are under `controlled/<model>/runs/`
and the flat 20-run audit is `raw-run-audit.json`.

| Model | Size | Mode | Median tok/s | Mean tok/s | Min-Max tok/s | Median TTFT ms | Median RSS MB | Median major faults | Median cache hit | Median actual file read GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phi | 4.99 GB | baseline | 25.9492 | 24.9507 | 22.1982-26.0602 | 271.6 | 4810.0 | 36 | - | - |
| Phi | 4.99 GB | stream | 2.9225 | 2.9078 | 2.7925-3.0224 | 4296.9 | 5584.4 | 715 | 51.23% | 4.981 |
| Qwen1.5 | 7.44 GB | baseline | 0.7747 | 0.7786 | 0.6870-0.8678 | 10045.0 | 3796.7 | 44705 | - | - |
| Qwen1.5 | 7.44 GB | stream | 1.1151 | 1.0783 | 0.8826-1.1762 | 14801.5 | 3570.4 | 6248 | 32.67% | 6.391 |
| Qwen3 | 18.56 GB | baseline | 1.0091 | 1.0078 | 0.9614-1.0501 | 10999.5 | 6426.8 | 51757 | - | - |
| Qwen3 | 18.56 GB | stream | 0.5710 | 0.5745 | 0.5661-0.5970 | 22056.9 | 6427.2 | 6373 | 38.32% | 13.822 |

## Qwen1.5 interpretation

Qwen1.5 is intermediate in model-file size between Phi and Qwen3. Compare the paired median stream/mmap ratios directly; this is descriptive only and does not establish a crossover point.

Qwen1.5 behaves differently from both neighboring samples: its median physical-stream decode rate was 1.440x mmap, while Phi was below mmap and Qwen3 was also below mmap. The Qwen1.5 stream reduced median RSS and major faults relative to mmap, with a 32.67% cache hit rate and 6.391 GB of actual reader traffic. This single campaign does not establish a model-size crossover; model architecture, quantization, thermal state, and CPU frequency state also differ.

| Metric | Phi stream/mmap | Qwen1.5 stream/mmap | Qwen3 stream/mmap |
|---|---:|---:|---:|
| decode_tok_s ratio | 0.113 | 1.440 | 0.566 |
| ttft_ms ratio | 15.821 | 1.474 | 2.005 |
| rss_mb ratio | 1.161 | 0.940 | 1.000 |
| major_faults ratio | 19.861 | 0.140 | 0.123 |

### Caveats

- `actual_file_bytes_read` is storage-reader traffic, not unique model bytes or proven NAND traffic.
- The 2 GiB cache is routed expert cache, not total process RAM.
- Thermal capture uses a short-settle harness; raw before/after zone and frequency snapshots are retained per run under `controlled/<model>/runs/`.
- This artifact covers single-shot controlled runs only; it contains no persistent-chat suite.
- 5 reps bound run-to-run noise on one device. They do not characterize other SoCs, thermal envelopes, or storage media.
