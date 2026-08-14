# Qwen1.5-MoE controlled benchmark

Model: `Qwen1.5-MoE-A2.7B-Chat-Q3_K_M.gguf` (7,437,745,472 bytes)

Five fresh-process runs per mode used the existing alternating order. Every run completed with `@@LOAD`, `@@RUN_PERF`, and `@@FINISH`. The raw `run.log`, merged `stdout-stderr.log`, and `telemetry.jsonl` files are preserved in each run directory.

## BASELINE mmap

| Metric | Median | Mean | Min | Max | Stddev |
|---|---:|---:|---:|---:|---:|
| Decode tok/s | 0.774656 | 0.778586 | 0.686986 | 0.867783 | 0.066295 |
| TTFT ms | 10045.0 | 9792.27 | 8948.12 | 10544.3 | 639.627 |
| Mean decode ms/token | 1290.90 | 1291.95 | 1152.36 | 1455.63 | 111.532 |
| RSS MB | 3796.67 | 3807.09 | 3439.70 | 4292.04 | 349.358 |
| Major faults | 44705 | 45445 | 39895 | 50517 | 4113 |
| Minor faults | 635032 | 636188 | 591617 | 666341 | 29984 |

## GIMMEMOE PHYSICAL STREAM

Configuration: 2048 MiB expert cache, context 128, four threads, 16 generated tokens, greedy sampling.

| Metric | Median | Mean | Min | Max | Stddev |
|---|---:|---:|---:|---:|---:|
| Decode tok/s | 1.115140 | 1.078291 | 0.882604 | 1.176150 | 0.114522 |
| TTFT ms | 14801.5 | 15426.18 | 14680.2 | 16634.8 | 927.812 |
| Mean decode ms/token | 896.752 | 936.957 | 850.233 | 1133.01 | 112.776 |
| RSS MB | 3570.37 | 3723.37 | 3459.48 | 4162.39 | 308.023 |
| Major faults | 6248 | 6377 | 5860 | 7611 | 719 |
| Minor faults | 1997928 | 2002805 | 1993576 | 2018254 | 10926 |
| Cache hit rate | 32.6723% | 32.6723% | 32.6723% | 32.6723% | 0 |
| Actual file read GB | 6.391 | 6.391 | 6.391 | 6.391 | 0 |
| Requested expert bytes GB | 6.374 | 6.374 | 6.374 | 6.374 | 0 |
| Expert I/O wall ms | 4516.24 | 4530.08 | 4459.61 | 4625.65 | 74.106 |
| I/O wait ratio | 18.5862% | 18.0144% | 15.6883% | 19.2323% | 1.4334% |

## Interpretation

The median physical-stream decode rate is 1.440x the median mmap rate in this five-run sample, while median TTFT is 1.474x higher. Median RSS is 0.940x the mmap result and median major faults are 0.140x the mmap result. These are measurements for this phone state and configuration, not a general crossover claim.

The useful battery/SoC-adjacent readings rose from about 43.3-43.4 C at the first run boundary to 45.5 C before the final stream run. The simple Pearson correlation between starting temperature and stream decode rate was approximately -0.69 in this five-point sample; this is suggestive of lower throughput in the hottest run, not proof of causation. CPU policy readings also varied between runs, so thermal/frequency state is a material caveat.

`actual_file_bytes_read` is storage-reader traffic, not unique model bytes and not proof of NAND traffic. The 2 GiB cache is routed expert cache, not total application RAM. Thermal and CPU-frequency snapshots are recorded before and after every run.
