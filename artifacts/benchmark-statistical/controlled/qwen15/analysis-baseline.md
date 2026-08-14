# Qwen1.5 controlled baseline

| Metric | Median | Mean | Min | Max | Stddev |
|---|---:|---:|---:|---:|---:|
| decode_tok_s | 0.774656 | 0.778586 | 0.686986 | 0.867783 | 0.0662953 |
| ttft_ms | 10045 | 9792.27 | 8948.12 | 10544.3 | 639.627 |
| rss_mb | 3796.67 | 3807.09 | 3439.7 | 4292.04 | 349.358 |
| major_faults | 44705 | 45444.6 | 39895 | 50517 | 4112.86 |
| minor_faults | 635032 | 636188 | 591617 | 666341 | 29984.4 |

All five runs completed with `@@LOAD`, `@@RUN_PERF`, and `@@FINISH`. Raw `run.log`, merged `stdout-stderr.log`, and `telemetry.jsonl` are preserved per run.