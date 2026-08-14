# Qwen1.5 controlled stream

| Metric | Median | Mean | Min | Max | Stddev |
|---|---:|---:|---:|---:|---:|
| decode_tok_s | 1.11514 | 1.07829 | 0.882604 | 1.17615 | 0.114522 |
| ttft_ms | 14801.5 | 15426.2 | 14680.2 | 16634.8 | 927.812 |
| rss_mb | 3570.37 | 3723.37 | 3459.48 | 4162.39 | 308.022 |
| major_faults | 6248 | 6377 | 5860 | 7611 | 719.131 |
| minor_faults | 1.99793e+06 | 2.0028e+06 | 1.99358e+06 | 2.01825e+06 | 10926.4 |
| cache_hit_rate | 0.326723 | 0.326723 | 0.326723 | 0.326723 | 0 |
| actual_file_bytes_read | 6.3909e+09 | 6.3909e+09 | 6.3909e+09 | 6.3909e+09 | 0 |
| requested_expert_bytes | 6.37353e+09 | 6.37353e+09 | 6.37353e+09 | 6.37353e+09 | 0 |
| expert_io_wall_ms | 4516.24 | 4530.08 | 4459.61 | 4625.65 | 74.1064 |
| io_wait_ratio | 0.185862 | 0.180144 | 0.156883 | 0.192322 | 0.0143333 |

All five runs completed with `@@LOAD`, `@@RUN_PERF`, and `@@FINISH`. Raw `run.log`, merged `stdout-stderr.log`, and `telemetry.jsonl` are preserved per run.