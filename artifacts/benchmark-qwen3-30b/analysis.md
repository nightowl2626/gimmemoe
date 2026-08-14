# Final phone benchmark (benchmark-qwen3-30b)

Commit: `a726a57876bcf3687a9921730d80026f2d7de2c6`
Prompt: `Explain in one sentence why the sky is blue.`
Configuration: `-c 128 -t 4 -n 16 -t 4`, greedy, 2 GiB physical cache for stream runs.

These are separate phone runs, not averages. `actual_file_bytes_read` is storage-reader traffic, not unique model bytes or a claim about physical flash traffic. Cache bytes are routed expert cache only, not total process RAM.

## Qwen3-30B-A3B-Q4_K_M.gguf

| Run | Tokens | Load ms | TTFT ms | Decode tok/s | Mean ms/token | RSS GB | Cache hit | Actual read GB | I/O wait | Major faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 16 | 20529.70 | 12317.80 | 0.2378 | 4204.93 | 4.28 | - | - | - | 66984 |
| PHYSICAL_STREAM_2048 | 16 | 22713 | 27156.40 | 0.5748 | 1739.82 | 4.95 | 38.32% | 12.87 | 16.23% | 6617 |

Baseline output: ` The sky appears blue because molecules in the Earth's atmosphere scatter shorter wavelengths of sunlight`
Physical-stream output: ` The sky appears blue because molecules in the Earth's atmosphere scatter shorter wavelengths of sunlight`
Exact output match: `True`

## Qwen1.5-MoE-A2.7B-Chat-Q3_K_M.gguf

| Run | Tokens | Load ms | TTFT ms | Decode tok/s | Mean ms/token | RSS GB | Cache hit | Actual read GB | I/O wait | Major faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 16 | 8857.03 | 3274.65 | 3.2160 | 310.95 | 5.71 | - | - | - | 13653 |
| PHYSICAL_STREAM_2048 | 16 | 4806.83 | 7739.92 | 1.5006 | 666.40 | 5.04 | 32.67% | 5.95 | 21.45% | 3454 |

Baseline output: `  The blue color of the sky is caused by the scattering of sunlight by the`
Physical-stream output: `  The blue color of the sky is caused by the scattering of sunlight by the`
Exact output match: `True`
