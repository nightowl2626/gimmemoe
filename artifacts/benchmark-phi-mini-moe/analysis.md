# Final phone benchmark (benchmark-phi-mini-moe)

Commit: `a726a57876bcf3687a9921730d80026f2d7de2c6`
Prompt: `Explain in one sentence why the sky is blue.`
Configuration: `-c 128 -t 4 -n 16 -t 4`, greedy, 2 GiB physical cache for stream runs.

These are separate phone runs, not averages. `actual_file_bytes_read` is storage-reader traffic, not unique model bytes or a claim about physical flash traffic. Cache bytes are routed expert cache only, not total process RAM.

## Phi-mini-MoE-instruct-Q4_K_M.gguf

| Run | Tokens | Load ms | TTFT ms | Decode tok/s | Mean ms/token | RSS GB | Cache hit | Actual read GB | I/O wait | Major faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | 16 | 4690.80 | 3658.12 | 5.8978 | 169.55 | 4.09 | - | - | - | 9730 |
| PHYSICAL_STREAM_2048 | 16 | 1946.60 | 8611.06 | 2.2745 | 439.65 | 4.41 | 51.23% | 4.64 | 15.27% | 2580 |

Baseline output: ` The sky is blue because of Rayleigh scattering, which causes shorter blue`
Physical-stream output: ` The sky is blue because of Rayleigh scattering, which causes shorter blue`
Exact output match: `True`
