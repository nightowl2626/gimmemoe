# Phi-mini-MoE Validation

Artifact: `Phi-mini-MoE-instruct-Q4_K_M.gguf`

The pinned GGUF metadata proves `phimoe`, 16 routed experts, 2 experts used per
token, and contiguous expert slices on dimension 2 for `ffn_gate_exps`,
`ffn_up_exps`, and `ffn_down_exps` across 32 layers.

Host baseline and physical-stream runs completed with matching deterministic
output prefixes. The physical run used the 2 GiB bounded cache and persistent
four-worker reader pool.

The Android run loaded Phi successfully, emitted token telemetry and completed
the first turn. A warm follow-up also completed on the same persistent session
with the cache remaining bounded. The final hackathon benchmark is recorded in
`artifacts/benchmark-phi-mini-moe/`; Phi is promoted to TESTED for
this submission.
