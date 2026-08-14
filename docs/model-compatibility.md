# GimmeMoE Model Compatibility Ledger

This document records the evidence used before a model is exposed through the
GimmeMoE catalog. A llama.cpp architecture mapping alone is not sufficient to
claim physical expert-streaming support.

## Runtime Baseline

Recorded 2026-08-14.

| Item | Value |
| --- | --- |
| llama.cpp pin | `8e7f22b67ef4667b4ddd50230771287f328cfb3f` |
| llama.cpp describe | `gguf-v0.19.0-1352-g8e7f22b67` |
| Existing Qwen regression | Qwen3-30B-A3B Q4_K_M, physical stream, 2 GiB cache |
| Host baseline | 8/8 CTest tests passed under WSL |
| Android baseline | Debug APK assembled and installed on SM-S938B |

Host baseline command and result:

```text
cmake -S . -B build && cmake --build build -j 4 && ctest --test-dir build --output-on-failure

100% tests passed, 0 tests failed out of 8
```

## Architecture Support Audit

The pinned source contains these architecture identifiers:

| Intended family | Pinned llama.cpp identifier | Source evidence | Adapter status |
| --- | --- | --- | --- |
| Qwen MoE | `qwen2moe`/Qwen family mapping | `src/llama-arch.cpp`, existing GimmeMoE path | Existing regression |
| Phi-mini-MoE | `phimoe` | `LLM_ARCH_PHIMOE` in `src/llama-arch.h`, `src/llama-arch.cpp`, model loading paths | Routed layout and phone benchmark proven |
| Gemma 4 | `gemma4` | `LLM_ARCH_GEMMA4` in `src/llama-arch.h`, `src/llama-arch.cpp`, model loading paths | Pending layout proof |
| gpt-oss | `gpt-oss` | `LLM_ARCH_OPENAI_MOE` maps to `gpt-oss` in `src/llama-arch.cpp` and has model loading paths | Pending layout proof |
| GLM MoE | `glm4moe`; published GLM-4.7-Flash reports `deepseek2` | `LLM_ARCH_GLM4_MOE` maps to `glm4moe`; the selected artifact uses the pinned DeepSeek2 graph | Routed weights covered; phone gate pending |

The plan's literal `glm4_moe_lite` string was not present in the pinned source.
No submodule upgrade was made because the pinned llama.cpp already represents
the required GLM4 MoE family under `glm4moe`; the exact artifact metadata must
decide whether that mapping applies.

## Validation Status

| Model family | Exact GGUF | Architecture resolved | Expert layout proven | Host match | Android stream | Catalog status |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B | `Qwen3-30B-A3B-Q4_K_M.gguf` | Yes | Yes | Yes | Yes | Existing tested regression |
| Qwen1.5-MoE-A2.7B-Chat | `Qwen1.5-MoE-A2.7B-Chat-Q3_K_M.gguf` | Yes (`qwen2moe`) | Yes | Yes | Yes | TESTED |
| Phi-mini-MoE | `Phi-mini-MoE-instruct-Q4_K_M.gguf` | Yes (`phimoe`) | Yes | Yes | Yes | TESTED |
| Gemma 4 26B-A4B | `gemma-4-26B_q4_0-it.gguf` | Yes (`gemma4`) | Yes | Pending | Pending | Experimental / phone gate pending |
| gpt-oss-20b | `gpt-oss-20b-MXFP4.gguf` | Yes (`gpt-oss`) | Blocked | Pending | EXPERIMENTAL | Weight layout proven; separate routed bias tensors require a physical representation |
| GLM-4.7-Flash | `GLM-4.7-Flash-Q4_K.gguf` | Yes (`deepseek2`) | Yes, routed weights; shared experts remain dense | Pending | Pending | Experimental / phone gate pending |

## Qwen Phone Regression Evidence

The existing Qwen path remains the reference target for the adapter refactor.
The controlled campaign on SM-S938B showed, across all five streaming
repetitions per model:

- every run completed with `@@LOAD`, `@@RUN_PERF` and `@@FINISH`;
- byte-identical generated output within each model and mode;
- stable routed-expert cache behaviour, with cache hit rate and reader traffic
  identical to the digit across reps;
- live telemetry captured per run in `telemetry.jsonl`;
- no visible `<think>` output.

Controlled five-repetition throughput statistics for Qwen3, Qwen1.5 and Phi in
both modes are in `artifacts/benchmark-statistical/analysis.md`, with the
per-run audit in `artifacts/benchmark-statistical/raw-run-audit.json`.

No new model is `TESTED` until its exact artifact, checksum, expert ranges,
deterministic reference comparison and repeated phone streaming runs in both
modes are recorded here.

Phi-mini artifact metadata and the proven routed tensor layout are recorded in
`artifacts/compat-phi-mini-moe/metadata.txt`.
Gemma 4 artifact metadata and the proven fused routed tensor layout are recorded
in `artifacts/compat-gemma4/metadata.txt`.
gpt-oss metadata is recorded in `artifacts/compat-gpt-oss/metadata.txt`;
its routed bias tensors are an explicit physical-streaming blocker.
GLM-4.7-Flash metadata and the routed/shared tensor split are recorded in
`artifacts/compat-glm47/metadata.txt`.
