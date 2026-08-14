# GimmeMoE

GimmeMoE is a storage-aware Mixture-of-Experts inference runtime for Android ARM64. It keeps routed expert weights in a bounded physical userspace cache, reads cold expert slices from the GGUF on demand, and executes inference through runtime-selected Arm CPU kernels.

The demo has two modes:

- `BASELINE`: normal llama.cpp mmap inference.
- `ARM STREAM`: the same model and same llama.cpp ARM CPU backend, with physical expert streaming and a bounded 2 GiB routed-expert cache.

## Demo Status

The final hackathon scope is validated on a physical Samsung `SM-S938B` phone with `arm64-v8a`:

- Qwen3-30B-A3B Q4_K_M physical expert streaming.
- Phi-mini-MoE-instruct Q4_K_M physical expert streaming.
- Qwen1.5-MoE-A2.7B-Chat Q3_K_M physical expert streaming, the one sample where streaming outperformed mmap.
- Baseline and physical stream both generate locally and offline.
- Fresh baseline/physical-stream runs produced identical deterministic output for all three validated models.
- All three models measured over 5 repetitions per mode with per-run thermal, battery and CPU-frequency snapshots.
- ARM Stream reports routed expert count, physical expert cache usage, cache hit rate, file-reader bytes, RSS, and token throughput.
- Runtime ARM telemetry reports `NEON`, `DOTPROD`, and `I8MM` available through the selected ggml CPU backend.

## Benchmark Evidence

Primary evidence is a controlled five-repetition campaign on the phone, each
model measured in both modes with per-run device state captured:
[`artifacts/benchmark-statistical/analysis.md`](artifacts/benchmark-statistical/analysis.md).

Median of 5 runs per cell:

| Model | GGUF size | mmap tok/s | GimmeMoE stream tok/s | Stream/mmap | Stream TTFT | Stream RSS | Cache hit | File read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phi-mini-MoE-instruct Q4_K_M | 4.99 GB | 25.9492 | 2.9225 | 0.113x | 4,297 ms | 5,584 MB | 51.23% | 4.98 GB |
| Qwen1.5-MoE-A2.7B Q3_K_M | 7.44 GB | 0.7747 | 1.1151 | **1.440x** | 14,802 ms | 3,570 MB | 32.67% | 6.39 GB |
| Qwen3-30B-A3B Q4_K_M | 18.56 GB | 1.0091 | 0.5710 | 0.566x | 22,057 ms | 6,427 MB | 38.32% | 13.82 GB |

Physical expert streaming is **not** a general speedup over mmap. On this
device mmap was faster for Phi and Qwen3; streaming was faster for Qwen1.5,
where it also cut median major faults from 44,705 to 6,248 and reduced RSS.
The campaign is descriptive and does not establish a model-size crossover
point: architecture, quantization, thermal state and CPU frequency state all
differ between these samples.

Run-to-run variation on the streaming path was low: coefficient of variation
2.2% (Qwen3) and 3.5% (Phi) across 5 reps, with byte-identical output in every
rep.

`actual_file_bytes_read` is storage-reader traffic, not unique model bytes and
not proof of physical flash traffic. The 2 GiB value is the routed expert
cache, not total application RAM.

Single-run artifacts with full per-run telemetry:

- [`artifacts/benchmark-qwen3-30b/`](artifacts/benchmark-qwen3-30b/analysis.md)
- [`artifacts/benchmark-phi-mini-moe/`](artifacts/benchmark-phi-mini-moe/analysis.md)

Numbers in those two directories are single samples and differ from the medians
above; the campaign supersedes them.

The ARM microbenchmark is an expert-shaped standalone benchmark. It is separate from end-to-end LLM throughput and should not be presented as an LLM speedup.

## Architecture

```text
             GGUF / PHONE STORAGE
                      |
                cold experts
                      |
                 MoE router
                      |
             selected experts
                      |
             Expert Pager / LRU
                /           \
             HIT             MISS
              |               |
              |          storage pages
              \               /
               \             /
                ARM64 COMPUTE
                     |
        NEON / DOTPROD / I8MM / ...
                     |
                   TOKEN
```

llama.cpp owns model loading and math. GimmeMoE opens the same GGUF file, indexes routed expert byte ranges, listens to llama.cpp MoE routing callbacks, and uses a global byte-bounded LRU to load selected expert slices into owned virtual expert buffers. Dense/shared tensors remain on llama.cpp's normal mapping path.

The streamer does not change model bytes or routing decisions. `requested_expert_bytes` describes requested routed slices; `actual_file_bytes_read` describes bytes returned by the storage reader and is not a unique-flash-read measurement.

## Build

The inference dependency is llama.cpp, consumed as the submodule
`third_party/llama.cpp` and pinned at upstream commit
`8e7f22b67ef4667b4ddd50230771287f328cfb3f` (`gguf-v0.19.0-1352-g8e7f22b67`).
It is not vendored into this repository.

Clone with the submodule:

```powershell
git clone --recursive <repo-url>
```

If the repository was already cloned without `--recursive`:

```powershell
git submodule update --init --recursive
```

The pin must match, or the expert byte-range indexing is not guaranteed to
line up with the loader:

```powershell
git -C third_party/llama.cpp rev-parse HEAD
```

The pure host build and its unit tests do not need llama.cpp; the CMake
integration is guarded and is skipped when the submodule is absent. The
llama-linked build and the Android build do require it.

Host build:

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

llama-linked host build:

```powershell
cmake -S . -B build-llama -DARMMOE_WITH_LLAMA=ON
cmake --build build-llama --config Release
ctest --test-dir build-llama --output-on-failure
```

Android ARM64 build and APK:

```powershell
.\scripts\build-android.ps1
.\scripts\build-apk.ps1
.\scripts\install-apk.ps1
```

Stage a local GGUF model onto the phone:

```powershell
.\scripts\push-model.ps1 C:\path\Qwen1.5-MoE-A2.7B-Chat-Q3_K_M.gguf
```

The app scans:

```text
/sdcard/Android/data/com.armmoe.demo/files/models/
```

## CLI

Baseline:

```powershell
armmoe-cli -m model.gguf -p "2 + 2 =" -n 8 -c 256 -t 4 --json-telemetry
```

ARM Stream:

```powershell
armmoe-cli -m model.gguf -p "2 + 2 =" -n 8 -c 256 -t 4 --json-telemetry --stream --expert-cache-mb 1024
```

ARM feature check:

```powershell
armmoe-cli --arm-info
```

ARM expert-shaped microbenchmark:

```powershell
armmoe-cli --arm-bench
```

## Android App

The Android app is a one-screen Kotlin/Compose dashboard. It launches the packaged native CLI from `applicationInfo.nativeLibraryDir`, reads `@@` JSON telemetry lines from stdout, and shows:

- ARM feature badges.
- Selected model and mode.
- Prompt and generated output.
- Tokens/sec.
- Expert cache occupancy.
- Cache hit rate.
- Expert miss MB/token.
- RSS memory.
- ARM benchmark result.

## Additional Compatibility Work

- Preliminary compatibility adapters were implemented for Gemma 4, GLM-4.7-Flash and gpt-oss-20b, but those models were not fully validated on-device for this submission.
- Additional 12–18+ GB GGUF downloads were intentionally stopped because available development-device/phone storage was insufficient to retain and validate all artifacts.
- gpt-oss currently has separate routed bias tensors that require additional physical-streamer representation; storage was not its only unresolved issue.
- The current ARM microbenchmark result is standalone evidence for the expert-shaped kernel path, not an end-to-end generation speedup.
- The implementation intentionally avoids cache-aware routing, expert dropping, GPU/NPU paths, custom GGUF formats, and model conversion.
