# ArmMoE Architecture

ArmMoE keeps llama.cpp as the owner of model loading and math. The storage-aware path opens the same GGUF model file and issues page-cache residency hints for routed MoE expert byte ranges.

The MVP data path is:

1. llama.cpp mmap-loads the GGUF model.
2. `ExpertIndex` maps `(layer, expert)` keys to GGUF file ranges.
3. llama.cpp eval callbacks report selected expert ids.
4. `ExpertCache` maintains a global byte-bounded LRU working set.
5. `MoePager` prefetches admitted experts and advises evicted experts cold.
6. Telemetry reports requested expert bytes, cache occupancy, hit rate, memory, and ARM feature data.

The pager must not change routing decisions or model bytes, so baseline and stream modes should produce identical deterministic token sequences.
