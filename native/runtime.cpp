#include "runtime.h"

#include "arm_dotbench.h"
#include "arm_info.h"
#include "expert_cache.h"
#include "expert_index.h"
#include "moe_callback.h"
#include "moe_architecture.h"
#include "moe_pager.h"
#include "physical_streamer.h"
#include "telemetry.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <array>

#if defined(ARMMOE_WITH_LLAMA)
#include "llama.h"
#endif

namespace {
std::string requireValue(const std::vector<std::string> & args, size_t & i, const std::string & flag) {
    if (i + 1 >= args.size()) {
        throw std::invalid_argument("missing value for " + flag);
    }
    ++i;
    return args[i];
}

std::string jsonEscape(const std::string & text) {
    std::ostringstream out;
    for (char ch : text) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    out << "\\u00";
                    const char * hex = "0123456789abcdef";
                    out << hex[(ch >> 4) & 0x0f] << hex[ch & 0x0f];
                } else {
                    out << ch;
                }
        }
    }
    return out.str();
}

#if defined(ARMMOE_WITH_LLAMA)
std::string applyModelChatTemplate(const llama_model * model, const std::vector<ChatMessageOption> & messages) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr || *tmpl == '\0') {
        throw std::runtime_error("model does not provide an embedded chat template");
    }

    std::vector<llama_chat_message> chat;
    chat.reserve(messages.size());
    for (const ChatMessageOption & message : messages) {
        chat.push_back({message.role.c_str(), message.content.c_str()});
    }

    const int32_t required = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, nullptr, 0);
    if (required < 0) {
        throw std::runtime_error("llama.cpp could not apply the model chat template");
    }
    std::string formatted(static_cast<size_t>(required) + 1, '\0');
    if (required > 0 && llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, formatted.data(), required + 1) < 0) {
        throw std::runtime_error("llama.cpp failed to render the model chat template");
    }
    formatted.resize(static_cast<size_t>(required));
    return formatted;
}

std::string modelArchitecture(const llama_model * model) {
    char buffer[128] = {};
    const int32_t length = llama_model_meta_val_str(model, "general.architecture", buffer, sizeof(buffer));
    return length > 0 ? std::string(buffer, static_cast<size_t>(length)) : std::string();
}

void quietLlamaLog(ggml_log_level, const char *, void *) {}

std::string tokenToPiece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buffer(128);
    int n = llama_token_to_piece(vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    if (n < 0) {
        buffer.resize(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    }
    if (n < 0) {
        throw std::runtime_error("failed to convert token to text");
    }
    return std::string(buffer.data(), static_cast<size_t>(n));
}

std::string decodeBase64(const std::string & encoded) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::array<int, 256> values{};
    values.fill(-1);
    for (int i = 0; i < 64; ++i) values[static_cast<unsigned char>(alphabet[i])] = i;
    std::string decoded;
    int value = 0;
    int bits = -8;
    for (unsigned char ch : encoded) {
        if (ch == '=') break;
        if (values[ch] < 0) throw std::runtime_error("invalid base64 USER command");
        value = (value << 6) + values[ch];
        bits += 6;
        if (bits >= 0) {
            decoded.push_back(static_cast<char>((value >> bits) & 0xff));
            bits -= 8;
        }
    }
    return decoded;
}

std::string stripThinkBlocks(const std::string & text) {
    std::string clean;
    size_t cursor = 0;
    while (cursor < text.size()) {
        const size_t open = text.find("<think>", cursor);
        if (open == std::string::npos) {
            clean.append(text, cursor, std::string::npos);
            break;
        }
        clean.append(text, cursor, open - cursor);
        const size_t close = text.find("</think>", open + 7);
        if (close == std::string::npos) break;
        cursor = close + 8;
    }
    return clean;
}

struct RouterEvalState {
    MoeRoutingCallback * callback = nullptr;
    PhysicalExpertStreamer * physical_streamer = nullptr;
    const ExpertIndexMap * expert_index = nullptr;
    std::vector<uint8_t> scratch;
    std::unordered_map<int, std::unordered_set<int>> selected_experts_by_layer;
    std::unordered_set<int> pinned_layers;
    bool failed = false;
    std::string error;
};

struct TokenPerfSnapshot {
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t requested_expert_bytes = 0;
    uint64_t actual_file_bytes_read = 0;
    uint64_t expert_reads = 0;
    double expert_io_ms = 0.0;
    double expert_io_wall_ms = 0.0;
    double cache_lookup_ms = 0.0;
    double cache_eviction_ms = 0.0;
};

bool parseLayerWithPrefix(const char * name, const char * prefix, int & layer) {
    const size_t prefix_len = std::strlen(prefix);
    if (name == nullptr || std::strncmp(name, prefix, prefix_len) != 0) {
        return false;
    }
    const char * layer_text = name + prefix_len;
    if (*layer_text == '\0') {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(layer_text, &end, 10);
    if (end == layer_text || *end != '\0' || parsed < 0) {
        return false;
    }
    layer = static_cast<int>(parsed);
    return true;
}

bool parseTopkLayer(const char * name, int & layer) {
    return parseLayerWithPrefix(name, "ffn_moe_topk-", layer);
}

bool parseExpertComputeLayer(const char * name, int & layer) {
    static constexpr const char * prefixes[] = {
        "ffn_moe_gate-",
        "ffn_moe_up-",
        "ffn_moe_gate_up-",
        "ffn_moe_down-",
    };
    for (const char * prefix : prefixes) {
        if (parseLayerWithPrefix(name, prefix, layer)) {
            return true;
        }
    }
    return false;
}

bool captureTopkExperts(ggml_tensor * tensor, RouterEvalState & state, int layer) {
    if (tensor->type != GGML_TYPE_I32) {
        return true;
    }

    const size_t n_bytes = ggml_nbytes(tensor);
    const uint8_t * bytes = nullptr;
    if (ggml_backend_buffer_is_host(tensor->buffer)) {
        bytes = static_cast<const uint8_t *>(tensor->data);
    } else {
        state.scratch.resize(n_bytes);
        ggml_backend_tensor_get(tensor, state.scratch.data(), 0, n_bytes);
        bytes = state.scratch.data();
    }

    std::unordered_set<int> unique_experts;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    const size_t offset =
                        static_cast<size_t>(i0) * tensor->nb[0] +
                        static_cast<size_t>(i1) * tensor->nb[1] +
                        static_cast<size_t>(i2) * tensor->nb[2] +
                        static_cast<size_t>(i3) * tensor->nb[3];
                    int32_t expert = 0;
                    std::memcpy(&expert, bytes + offset, sizeof(expert));
                    if (expert >= 0) {
                        unique_experts.insert(expert);
                    }
                }
            }
        }
    }
    state.selected_experts_by_layer[layer] = std::move(unique_experts);
    return true;
}

bool ensureLayerExperts(RouterEvalState & state, int layer, bool pin) {
    const auto selected = state.selected_experts_by_layer.find(layer);
    if (selected == state.selected_experts_by_layer.end()) {
        state.failed = true;
        state.error = "expert compute reached before top-k experts were captured";
        return false;
    }

    if (state.physical_streamer != nullptr) {
        std::vector<ExpertKey> keys;
        keys.reserve(selected->second.size());
        for (int expert : selected->second) {
            keys.push_back(ExpertKey{layer, expert});
        }
        const bool ready = pin ? state.physical_streamer->pinResidentBatch(keys) : state.physical_streamer->ensureResidentBatch(keys);
        if (!ready) {
            state.failed = true;
            state.error = "failed to ensure physical expert resident";
            return false;
        }
        return true;
    }

    for (int expert : selected->second) {
        ExpertKey key{layer, expert};
        if (state.callback != nullptr && state.expert_index != nullptr) {
            const auto found = state.expert_index->find(key);
            if (found != state.expert_index->end()) {
                state.callback->onExpertSelected(found->second);
            }
        }
    }
    return true;
}

void unpinLayerExperts(RouterEvalState & state, int layer) {
    if (state.physical_streamer == nullptr) {
        return;
    }
    const auto selected = state.selected_experts_by_layer.find(layer);
    if (selected == state.selected_experts_by_layer.end()) {
        return;
    }
    for (int expert : selected->second) {
        state.physical_streamer->unpin(ExpertKey{layer, expert});
    }
    state.pinned_layers.erase(layer);
}

void unpinOtherLayers(RouterEvalState & state, int layer) {
    std::vector<int> to_unpin;
    for (int pinned_layer : state.pinned_layers) {
        if (pinned_layer != layer) {
            to_unpin.push_back(pinned_layer);
        }
    }
    for (int pinned_layer : to_unpin) {
        unpinLayerExperts(state, pinned_layer);
    }
}

bool pinLayerExperts(RouterEvalState & state, int layer) {
    if (state.pinned_layers.find(layer) != state.pinned_layers.end()) {
        return true;
    }
    unpinOtherLayers(state, layer);
    if (!ensureLayerExperts(state, layer, true)) {
        return false;
    }
    state.pinned_layers.insert(layer);
    return true;
}

void resetGraphRoutingState(RouterEvalState & state) {
    std::vector<int> to_unpin(state.pinned_layers.begin(), state.pinned_layers.end());
    for (int layer : to_unpin) {
        unpinLayerExperts(state, layer);
    }
    state.selected_experts_by_layer.clear();
    state.pinned_layers.clear();
}

bool moeRouterEvalCallback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * state = static_cast<RouterEvalState *>(user_data);
    if (state == nullptr || tensor == nullptr) {
        return true;
    }

    int layer = -1;
    if (state->physical_streamer != nullptr && parseExpertComputeLayer(tensor->name, layer)) {
        if (ask) {
            return pinLayerExperts(*state, layer);
        }
        return true;
    }

    if (!parseTopkLayer(tensor->name, layer)) {
        return false;
    }
    if (ask) {
        if (state->physical_streamer != nullptr) {
            state->selected_experts_by_layer.erase(layer);
        }
        return true;
    }
    if (!captureTopkExperts(tensor, *state, layer)) {
        return false;
    }
    if (state->physical_streamer == nullptr) {
        return ensureLayerExperts(*state, layer, false);
    }
    return true;
}

std::string pointerJson(const void * ptr) {
    std::ostringstream out;
    out << "\"0x" << std::hex << reinterpret_cast<uintptr_t>(ptr) << "\"";
    return out.str();
}

std::string projectionKindName(ProjectionKind kind) {
    switch (kind) {
        case ProjectionKind::Gate: return "gate";
        case ProjectionKind::Up: return "up";
        case ProjectionKind::Down: return "down";
        case ProjectionKind::GateUp: return "gate_up";
    }
    return "unknown";
}

std::string physicalMoeTelemetryJson(const PhysicalExpertStreamer & streamer, int decoded) {
    constexpr uint64_t mib = 1024ull * 1024ull;
    const auto cache_stats = streamer.cacheStats();
    const auto reader_stats = streamer.readerStats();
    const uint64_t total_accesses = cache_stats.cache_hits + cache_stats.cache_misses;
    const double hit_rate = total_accesses > 0 ? static_cast<double>(cache_stats.cache_hits) / static_cast<double>(total_accesses) : 0.0;
    const uint64_t miss_per_token = decoded > 0 ? reader_stats.requested_expert_bytes / static_cast<uint64_t>(decoded) : 0;
    std::ostringstream out;
    out << "{\"cache_used_mb\":" << (cache_stats.cache_resident_bytes / mib)
        << ",\"cache_capacity_mb\":" << (cache_stats.cache_capacity_bytes / mib)
        << ",\"cache_hit_rate\":" << hit_rate
        << ",\"miss_bytes_requested_mb_per_token\":" << (miss_per_token / mib)
        << ",\"cache_capacity_bytes\":" << cache_stats.cache_capacity_bytes
        << ",\"cache_resident_bytes\":" << cache_stats.cache_resident_bytes
        << ",\"cache_entries\":" << cache_stats.cache_entries
        << ",\"cache_hits\":" << cache_stats.cache_hits
        << ",\"cache_misses\":" << cache_stats.cache_misses
        << ",\"requested_expert_bytes\":" << reader_stats.requested_expert_bytes
        << ",\"actual_file_bytes_read\":" << reader_stats.actual_file_bytes_read
        << ",\"bytes_evicted\":" << cache_stats.bytes_evicted
        << ",\"expert_reads\":" << reader_stats.expert_reads
        << ",\"expert_io_total_ms\":" << reader_stats.read_wall_ms
        << ",\"io_threads\":" << cache_stats.io_threads
        << ",\"io_worker_threads_created\":" << cache_stats.io_worker_threads_created
        << ",\"io_jobs\":" << cache_stats.io_jobs
        << ",\"direct_buffer_allocations\":" << reader_stats.direct_buffer_allocations
        << ",\"direct_buffer_capacity_bytes\":" << reader_stats.direct_buffer_capacity_bytes
        << ",\"io_wall_ms\":" << cache_stats.io_wall_ms
        << ",\"expert_cache_lookup_total_ms\":" << cache_stats.lookup_wall_ms
        << ",\"expert_eviction_total_ms\":" << cache_stats.eviction_wall_ms
        << "}";
    return out.str();
}

TokenPerfSnapshot tokenPerfSnapshot(const PhysicalExpertStreamer & streamer) {
    const auto cache_stats = streamer.cacheStats();
    const auto reader_stats = streamer.readerStats();
    return {cache_stats.cache_hits,
            cache_stats.cache_misses,
            reader_stats.requested_expert_bytes,
            reader_stats.actual_file_bytes_read,
            reader_stats.expert_reads,
            reader_stats.read_wall_ms,
            cache_stats.io_wall_ms,
            cache_stats.lookup_wall_ms,
            cache_stats.eviction_wall_ms};
}

int runLlamaChatSession(const RuntimeOptions & options) {
    if (options.model_path.empty()) {
        std::cerr << "-m MODEL is required for chat session\n";
        return 2;
    }
    llama_log_set(quietLlamaLog, nullptr);
    std::cout.setf(std::ios::unitbuf);
    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.use_extra_bufts = true;
    const auto model_start = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(options.model_path.c_str(), model_params);
    if (model == nullptr) {
        std::cerr << "failed to load model: " << options.model_path << "\n";
        return 2;
    }
    const auto model_end = std::chrono::steady_clock::now();

    PhysicalExpertStreamer physical_streamer;
    std::string streamer_error;
    const auto streamer_start = model_end;
    if (!physical_streamer.initialize(model, options.model_path, options.expert_cache_mb * 1024ull * 1024ull, streamer_error)) {
        llama_model_free(model);
        std::cerr << "failed to initialize physical expert streamer: " << streamer_error << "\n";
        return 2;
    }
    const auto streamer_end = std::chrono::steady_clock::now();

    RouterEvalState router_state;
    router_state.physical_streamer = &physical_streamer;
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(options.context);
    ctx_params.n_batch = static_cast<uint32_t>(options.context);
    ctx_params.n_threads = options.threads;
    ctx_params.n_threads_batch = options.threads;
    ctx_params.no_perf = false;
    ctx_params.offload_kqv = false;
    ctx_params.op_offload = false;
    ctx_params.cb_eval = moeRouterEvalCallback;
    ctx_params.cb_eval_user_data = &router_state;
    auto createContext = [&]() { return llama_init_from_model(model, ctx_params); };
    llama_context * ctx = createContext();
    if (ctx == nullptr) {
        std::cout << "@@SESSION_ERROR {\"reason\":\"context_create_failed\",\"message\":\"failed to create chat session context\"}\n";
        physical_streamer.shutdown();
        llama_model_free(model);
        llama_backend_free();
        std::cerr << "failed to create chat session context\n";
        return 2;
    }
    const auto context_end = std::chrono::steady_clock::now();
    const auto elapsedMs = [](auto begin, auto end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const MoeModelFamily model_family = moeFamilyFromArchitecture(modelArchitecture(model));
    const char * chat_profile = model_family == MoeModelFamily::Qwen ? "qwen_chat" :
                                (model_family == MoeModelFamily::PhiMoe ? "phi_chat" : "generic_chat");
    const uint64_t model_size = std::filesystem::file_size(options.model_path);
    const bool qwen_chat_profile = model_family == MoeModelFamily::Qwen;
    std::cout << "@@ARM " << armInfoJson(detectArmInfo()) << "\n";
    std::cout << "@@LOAD {\"model\":\"" << jsonEscape(options.model_path)
              << "\",\"size_bytes\":" << model_size << ",\"mode\":\"PHYSICAL_STREAM\""
              << ",\"model_load_ms\":" << elapsedMs(model_start, model_end)
              << ",\"streamer_init_ms\":" << elapsedMs(streamer_start, streamer_end)
              << ",\"context_init_ms\":" << elapsedMs(streamer_end, context_end) << "}\n";
    std::cout << "@@SESSION_READY {\"model_load_ms\":" << elapsedMs(model_start, model_end)
              << ",\"streamer_init_ms\":" << elapsedMs(streamer_start, streamer_end)
              << ",\"context_init_ms\":" << elapsedMs(streamer_end, context_end)
              << ",\"cache_capacity_bytes\":" << options.expert_cache_mb * 1024ull * 1024ull
              << ",\"model_size_bytes\":" << model_size << "}\n";

    const std::string system_prompt = qwen_chat_profile
        ? "You are GimmeMoE, a helpful private assistant running locally on the user's device. Answer conversationally and concisely. /no_think"
        : "You are GimmeMoE, a helpful private assistant running locally on the user's device. Answer conversationally and concisely.";
    std::vector<ChatMessageOption> conversation = {{"system", system_prompt}};
    std::vector<llama_token> evaluated_tokens;
    int turn = 0;
    const int generation_reserve_tokens = std::max(0, options.tokens);
    const int safety_margin_tokens = std::min(16, std::max(0, options.context - generation_reserve_tokens));
    const int max_prompt_tokens = options.context - generation_reserve_tokens - safety_margin_tokens;
    auto resetContext = [&]() -> bool {
        llama_free(ctx);
        ctx = createContext();
        evaluated_tokens.clear();
        return ctx != nullptr;
    };

    std::string command;
    while (std::getline(std::cin, command)) {
        if (command == "QUIT") break;
        if (command == "RESET") {
            conversation.resize(1);
            if (!resetContext()) break;
            std::cout << "@@SESSION_RESET {\"model_warm\":true,\"streamer_warm\":true}\n";
            continue;
        }
        if (command.rfind("USER ", 0) != 0) {
            std::cerr << "unknown chat session command\n";
            continue;
        }

        std::string user_text;
        try {
            user_text = decodeBase64(command.substr(5));
        } catch (const std::exception & e) {
            std::cerr << e.what() << "\n";
            continue;
        }
        conversation.push_back({"user", user_text});
        size_t history_pairs_dropped = 0;
        bool history_truncated = false;
        std::string prompt;
        std::vector<llama_token> prompt_tokens;
        int n_prompt = 0;
        bool turn_error = false;
        while (true) {
            try {
                prompt = applyModelChatTemplate(model, conversation);
            } catch (const std::exception & e) {
                std::cout << "@@TURN_ERROR {\"turn\":" << (turn + 1)
                          << ",\"reason\":\"tokenize_failed\",\"message\":\""
                          << jsonEscape(e.what()) << "\"}\n";
                conversation.pop_back();
                turn_error = true;
                break;
            }
            n_prompt = -llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, true);
            if (n_prompt <= 0) {
                std::cout << "@@TURN_ERROR {\"turn\":" << (turn + 1)
                          << ",\"reason\":\"tokenize_failed\",\"message\":\"chat prompt tokenization failed\"}\n";
                conversation.pop_back();
                turn_error = true;
                break;
            }
            if (n_prompt <= max_prompt_tokens) {
                prompt_tokens.resize(static_cast<size_t>(n_prompt));
                if (llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), prompt_tokens.data(), n_prompt, true, true) < 0) {
                    std::cout << "@@TURN_ERROR {\"turn\":" << (turn + 1)
                              << ",\"reason\":\"tokenize_failed\",\"message\":\"chat prompt tokenization failed\"}\n";
                    conversation.pop_back();
                    turn_error = true;
                }
                break;
            }
            if (conversation.size() <= 2 || conversation[1].role != "user" || conversation[2].role != "assistant") {
                std::cout << "@@TURN_ERROR {\"turn\":" << (turn + 1)
                          << ",\"reason\":\"prompt_too_long\",\"message\":\"current message exceeds chat context\"}\n";
                conversation.pop_back();
                turn_error = true;
                break;
            }
            conversation.erase(conversation.begin() + 1, conversation.begin() + 3);
            ++history_pairs_dropped;
            history_truncated = true;
        }
        if (turn_error) {
            continue;
        }

        size_t cached_prefix = 0;
        while (cached_prefix < evaluated_tokens.size() && cached_prefix < prompt_tokens.size() && evaluated_tokens[cached_prefix] == prompt_tokens[cached_prefix]) ++cached_prefix;
        const bool context_reused = !history_truncated &&
                                    cached_prefix == evaluated_tokens.size() &&
                                    cached_prefix > 0 &&
                                    prompt_tokens.size() >= evaluated_tokens.size();
        const char * context_reset_reason = nullptr;
        const size_t evaluated_count_before_reset = evaluated_tokens.size();
        const size_t prompt_count_before_reset = prompt_tokens.size();
        const size_t common_prefix_before_reset = cached_prefix;
        const llama_token evaluated_mismatch_token = cached_prefix < evaluated_tokens.size() ? evaluated_tokens[cached_prefix] : -1;
        const llama_token prompt_mismatch_token = cached_prefix < prompt_tokens.size() ? prompt_tokens[cached_prefix] : -1;
        if (!context_reused) {
            const bool had_evaluated_context = !evaluated_tokens.empty();
            if (!resetContext()) {
                std::cout << "@@SESSION_ERROR {\"reason\":\"context_create_failed\",\"message\":\"failed to recreate chat context\"}\n";
                llama_free(ctx);
                physical_streamer.shutdown();
                llama_model_free(model);
                llama_backend_free();
                return 2;
            }
            cached_prefix = 0;
            context_reset_reason = history_truncated ? "history_truncated" : (had_evaluated_context ? "prefix_mismatch" : "initial_context");
        }
        ++turn;
        std::cout << "@@TURN_START {\"turn\":" << turn << ",\"model_warm\":true,\"streamer_warm\":true"
                  << ",\"prompt_tokens_total\":" << n_prompt
                  << ",\"cached_prefix_tokens\":" << cached_prefix
                  << ",\"new_prompt_tokens\":" << n_prompt - static_cast<int>(cached_prefix)
                  << ",\"context_reused\":" << (context_reused ? "true" : "false")
                  << ",\"context_capacity\":" << options.context
                  << ",\"generation_reserve_tokens\":" << generation_reserve_tokens
                  << ",\"safety_margin_tokens\":" << safety_margin_tokens
                  << ",\"history_pairs_dropped\":" << history_pairs_dropped
                  << ",\"chat_profile\":\"" << chat_profile << "\""
                  << ",\"context_reset_reason\":"
                  << (context_reset_reason ? std::string("\"") + context_reset_reason + "\"" : "null")
                  << "}\n";
        if (!context_reused && evaluated_count_before_reset > 0) {
            std::cout << "@@PREFIX_DEBUG {\"evaluated_tokens\":" << evaluated_count_before_reset
                      << ",\"rendered_prompt_tokens\":" << prompt_count_before_reset
                      << ",\"common_prefix\":" << common_prefix_before_reset
                      << ",\"first_mismatch_index\":" << common_prefix_before_reset
                      << ",\"evaluated_token\":" << evaluated_mismatch_token
                      << ",\"rendered_token\":" << prompt_mismatch_token << "}\n";
        }

        llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 128, 1.0f, 0.0f, 1.5f));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.8f, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

        const auto turn_start = std::chrono::steady_clock::now();
        std::vector<llama_token> batch_tokens(prompt_tokens.begin() + static_cast<ptrdiff_t>(cached_prefix), prompt_tokens.end());
        std::string raw_response;
        const char * finish_reason = "length";
        double ttft_ms = 0.0;
        double decode_ms_total = 0.0;
        int decoded = 0;
        TokenPerfSnapshot previous_stream_snapshot = tokenPerfSnapshot(physical_streamer);
        auto last_memory_heartbeat = std::chrono::steady_clock::now();
        for (int step = 0; step < options.tokens && !batch_tokens.empty(); ++step) {
            resetGraphRoutingState(router_state);
            const auto decode_start = std::chrono::steady_clock::now();
            llama_batch batch = llama_batch_get_one(batch_tokens.data(), static_cast<int32_t>(batch_tokens.size()));
            if (llama_decode(ctx, batch) != 0 || router_state.failed) {
                llama_sampler_free(sampler);
                std::cout << "@@SESSION_ERROR {\"reason\":\"decode_failed\",\"message\":\"llama decode failed during chat turn\"}\n";
                llama_free(ctx);
                physical_streamer.shutdown();
                llama_model_free(model);
                llama_backend_free();
                return 2;
            }
            evaluated_tokens.insert(evaluated_tokens.end(), batch_tokens.begin(), batch_tokens.end());
            const double decode_ms = elapsedMs(decode_start, std::chrono::steady_clock::now());
            if (step == 0) ttft_ms = elapsedMs(turn_start, std::chrono::steady_clock::now());
            else decode_ms_total += decode_ms;
            const auto memory_now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(memory_now - last_memory_heartbeat).count() >= 1.0) {
                std::cout << "@@MEM " << memoryTelemetryJson(readMemoryTelemetry()) << "\n";
                last_memory_heartbeat = memory_now;
            }
            const llama_token token = llama_sampler_sample(sampler, ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) {
                finish_reason = "eog";
                break;
            }
            const std::string piece = tokenToPiece(vocab, token);
            raw_response += piece;
            ++decoded;
            std::cout << "@@TOKEN {\"index\":" << decoded << ",\"text\":\"" << jsonEscape(piece) << "\",\"tok_s\":0}\n";
            const TokenPerfSnapshot current = tokenPerfSnapshot(physical_streamer);
            std::cout << "@@TOKEN_PERF {\"index\":" << decoded << ",\"decode_ms\":" << decode_ms
                      << ",\"expert_io_ms\":" << current.expert_io_ms - previous_stream_snapshot.expert_io_ms
                      << ",\"io_wall_ms\":" << current.expert_io_wall_ms - previous_stream_snapshot.expert_io_wall_ms
                      << ",\"expert_file_bytes\":" << current.actual_file_bytes_read - previous_stream_snapshot.actual_file_bytes_read
                      << ",\"cache_hits_delta\":" << current.cache_hits - previous_stream_snapshot.cache_hits
                      << ",\"cache_misses_delta\":" << current.cache_misses - previous_stream_snapshot.cache_misses << "}\n";
            previous_stream_snapshot = current;
            std::cout << "@@MOE " << physicalMoeTelemetryJson(physical_streamer, decoded) << "\n";
            batch_tokens.assign(1, token);
        }
        llama_sampler_free(sampler);
        // Native history must preserve the raw token-derived text. The Android
        // layer filters think blocks only for display/history shown to the user.
        conversation.push_back({"assistant", raw_response});
        std::cout << "@@FINISH {\"reason\":\"" << finish_reason << "\",\"generated_tokens\":" << decoded << "}\n";
        std::cout << "@@RUN_PERF {\"time_to_first_token_ms\":" << ttft_ms
                  << ",\"decode_total_ms\":" << decode_ms_total
                  << ",\"decode_tok_s\":" << (decode_ms_total > 0.0 && decoded > 1 ? (decoded - 1) / (decode_ms_total / 1000.0) : 0.0) << "}\n";
        std::cout << "@@MEM " << memoryTelemetryJson(readMemoryTelemetry()) << "\n";
    }
    llama_free(ctx);
    physical_streamer.shutdown();
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

std::string vectorJson(const std::vector<double> & values) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ",";
        }
        out << values[i];
    }
    out << "]";
    return out.str();
}

int runLlamaInference(const RuntimeOptions & options) {
    if (options.model_path.empty()) {
        std::cerr << "-m MODEL is required for inference\n";
        return 2;
    }

    if (options.json_telemetry) {
        llama_log_set(quietLlamaLog, nullptr);
        std::cout.setf(std::ios::unitbuf);
    }
    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.use_extra_bufts = true;

    const auto model_load_start = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(options.model_path.c_str(), model_params);
    if (model == nullptr) {
        std::cerr << "failed to load model: " << options.model_path << "\n";
        return 2;
    }

    std::string prompt = options.prompt;
    if (!options.chat_messages.empty()) {
        try {
            prompt = applyModelChatTemplate(model, options.chat_messages);
        } catch (const std::exception & e) {
            llama_model_free(model);
            std::cerr << "failed to build chat prompt: " << e.what() << "\n";
            return 2;
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const MoeModelFamily model_family = moeFamilyFromArchitecture(modelArchitecture(model));
    const char * chat_profile = model_family == MoeModelFamily::Qwen ? "qwen_chat" :
                                (model_family == MoeModelFamily::PhiMoe ? "phi_chat" : "generic_chat");
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        llama_model_free(model);
        std::cerr << "failed to tokenize prompt\n";
        return 2;
    }
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), prompt_tokens.data(), n_prompt, true, true) < 0) {
        llama_model_free(model);
        std::cerr << "failed to tokenize prompt\n";
        return 2;
    }

    ExpertCache cache(options.expert_cache_mb * 1024ull * 1024ull);
    MoePager pager;
    MoeRoutingCallback routing_callback(cache, pager);
    PhysicalExpertStreamer physical_streamer;
    RouterEvalState router_state;
    ExpertIndexMap expert_index;
    if (options.stream_advisory) {
        if (!pager.openModel(options.model_path)) {
            llama_model_free(model);
            std::cerr << "failed to open model for expert pager\n";
            return 2;
        }
        try {
            expert_index = buildGgufExpertIndex(options.model_path);
        } catch (const std::exception & e) {
            std::cerr << "failed to build expert index: " << e.what() << "\n";
        }
    }
    if (options.stream) {
        std::string error;
        if (!physical_streamer.initialize(model, options.model_path, options.expert_cache_mb * 1024ull * 1024ull, error)) {
            llama_model_free(model);
            std::cerr << "failed to initialize physical expert streamer: " << error << "\n";
            return 2;
        }
        for (size_t i = 0; i < physical_streamer.rebinds().size() && i < 5; ++i) {
            const auto & rebind = physical_streamer.rebinds()[i];
            std::cout << "@@REBIND {\"layer\":" << rebind.layer
                      << ",\"projection\":\"" << projectionKindName(rebind.kind)
                      << "\",\"original\":" << pointerJson(rebind.original)
                      << ",\"stream\":" << pointerJson(rebind.stream)
                      << ",\"bytes\":" << rebind.bytes << "}\n";
        }
        std::cout << "@@REBIND_SUMMARY {\"expert_tensor_rebound_count\":" << physical_streamer.rebinds().size() << "}\n";
        const auto & working_set = physical_streamer.workingSetEstimate();
        if (working_set.available && options.expert_cache_mb * 1024ull * 1024ull < working_set.token_expert_working_set_bytes) {
            std::cout << "@@WARN {\"message\":\"Expert cache is below one-token working set; LRU thrashing / zero hit rate is possible.\""
                      << ",\"token_expert_working_set_bytes\":" << working_set.token_expert_working_set_bytes
                      << ",\"cache_capacity_bytes\":" << (options.expert_cache_mb * 1024ull * 1024ull) << "}\n";
        }
    }
    const auto model_load_end = std::chrono::steady_clock::now();
    const double model_load_ms = std::chrono::duration<double, std::milli>(model_load_end - model_load_start).count();
    router_state.callback = options.stream_advisory ? &routing_callback : nullptr;
    router_state.physical_streamer = options.stream ? &physical_streamer : nullptr;
    router_state.expert_index = &expert_index;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(std::max(options.context, n_prompt + options.tokens));
    ctx_params.n_batch = static_cast<uint32_t>(std::max(1, n_prompt));
    ctx_params.n_threads = options.threads;
    ctx_params.n_threads_batch = options.threads;
    ctx_params.no_perf = false;
    ctx_params.offload_kqv = false;
    ctx_params.op_offload = false;
    if (options.stream || (options.stream_advisory && !expert_index.empty())) {
        ctx_params.cb_eval = moeRouterEvalCallback;
        ctx_params.cb_eval_user_data = &router_state;
    }

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        physical_streamer.shutdown();
        pager.close();
        llama_model_free(model);
        std::cerr << "failed to create llama context\n";
        return 2;
    }
    const auto context_load_end = std::chrono::steady_clock::now();
    const double context_init_ms = std::chrono::duration<double, std::milli>(context_load_end - model_load_end).count();

    const bool chat_mode = !options.chat_messages.empty();
    llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (chat_mode) {
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 128, 1.0f, 0.0f, 1.5f));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.8f, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    }

    const uint64_t model_size = std::filesystem::file_size(options.model_path);
    std::cout << "@@ARM " << armInfoJson(detectArmInfo()) << "\n";
    const char * mode = options.stream ? "PHYSICAL_STREAM" : (options.stream_advisory ? "STREAM_ADVISORY" : "BASELINE");
    const uint64_t expert_count = options.stream ? physical_streamer.rebinds().size() : expert_index.size();
    const auto working_set = options.stream ? physical_streamer.workingSetEstimate() : ExpertWorkingSetEstimate{};
    std::cout << "@@LOAD {\"model\":\"" << jsonEscape(options.model_path)
              << "\",\"size_bytes\":" << model_size
              << ",\"mode\":\"" << mode << "\""
              << ",\"expert_count\":" << expert_count
              << ",\"token_expert_working_set_bytes\":" << working_set.token_expert_working_set_bytes
              << ",\"experts_per_token\":" << working_set.experts_per_token
              << ",\"model_load_ms\":" << model_load_ms
              << ",\"context_init_ms\":" << context_init_ms << "}\n";
    if (chat_mode) {
        std::cout << "@@CHAT {\"messages\":" << options.chat_messages.size()
                  << ",\"prompt_tokens\":" << n_prompt
                  << ",\"context\":" << options.context
                  << ",\"thinking\":false,\"sampling\":\"" << chat_profile << "\"}\n";
    }

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), n_prompt);
    auto start = std::chrono::steady_clock::now();
    const auto first_decode_start = start;
    int decoded = 0;
    int token_index = 0;
    double time_to_first_token_ms = 0.0;
    double prompt_eval_ms = 0.0;
    double decode_total_ms = 0.0;
    std::vector<double> per_token_ms;
    std::vector<double> per_token_expert_io_ms;
    std::vector<double> per_token_file_bytes;
    const char * finish_reason = "length";
    TokenPerfSnapshot previous_stream_snapshot{};
    if (options.stream) {
        previous_stream_snapshot = tokenPerfSnapshot(physical_streamer);
    }

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + options.tokens;) {
        resetGraphRoutingState(router_state);
        const auto decode_start = std::chrono::steady_clock::now();
        if (llama_decode(ctx, batch) != 0) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            physical_streamer.shutdown();
            pager.close();
            llama_model_free(model);
            std::cerr << "llama_decode failed\n";
            return 2;
        }
        const auto decode_end = std::chrono::steady_clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
        if (router_state.failed) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            physical_streamer.shutdown();
            pager.close();
            llama_model_free(model);
            std::cerr << router_state.error << "\n";
            return 2;
        }
        n_pos += batch.n_tokens;

        llama_token token = llama_sampler_sample(sampler, ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            finish_reason = "eog";
            break;
        }
        const std::string piece = tokenToPiece(vocab, token);
        ++decoded;
        ++token_index;
        per_token_ms.push_back(decode_ms);
        if (token_index == 1) {
            prompt_eval_ms = decode_ms;
            time_to_first_token_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_decode_start).count();
        } else {
            decode_total_ms += decode_ms;
        }
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double tok_s = elapsed > 0.0 ? static_cast<double>(decoded) / elapsed : 0.0;
        std::cout << "@@TOKEN {\"index\":" << token_index
                  << ",\"text\":\"" << jsonEscape(piece)
                  << "\",\"tok_s\":" << tok_s << "}\n";
        if (options.stream) {
            const TokenPerfSnapshot current = tokenPerfSnapshot(physical_streamer);
            const double expert_io_delta = current.expert_io_ms - previous_stream_snapshot.expert_io_ms;
            const uint64_t file_bytes_delta = current.actual_file_bytes_read - previous_stream_snapshot.actual_file_bytes_read;
            per_token_expert_io_ms.push_back(expert_io_delta);
            per_token_file_bytes.push_back(static_cast<double>(file_bytes_delta));
            std::cout << "@@TOKEN_PERF {\"index\":" << token_index
                      << ",\"decode_ms\":" << decode_ms
                      << ",\"expert_io_ms\":" << expert_io_delta
                      << ",\"io_wall_ms\":" << (current.expert_io_wall_ms - previous_stream_snapshot.expert_io_wall_ms)
                      << ",\"expert_file_bytes\":" << file_bytes_delta
                      << ",\"cache_hits_delta\":" << (current.cache_hits - previous_stream_snapshot.cache_hits)
                      << ",\"cache_misses_delta\":" << (current.cache_misses - previous_stream_snapshot.cache_misses)
                      << ",\"expert_io_calls_delta\":" << (current.expert_reads - previous_stream_snapshot.expert_reads)
                      << ",\"expert_cache_lookup_ms\":" << (current.cache_lookup_ms - previous_stream_snapshot.cache_lookup_ms)
                      << ",\"expert_eviction_ms\":" << (current.cache_eviction_ms - previous_stream_snapshot.cache_eviction_ms)
                      << ",\"llama_decode_wall_ms\":" << decode_ms << "}\n";
            previous_stream_snapshot = current;
            std::cout << "@@MOE " << physicalMoeTelemetryJson(physical_streamer, decoded) << "\n";
        } else {
            std::cout << "@@TOKEN_PERF {\"index\":" << token_index
                      << ",\"decode_ms\":" << decode_ms
                      << ",\"llama_decode_wall_ms\":" << decode_ms << "}\n";
        }
        if (!options.stream && options.stream_advisory) {
            const uint64_t per_token = decoded > 0 ? pager.stats().expert_miss_bytes_requested / static_cast<uint64_t>(decoded) : 0;
            std::cout << "@@MOE " << moeTelemetryJson(cache.usedBytes(), cache.capacityBytes(), cache.hitRate(), per_token) << "\n";
        }
        std::cout.flush();
        batch = llama_batch_get_one(&token, 1);
    }

    std::cout << "@@FINISH {\"reason\":\"" << finish_reason
              << "\",\"generated_tokens\":" << decoded << "}\n";
    const double mean_decode_ms = decoded > 1 ? decode_total_ms / static_cast<double>(decoded - 1) : 0.0;
    const double decode_tok_s = decode_total_ms > 0.0 && decoded > 1 ? static_cast<double>(decoded - 1) / (decode_total_ms / 1000.0) : 0.0;
    std::cout << "@@RUN_PERF {\"model_load_ms\":" << model_load_ms
              << ",\"context_init_ms\":" << context_init_ms
              << ",\"time_to_first_token_ms\":" << time_to_first_token_ms
              << ",\"prompt_eval_ms\":" << prompt_eval_ms
              << ",\"decode_total_ms\":" << decode_total_ms
              << ",\"decode_tok_s\":" << decode_tok_s
              << ",\"mean_decode_ms_per_token\":" << mean_decode_ms
              << ",\"per_token_ms\":" << vectorJson(per_token_ms);
    if (options.stream) {
        std::cout << ",\"per_token_expert_io_ms\":" << vectorJson(per_token_expert_io_ms)
                  << ",\"per_token_file_bytes\":" << vectorJson(per_token_file_bytes);
    }
    std::cout << "}\n";

    std::cout << "@@MEM " << memoryTelemetryJson(readMemoryTelemetry()) << "\n";
    llama_sampler_free(sampler);
    llama_free(ctx);
    physical_streamer.shutdown();
    pager.close();
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
#endif
}

RuntimeOptions parseRuntimeOptions(const std::vector<std::string> & args) {
    RuntimeOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & arg = args[i];
        if (arg == "-m") {
            options.model_path = requireValue(args, i, arg);
        } else if (arg == "-p") {
            options.prompt = requireValue(args, i, arg);
        } else if (arg == "-n") {
            options.tokens = std::stoi(requireValue(args, i, arg));
        } else if (arg == "-c") {
            options.context = std::stoi(requireValue(args, i, arg));
        } else if (arg == "-t") {
            options.threads = std::stoi(requireValue(args, i, arg));
        } else if (arg == "--expert-cache-mb") {
            options.expert_cache_mb = static_cast<uint64_t>(std::stoull(requireValue(args, i, arg)));
        } else if (arg == "--stream") {
            options.stream = true;
        } else if (arg == "--stream-advisory") {
            options.stream_advisory = true;
        } else if (arg == "--json-telemetry") {
            options.json_telemetry = true;
        } else if (arg == "--arm-info") {
            options.arm_info = true;
        } else if (arg == "--arm-bench") {
            options.arm_bench = true;
        } else if (arg == "--dump-experts") {
            options.dump_experts = true;
        } else if (arg == "--chat-session") {
            options.chat_session = true;
        } else if (arg == "--chat-system") {
            options.chat_messages.push_back({"system", requireValue(args, i, arg)});
        } else if (arg == "--chat-user") {
            options.chat_messages.push_back({"user", requireValue(args, i, arg)});
        } else if (arg == "--chat-assistant") {
            options.chat_messages.push_back({"assistant", requireValue(args, i, arg)});
        }
    }
    return options;
}

std::string moeTelemetryJson(uint64_t cache_used_bytes, uint64_t cache_capacity_bytes, double cache_hit_rate, uint64_t miss_bytes_requested_per_token) {
    constexpr uint64_t mib = 1024ull * 1024ull;
    std::ostringstream out;
    out << "{\"cache_used_mb\":" << (cache_used_bytes / mib)
        << ",\"cache_capacity_mb\":" << (cache_capacity_bytes / mib)
        << ",\"cache_hit_rate\":" << cache_hit_rate
        << ",\"miss_bytes_requested_mb_per_token\":" << (miss_bytes_requested_per_token / mib) << "}";
    return out.str();
}

int runArmMoeCli(const std::vector<std::string> & args) {
    RuntimeOptions options = parseRuntimeOptions(args);
    if (options.arm_info) {
#if defined(ARMMOE_WITH_LLAMA)
        llama_log_set(quietLlamaLog, nullptr);
        ggml_backend_load_all();
#endif
        std::cout << "@@ARM " << armInfoJson(detectArmInfo()) << "\n";
#if defined(ARMMOE_WITH_LLAMA)
        llama_backend_free();
#endif
        return 0;
    }
    if (options.arm_bench) {
        std::cout << "@@ARM " << runArmDotBenchJson() << "\n";
        return 0;
    }
    if (options.dump_experts) {
        if (options.model_path.empty()) {
            std::cerr << "--dump-experts requires -m MODEL\n";
            return 2;
        }
        try {
            ExpertIndexMap index = buildGgufExpertIndex(options.model_path);
            uint64_t total_expert_bytes = 0;
            uint64_t bytes_per_expert = 0;
            int max_layer = -1;
            int max_expert = -1;
            for (const auto & item : index) {
                total_expert_bytes += item.second.total_bytes;
                bytes_per_expert = item.second.total_bytes;
                max_layer = std::max(max_layer, item.first.layer);
                max_expert = std::max(max_expert, item.first.expert);
            }
            std::cout << "model " << options.model_path << "\n";
            std::cout << "layer count " << (max_layer + 1) << "\n";
            std::cout << "expert count " << (max_expert + 1) << "\n";
            std::cout << "bytes/expert " << bytes_per_expert << "\n";
            std::cout << "total expert bytes " << total_expert_bytes << "\n";
            int shown = 0;
            for (const auto & item : index) {
                if (shown++ == 5) {
                    break;
                }
                std::cout << "expert " << item.first.layer << ":" << item.first.expert
                          << " ranges " << item.second.ranges.size()
                          << " bytes " << item.second.total_bytes << "\n";
            }
            return 0;
        } catch (const std::exception & e) {
            std::cerr << e.what() << "\n";
            return 2;
        }
    }

#if defined(ARMMOE_WITH_LLAMA)
    if (options.chat_session) {
        return runLlamaChatSession(options);
    }
    return runLlamaInference(options);
#else
    std::cerr << "inference requires configuring with -DARMMOE_WITH_LLAMA=ON\n";
    return 2;
#endif
}
