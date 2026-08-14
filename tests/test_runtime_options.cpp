#include "runtime.h"

static int require(bool condition) {
    return condition ? 0 : 1;
}

int main() {
    RuntimeOptions options = parseRuntimeOptions({
        "-m", "model.gguf",
        "-p", "Hello ARM",
        "-n", "8",
        "-c", "512",
        "-t", "6",
        "--stream",
        "--stream-advisory",
        "--expert-cache-mb", "2048",
        "--json-telemetry",
        "--dump-experts",
        "--chat-system", "You are local",
        "--chat-user", "First question",
        "--chat-assistant", "First answer",
    });

    if (require(options.model_path == "model.gguf")) return 1;
    if (require(options.prompt == "Hello ARM")) return 1;
    if (require(options.tokens == 8)) return 1;
    if (require(options.context == 512)) return 1;
    if (require(options.threads == 6)) return 1;
    if (require(options.stream)) return 1;
    if (require(options.stream_advisory)) return 1;
    if (require(options.expert_cache_mb == 2048)) return 1;
    if (require(options.json_telemetry)) return 1;
    if (require(options.dump_experts)) return 1;
    if (require(options.chat_messages.size() == 3)) return 1;
    if (require(options.chat_messages[0].role == "system" && options.chat_messages[0].content == "You are local")) return 1;
    if (require(options.chat_messages[1].role == "user" && options.chat_messages[1].content == "First question")) return 1;
    if (require(options.chat_messages[2].role == "assistant" && options.chat_messages[2].content == "First answer")) return 1;

    RuntimeOptions defaults = parseRuntimeOptions({});
    if (require(defaults.prompt == "Hello")) return 1;
    if (require(defaults.tokens == 16)) return 1;
    if (require(defaults.context == 256)) return 1;
    if (require(defaults.threads == 4)) return 1;
    if (require(defaults.expert_cache_mb == 2048)) return 1;
    return 0;
}
