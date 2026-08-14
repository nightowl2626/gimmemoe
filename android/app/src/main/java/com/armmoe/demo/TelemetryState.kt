package com.armmoe.demo

enum class MessageRole { USER, ASSISTANT }

enum class InferencePhase { LOADING, PREFILL, GENERATING, READY }

data class ChatMessage(
    val role: MessageRole,
    val text: String,
    val streaming: Boolean = false,
    val includeInHistory: Boolean = true,
)

data class TelemetryState(
    val mode: String = "ARM_STREAM",
    val modelPath: String = "",
    val modelPaths: List<String> = emptyList(),
    val prompt: String = "Explain in one sentence why the sky is blue.",
    val expertCacheMb: Int = 2048,
    val running: Boolean = false,
    val messages: List<ChatMessage> = emptyList(),
    val output: String = "",
    val tokensPerSecond: String = "0.00",
    val cacheHitRate: String = "0%",
    val cacheUsedMb: String = "-",
    val cacheCapacityMb: String = "-",
    val fileReadGb: String = "-",
    val ramGb: String = "-",
    val majorFaults: String = "-",
    val ttftMs: String = "-",
    val ioPct: String = "-",
    val modelSize: String = "",
    val modeLabel: String = "PHYSICAL_STREAM",
    val cpuKernel: String = "pending",
    val arm64: Boolean = false,
    val neon: Boolean = false,
    val dotprod: Boolean = false,
    val i8mm: Boolean = false,
    val sve: Boolean = false,
    val sme: Boolean = false,
    val benchResult: String = "",
    val status: String = "Select a model",
    val phase: InferencePhase = InferencePhase.READY
)
