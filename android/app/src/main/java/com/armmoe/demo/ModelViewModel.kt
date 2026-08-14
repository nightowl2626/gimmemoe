package com.armmoe.demo

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import android.os.SystemClock
import java.util.ArrayDeque

class ModelViewModel(application: Application) : AndroidViewModel(application) {
    private val native = NativeProcess(application.applicationContext)

    var state by mutableStateOf(TelemetryState())
        private set

    private val thinkFilter = QwenThinkFilter()
    private val filterLock = Any()
    private val typingLock = Any()
    private val pendingVisible = StringBuilder()
    private val currentCleanAssistantText = StringBuilder()
    private var typingJob: Job? = null
    private var generationId = 0L
    private var lastVisibleChunkTimeMs = 0L
    private var estimatedChunkGapMs = 0.0
    private var sessionReady = false
    private var pendingSessionUser: String? = null
    private var ttftTimerJob: Job? = null
    private var turnSubmitAtMs = 0L
    private var firstTokenSeen = false
    private val tokenArrivalTimes = ArrayDeque<Long>()
    private val ioWaitSamples = ArrayDeque<Double>()
    private var cumulativeFileReadBytes: Long? = null
    private var turnFileReadBaselineBytes: Long? = null
    fun discoverModels(): List<String> = native.models().map { it.absolutePath }

    fun setMode(mode: String) {
        state = state.copy(mode = "ARM_STREAM")
    }

    fun setModels(paths: List<String>) {
        val preferred = paths.firstOrNull { it.contains("Qwen3-30B-A3B", ignoreCase = true) } ?: paths.firstOrNull().orEmpty()
        val selected = state.modelPath.takeIf { it.isNotEmpty() && paths.contains(it) } ?: preferred
        if (state.modelPath.isNotEmpty() && state.modelPath != selected) {
            native.stop()
            sessionReady = false
            pendingSessionUser = null
        }
        val nextStatus = when {
            selected.isEmpty() -> "Choose a model"
            state.running || sessionReady -> state.status
            else -> "Ready"
        }
        state = state.copy(modelPaths = paths, modelPath = selected, status = nextStatus)
    }

    fun setModel(path: String) {
        if (path != state.modelPath) {
            native.stop()
            sessionReady = false
            pendingSessionUser = null
        }
        state = state.copy(modelPath = path, status = if (path.isEmpty()) "Choose a model" else "Ready")
    }

    override fun onCleared() {
        ttftTimerJob?.cancel()
        native.stop()
        super.onCleared()
    }

    fun setExpertCacheMb(mb: Int) {
        state = state.copy(expertCacheMb = 2048)
    }

    fun setPrompt(prompt: String) {
        state = state.copy(prompt = prompt)
    }

    fun startGeneration() {
        val userText = state.prompt.trim()
        if (state.modelPath.isEmpty()) {
            state = state.copy(status = "No GGUF model found")
            return
        }
        if (userText.isEmpty()) {
            return
        }
        val modelPath = state.modelPath
        generationId += 1
        val currentGeneration = generationId
        synchronized(filterLock) { thinkFilter.reset() }
        currentCleanAssistantText.clear()
        ttftTimerJob?.cancel()
        turnSubmitAtMs = 0L
        firstTokenSeen = false
        tokenArrivalTimes.clear()
        ioWaitSamples.clear()
        turnFileReadBaselineBytes = cumulativeFileReadBytes
        lastVisibleChunkTimeMs = 0L
        estimatedChunkGapMs = 0.0
        synchronized(typingLock) {
            pendingVisible.clear()
            typingJob?.cancel()
            typingJob = null
        }
        val userMessage = ChatMessage(MessageRole.USER, userText)
        val assistantMessage = ChatMessage(MessageRole.ASSISTANT, "", streaming = true)
        state = state.copy(
            prompt = "",
            running = true,
            mode = "ARM_STREAM",
            messages = state.messages + userMessage + assistantMessage,
            output = "",
            status = "Thinking",
            phase = if (sessionReady && native.isChatSessionAlive()) InferencePhase.PREFILL else InferencePhase.LOADING,
            tokensPerSecond = "0.00",
            cacheHitRate = if (state.mode == "ARM_STREAM") "0%" else "-",
            cacheUsedMb = if (state.mode == "ARM_STREAM") "0" else "-",
            cacheCapacityMb = if (state.mode == "ARM_STREAM") state.expertCacheMb.toString() else "-",
            fileReadGb = if (state.mode == "ARM_STREAM") "0.0" else "-",
            majorFaults = "-",
            ttftMs = "-",
            ioPct = "-"
        )
        if (sessionReady && native.isChatSessionAlive()) {
            if (!native.sendUserMessage(userText)) {
                sessionReady = false
                pendingSessionUser = null
                completeAssistant("Session stopped")
                return
            }
            startLiveTurnTimers()
            state = state.copy(status = "Thinking")
            return
        }

        sessionReady = false
        pendingSessionUser = userText
        state = state.copy(status = "Loading model")
        val args = listOf("-m", modelPath, "-n", "128", "-c", "2048", "-t", "4", "--json-telemetry", "--stream", "--expert-cache-mb", "2048", "--chat-session")
        native.startChatSession(args, { line ->
            viewModelScope.launch { handleLine(line) }
        }) { code ->
            viewModelScope.launch { handleSessionExit(code) }
        }
    }

    fun runBench() {
        sessionReady = false
        state = state.copy(benchResult = "Running benchmark")
        native.start(listOf("--arm-bench"), { line ->
            viewModelScope.launch { handleLine(line) }
        }) { code ->
            viewModelScope.launch {
                if (code != 0) state = state.copy(benchResult = "Benchmark failed: $code")
            }
        }
    }

    fun stop() {
        ttftTimerJob?.cancel()
        native.stop()
        sessionReady = false
        pendingSessionUser = null
        generationId += 1
        val tail = synchronized(filterLock) { thinkFilter.finish() }
        if (tail.isNotEmpty()) {
            appendCanonicalText(tail)
        }
        synchronized(typingLock) {
            pendingVisible.clear()
            typingJob?.cancel()
            typingJob = null
        }
        completeAssistant("Ready")
    }

    private fun handleLine(line: String) {
        when {
            line.startsWith("@@ARM ") -> handleArm(JSONObject(line.removePrefix("@@ARM ")))
            line.startsWith("@@LOAD ") -> handleLoad(JSONObject(line.removePrefix("@@LOAD ")))
            line.startsWith("@@TOKEN ") -> handleToken(JSONObject(line.removePrefix("@@TOKEN ")))
            line.startsWith("@@TOKEN_PERF ") -> handleTokenPerf(JSONObject(line.removePrefix("@@TOKEN_PERF ")))
            line.startsWith("@@RUN_PERF ") -> handleRunPerf(JSONObject(line.removePrefix("@@RUN_PERF ")))
            line.startsWith("@@SESSION_READY ") -> handleSessionReady(JSONObject(line.removePrefix("@@SESSION_READY ")))
            line.startsWith("@@TURN_ERROR ") -> handleTurnError(JSONObject(line.removePrefix("@@TURN_ERROR ")))
            line.startsWith("@@SESSION_ERROR ") -> handleSessionError(JSONObject(line.removePrefix("@@SESSION_ERROR ")))
            line.startsWith("@@FINISH ") -> handleFinish(JSONObject(line.removePrefix("@@FINISH ")))
            line.startsWith("@@MOE ") -> handleMoe(JSONObject(line.removePrefix("@@MOE ")))
            line.startsWith("@@MEM ") -> handleMem(JSONObject(line.removePrefix("@@MEM ")))
            else -> state = state.copy(output = (state.output + line + "\n").takeLast(8000))
        }
    }

    private fun handleArm(json: JSONObject) {
        if (json.optString("event") == "arm_bench") {
            val speedup = json.optDouble("speedup", 0.0)
            state = state.copy(benchResult = "${json.optString("kernel")} ${"%.2f".format(speedup)}x vs scalar")
        } else {
            state = state.copy(
                arm64 = json.optString("architecture").contains("arm", ignoreCase = true),
                neon = json.optBoolean("neon"),
                dotprod = json.optBoolean("dotprod"),
                i8mm = json.optBoolean("i8mm"),
                sve = json.optBoolean("sve"),
                sme = json.optBoolean("sme"),
                cpuKernel = when {
                    json.optBoolean("i8mm") -> "I8MM"
                    json.optBoolean("dotprod") -> "DotProd"
                    json.optBoolean("neon") -> "NEON"
                    else -> "CPU"
                }
            )
        }
    }

    private fun handleToken(json: JSONObject) {
        val now = SystemClock.uptimeMillis()
        val firstTokenForTurn = !firstTokenSeen
        if (firstTokenForTurn) {
            firstTokenSeen = true
            ttftTimerJob?.cancel()
        }
        tokenArrivalTimes.addLast(now)
        while (tokenArrivalTimes.size > 8) tokenArrivalTimes.removeFirst()
        val rollingTokS = if (tokenArrivalTimes.size >= 2) {
            val elapsedMs = (tokenArrivalTimes.peekLast() ?: now) - (tokenArrivalTimes.peekFirst() ?: now)
            if (elapsedMs > 0) (tokenArrivalTimes.size - 1) / (elapsedMs / 1000.0) else 0.0
        } else 0.0
        val text = synchronized(filterLock) { thinkFilter.consume(json.optString("text")) }
        if (text.isNotEmpty()) {
            appendCanonicalText(text)
            enqueueVisible(text, generationId)
        }
        state = state.copy(
            output = currentCleanAssistantText.toString(),
            tokensPerSecond = if (rollingTokS > 0.0) "%.2f".format(rollingTokS) else state.tokensPerSecond,
            phase = InferencePhase.GENERATING,
            ttftMs = if (firstTokenForTurn && turnSubmitAtMs > 0L) {
                (now - turnSubmitAtMs).toString()
            } else {
                state.ttftMs
            }
        )
    }

    private fun handleSessionReady(json: JSONObject) {
        sessionReady = true
        state = state.copy(
            status = if (pendingSessionUser == null) "Ready" else "Thinking",
            phase = if (pendingSessionUser == null) InferencePhase.READY else InferencePhase.LOADING
        )
        pendingSessionUser?.let { text ->
            pendingSessionUser = null
            if (!native.sendUserMessage(text)) {
                sessionReady = false
                completeAssistant("Session stopped")
            } else {
                state = state.copy(phase = InferencePhase.PREFILL)
                startLiveTurnTimers()
            }
        }
    }

    private fun startLiveTurnTimers() {
        ttftTimerJob?.cancel()
        turnSubmitAtMs = SystemClock.uptimeMillis()
        firstTokenSeen = false
        ttftTimerJob = viewModelScope.launch {
            while (isActive && !firstTokenSeen) {
                val elapsed = SystemClock.uptimeMillis() - turnSubmitAtMs
                if (state.phase == InferencePhase.PREFILL) {
                    state = state.copy(ttftMs = elapsed.toString())
                }
                delay(100)
            }
        }
    }

    private fun appendCanonicalText(text: String) {
        currentCleanAssistantText.append(text)
    }

    private fun enqueueVisible(text: String, id: Long) {
        synchronized(typingLock) {
            if (id != generationId) return
            val now = SystemClock.uptimeMillis()
            if (lastVisibleChunkTimeMs != 0L) {
                val gap = (now - lastVisibleChunkTimeMs).toDouble()
                estimatedChunkGapMs = if (estimatedChunkGapMs == 0.0) gap else {
                    estimatedChunkGapMs * 0.7 + gap * 0.3
                }
            }
            lastVisibleChunkTimeMs = now
            pendingVisible.append(text)
            if (typingJob?.isActive != true) {
                typingJob = viewModelScope.launch {
                    while (isActive) {
                        val next = synchronized(typingLock) {
                            if (pendingVisible.isEmpty()) {
                                ""
                            } else {
                                val count = if (pendingVisible.length > 120) 4 else 1
                                val result = pendingVisible.substring(0, minOf(count, pendingVisible.length))
                                pendingVisible.delete(0, result.length)
                                result
                            }
                        }
                        if (next.isEmpty()) break
                        appendAssistantText(next)
                        val pendingLength = synchronized(typingLock) { pendingVisible.length }
                        delay(nextTypingDelayMs(pendingLength))
                    }
                }
            }
        }
    }

    private fun nextTypingDelayMs(pendingLength: Int): Long {
        if (pendingLength == 0) return 0L
        if (pendingLength > 200) return 10L
        if (pendingLength > 120) return 15L
        val estimatedGap = estimatedChunkGapMs.takeIf { it > 0.0 } ?: 80.0
        val target = estimatedGap / pendingLength.toDouble()
        return when {
            pendingLength > 60 -> minOf(target, 35.0).toLong().coerceAtLeast(15L)
            else -> target.toLong().coerceIn(25L, 240L)
        }
    }

    private fun appendAssistantText(text: String) {
        if (text.isEmpty()) return
        state = state.copy(
            messages = state.messages.mapIndexed { index, message ->
                if (index == state.messages.lastIndex && message.role == MessageRole.ASSISTANT) {
                    message.copy(text = message.text + text)
                } else {
                    message
                }
            }
        )
    }

    private fun completeAssistant(status: String) {
        ttftTimerJob?.cancel()
        state = state.copy(
            running = false,
            status = status,
            phase = InferencePhase.READY,
            messages = state.messages.mapIndexed { index, message ->
                if (index == state.messages.lastIndex && message.role == MessageRole.ASSISTANT) {
                    message.copy(text = currentCleanAssistantText.toString(), streaming = false)
                } else message
            }
        )
    }

    private fun handleLoad(json: JSONObject) {
        state = state.copy(
            modelSize = formatGb(json.optLong("size_bytes", 0)),
            modeLabel = json.optString("mode", state.mode)
        )
    }

    private fun handleTokenPerf(json: JSONObject) {
        val ioMs = json.optDouble("io_wall_ms", 0.0)
        val decodeMs = json.optDouble("decode_ms", 0.0)
        if (decodeMs <= 0.0 || state.mode != "ARM_STREAM") return
        ioWaitSamples.addLast((ioMs / decodeMs).coerceIn(0.0, 1.0))
        while (ioWaitSamples.size > 6) ioWaitSamples.removeFirst()
        val average = ioWaitSamples.average()
        state = state.copy(ioPct = "${(average * 100.0).toInt().coerceIn(0, 100)}%")
    }

    private fun handleRunPerf(json: JSONObject) {
        ttftTimerJob?.cancel()
        val authoritativeTokS = json.optDouble("decode_tok_s", 0.0)
        val authoritativeTtft = json.optDouble("time_to_first_token_ms", 0.0)
        state = state.copy(
            tokensPerSecond = if (authoritativeTokS > 0.0) "%.2f".format(authoritativeTokS) else state.tokensPerSecond,
            ttftMs = if (!firstTokenSeen && authoritativeTtft > 0.0) {
                "%.0f".format(authoritativeTtft)
            } else {
                state.ttftMs
            }
        )
    }

    private fun handleFinish(json: JSONObject) {
        val generated = json.optInt("generated_tokens", 0)
        if (generated > 0 && currentCleanAssistantText.isEmpty()) {
            state = state.copy(output = (state.output + "hidden_only_output=true generated_tokens=$generated\n").takeLast(8000))
        }
        if (sessionReady) {
            completeAssistant("Ready")
        }
    }

    private fun handleTurnError(json: JSONObject) {
        val reason = json.optString("reason", "turn_error")
        val message = json.optString("message", reason)
        state = state.copy(output = (state.output + "TURN_ERROR: $reason $message\n").takeLast(8000))
        completeAssistant(reason)
    }

    private fun handleSessionError(json: JSONObject) {
        val reason = json.optString("reason", "session_error")
        val message = json.optString("message", reason)
        sessionReady = false
        pendingSessionUser = null
        state = state.copy(output = (state.output + "SESSION_ERROR: $reason $message\n").takeLast(8000))
        finishCurrentAssistant("Session stopped")
    }

    private fun handleSessionExit(code: Int) {
        sessionReady = false
        pendingSessionUser = null
        if (state.running) {
            finishCurrentAssistant("Session stopped")
        } else {
            state = state.copy(status = if (code == 0) "Session stopped" else "Generation failed")
        }
    }

    private fun handleMoe(json: JSONObject) {
        val hitRate = json.optDouble("cache_hit_rate", 0.0) * 100.0
        val cumulative = json.optLong("actual_file_bytes_read", 0L)
        cumulativeFileReadBytes = cumulative
        if (turnFileReadBaselineBytes == null) turnFileReadBaselineBytes = cumulative
        val turnRead = (cumulative - (turnFileReadBaselineBytes ?: cumulative)).coerceAtLeast(0L)
        state = state.copy(
            cacheUsedMb = json.optLong("cache_used_mb").toString(),
            cacheCapacityMb = json.optLong("cache_capacity_mb").toString(),
            cacheHitRate = "${hitRate.toInt()}%",
            fileReadGb = formatGb(turnRead)
        )
    }

    private fun finishCurrentAssistant(status: String) {
        val tail = synchronized(filterLock) { thinkFilter.finish() }
        if (tail.isNotEmpty()) appendCanonicalText(tail)
        synchronized(typingLock) {
            pendingVisible.clear()
            typingJob?.cancel()
            typingJob = null
        }
        completeAssistant(status)
    }

    private fun handleMem(json: JSONObject) {
        state = state.copy(
            ramGb = "%.1f".format(json.optDouble("rss_mb", 0.0) / 1024.0),
            majorFaults = json.optLong("major_faults", -1).takeIf { it >= 0 }?.toString() ?: state.majorFaults
        )
    }

    private fun formatGb(bytes: Long): String {
        return "%.1f".format(bytes.toDouble() / 1_073_741_824.0)
    }
}
