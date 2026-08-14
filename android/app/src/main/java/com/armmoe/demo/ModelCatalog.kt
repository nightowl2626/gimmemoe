package com.armmoe.demo

enum class ModelCompatibilityStatus { TESTED, EXPERIMENTAL }

data class ModelCatalogEntry(
    val id: String,
    val displayName: String,
    val publisher: String,
    val architecture: String,
    val totalParamsB: Double,
    val activeParamsB: Double,
    val quantization: String,
    val filename: String,
    val downloadUrl: String,
    val expectedBytes: Long,
    val sha256: String,
    val licenseLabel: String,
    val recommendedCacheMb: Int = 2048,
    val compatibilityStatus: ModelCompatibilityStatus,
)

object ModelCatalog {
    private const val HF = "https://huggingface.co"

    val entries: List<ModelCatalogEntry> = listOf(
        ModelCatalogEntry(
            id = "qwen3-30b-a3b-q4_k_m",
            displayName = "Qwen3 30B-A3B",
            publisher = "Qwen",
            architecture = "qwen3moe",
            totalParamsB = 30.5,
            activeParamsB = 3.3,
            quantization = "Q4_K_M",
            filename = "Qwen3-30B-A3B-Q4_K_M.gguf",
            downloadUrl = "$HF/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
            expectedBytes = 18_556_685_824L,
            sha256 = "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5",
            licenseLabel = "Apache-2.0",
            compatibilityStatus = ModelCompatibilityStatus.TESTED,
        ),
        ModelCatalogEntry(
            id = "gemma4-26b-a4b-q4_0",
            displayName = "Gemma 4 26B-A4B",
            publisher = "Google DeepMind",
            architecture = "gemma4",
            totalParamsB = 25.2,
            activeParamsB = 3.8,
            quantization = "Q4_0",
            filename = "gemma-4-26B_q4_0-it.gguf",
            downloadUrl = "$HF/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main/gemma-4-26B_q4_0-it.gguf",
            expectedBytes = 14_439_363_584L,
            sha256 = "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
            licenseLabel = "Gemma Terms",
            compatibilityStatus = ModelCompatibilityStatus.EXPERIMENTAL,
        ),
        ModelCatalogEntry(
            id = "glm47-flash-q4_k",
            displayName = "GLM-4.7-Flash",
            publisher = "Z.ai / ggml-org",
            architecture = "deepseek2",
            totalParamsB = 30.0,
            activeParamsB = 3.0,
            quantization = "Q4_K",
            filename = "GLM-4.7-Flash-Q4_K.gguf",
            downloadUrl = "$HF/ggml-org/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K.gguf",
            expectedBytes = 18_244_193_920L,
            sha256 = "b6019edc5fbe37d3660d2e994d16c839a7855a6f03362c5dcf8142ba479cd0d",
            licenseLabel = "MIT",
            compatibilityStatus = ModelCompatibilityStatus.EXPERIMENTAL,
        ),
        ModelCatalogEntry(
            id = "gpt-oss-20b-mxfp4",
            displayName = "gpt-oss 20B",
            publisher = "OpenAI / ggml-org",
            architecture = "gpt-oss",
            totalParamsB = 21.0,
            activeParamsB = 3.6,
            quantization = "MXFP4",
            filename = "gpt-oss-20b-MXFP4.gguf",
            downloadUrl = "$HF/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
            expectedBytes = 12_109_566_560L,
            sha256 = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
            licenseLabel = "Apache-2.0",
            compatibilityStatus = ModelCompatibilityStatus.EXPERIMENTAL,
        ),
        ModelCatalogEntry(
            id = "phi-mini-moe-q4_k_m",
            displayName = "Phi-mini-MoE-instruct",
            publisher = "Microsoft / smarttasks",
            architecture = "phimoe",
            totalParamsB = 7.6,
            activeParamsB = 2.4,
            quantization = "Q4_K_M",
            filename = "Phi-mini-MoE-instruct-Q4_K_M.gguf",
            downloadUrl = "$HF/smarttasks/Phi-mini-MoE-instruct-GGUF/resolve/main/Phi-mini-MoE-instruct-Q4_K_M.gguf",
            expectedBytes = 4_993_133_088L,
            sha256 = "0e81179712790f9b16e6ad4216acfb5af2a4711093b1176db62b86d5a1db868f",
            licenseLabel = "MIT",
            compatibilityStatus = ModelCompatibilityStatus.EXPERIMENTAL,
        ),
    )

    fun find(id: String): ModelCatalogEntry? = entries.firstOrNull { it.id == id }

    fun validate(entry: ModelCatalogEntry): List<String> {
        val errors = mutableListOf<String>()
        if (entry.compatibilityStatus == ModelCompatibilityStatus.TESTED) {
            if (entry.downloadUrl.isBlank()) errors += "downloadUrl is blank"
            if (entry.expectedBytes <= 0) errors += "expectedBytes must be positive"
            if (!entry.sha256.matches(Regex("^[0-9a-fA-F]{64}$"))) errors += "sha256 must be 64 hex characters"
            if (!entry.filename.endsWith(".gguf", ignoreCase = true)) errors += "filename must end in .gguf"
        }
        return errors
    }

    fun downloadableEntries(): List<ModelCatalogEntry> = entries.filter {
        it.compatibilityStatus == ModelCompatibilityStatus.TESTED && validate(it).isEmpty()
    }
}
