package com.armmoe.demo

enum class ModelInstallStatus { NOT_INSTALLED, PARTIAL, INSTALLED, INVALID }

data class ModelLibraryItemState(
    val entry: ModelCatalogEntry,
    val status: ModelInstallStatus,
    val bytes: Long = 0L,
)

data class ModelLibraryState(
    val items: List<ModelLibraryItemState> = emptyList(),
    val activeDownloadId: String? = null,
    val downloadBytes: Long = 0L,
    val downloadTotalBytes: Long = 0L,
    val error: String? = null,
)
