package com.armmoe.demo

import org.junit.Assert.assertTrue
import org.junit.Assert.assertEquals
import org.junit.Test

class ModelCatalogTest {
    private val valid = ModelCatalog.entries.first { it.compatibilityStatus == ModelCompatibilityStatus.TESTED }

    @Test
    fun testedEntryIsValid() {
        assertTrue(ModelCatalog.validate(valid).isEmpty())
        assertEquals(1, ModelCatalog.downloadableEntries().size)
    }

    @Test
    fun testedEntryRequiresUrl() {
        val errors = ModelCatalog.validate(valid.copy(downloadUrl = ""))
        assertTrue(errors.any { it.contains("downloadUrl") })
    }

    @Test
    fun testedEntryRequiresPositiveSize() {
        val errors = ModelCatalog.validate(valid.copy(expectedBytes = 0L))
        assertTrue(errors.any { it.contains("expectedBytes") })
    }

    @Test
    fun testedEntryRequiresSha256() {
        val errors = ModelCatalog.validate(valid.copy(sha256 = "not-a-sha"))
        assertTrue(errors.any { it.contains("sha256") })
    }

    @Test
    fun testedEntryRequiresGgufFilename() {
        val errors = ModelCatalog.validate(valid.copy(filename = "model.bin"))
        assertTrue(errors.any { it.contains("filename") })
    }

    @Test
    fun experimentalEntriesAreNotDownloadable() {
        val experimental = ModelCatalog.entries.first { it.compatibilityStatus == ModelCompatibilityStatus.EXPERIMENTAL }
        assertTrue(ModelCatalog.validate(experimental).isEmpty())
        assertTrue(ModelCatalog.downloadableEntries().none { it.id == experimental.id })
    }
}
