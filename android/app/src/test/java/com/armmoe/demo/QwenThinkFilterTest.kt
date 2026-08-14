package com.armmoe.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class QwenThinkFilterTest {
    @Test
    fun removesEmptyThinkBlock() {
        val filter = QwenThinkFilter()
        assertEquals("Hello", filter.consume("<think></think>Hello"))
    }

    @Test
    fun removesReasoningInsideThinkBlock() {
        val filter = QwenThinkFilter()
        assertEquals("Hello world", filter.consume("<think>\nsecret reasoning\n</think>\nHello world"))
    }

    @Test
    fun handlesTagsSplitAcrossChunks() {
        val filter = QwenThinkFilter()
        val visible = listOf("<thi", "nk>", "hidden", "</th", "ink>", "Hello")
            .joinToString(separator = "") { filter.consume(it) }
        assertEquals("Hello", visible)
    }

    @Test
    fun preservesNormalText() {
        val filter = QwenThinkFilter()
        assertEquals("Hello world", filter.consume("Hello world"))
    }

    @Test
    fun preservesTextAfterClosingTagInSameChunk() {
        val filter = QwenThinkFilter()
        filter.consume("<think>hidden")
        assertEquals("The answer is 42.", filter.consume("</think>The answer is 42."))
    }

    @Test
    fun removesLeadingWhitespaceAfterThinkBlock() {
        val filter = QwenThinkFilter()
        assertEquals("Hello", filter.consume("<think></think>\n\nHello"))
    }

    @Test
    fun removesLeadingWhitespaceAcrossChunks() {
        val filter = QwenThinkFilter()
        val visible = listOf("<thi", "nk>", "hidden", "</think>", "\n\n", "Hello world")
            .joinToString(separator = "") { filter.consume(it) }
        assertEquals("Hello world", visible)
    }

    @Test
    fun preservesInternalWhitespace() {
        val filter = QwenThinkFilter()
        assertEquals("Hello world.\n\nSecond paragraph.", filter.consume("Hello world.\n\nSecond paragraph."))
    }

    @Test
    fun doesNotIntroduceDoubleSpacing() {
        val filter = QwenThinkFilter()
        val visible = listOf("The", " sky", " appears", " blue")
            .joinToString(separator = "") { filter.consume(it) }
        assertEquals("The sky appears blue", visible)
    }

    @Test
    fun preservesExactSpacingAcrossGeneratedChunks() {
        val filter = QwenThinkFilter()
        val visible = listOf(
            "The", " sky", " appears", " blue", " because", " molecules", " in", " the", " atmosphere"
        ).joinToString(separator = "") { filter.consume(it) }
        assertEquals("The sky appears blue because molecules in the atmosphere", visible)
    }

    @Test
    fun preservesSpacesAndNewlinesInsideAnswer() {
        val filter = QwenThinkFilter()
        assertEquals("like blue, more", listOf("like", " blue,", " more").joinToString("") { filter.consume(it) })
        filter.reset()
        assertEquals("First paragraph.\n\nSecond paragraph.", filter.consume("First paragraph.\n\nSecond paragraph."))
    }
}
