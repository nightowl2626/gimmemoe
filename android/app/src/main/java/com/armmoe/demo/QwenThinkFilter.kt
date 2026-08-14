package com.armmoe.demo

class QwenThinkFilter {
    private companion object {
        const val OPEN = "<think>"
        const val CLOSE = "</think>"
    }

    private var inThink = false
    private var pendingTag = ""
    private var visibleStarted = false

    fun reset() {
        inThink = false
        pendingTag = ""
        visibleStarted = false
    }

    fun consume(chunk: String): String {
        val visible = StringBuilder()
        chunk.forEach { character ->
            if (inThink) {
                if (pendingTag.isEmpty()) {
                    if (character == '<') pendingTag = "<"
                } else {
                    pendingTag += character
                    when {
                        pendingTag == CLOSE -> {
                            inThink = false
                            pendingTag = ""
                        }
                        !CLOSE.startsWith(pendingTag) -> pendingTag = if (character == '<') "<" else ""
                    }
                }
            } else if (pendingTag.isEmpty()) {
                if (character == '<') {
                    pendingTag = "<"
                } else if (visibleStarted || !character.isWhitespace()) {
                    visible.append(character)
                    visibleStarted = true
                }
            } else {
                pendingTag += character
                when {
                    pendingTag == OPEN -> {
                        inThink = true
                        pendingTag = ""
                    }
                    !OPEN.startsWith(pendingTag) -> {
                        visible.append(pendingTag)
                        pendingTag = ""
                    }
                }
            }
        }
        return visible.toString()
    }

    fun finish(): String {
        val visible = if (inThink) "" else pendingTag
        reset()
        return visible
    }
}
