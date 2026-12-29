package com.local.nanobridge.coreai.internal

/**
 * Cleans up markdown code fences or surrounding prose around JSON returned by compact LLMs
 * and performs lightweight balanced-delimiter validation without pulling in external JSON libraries.
 */
object JsonExtractor {

    fun extractJson(rawOutput: String): String? {
        val trimmed = rawOutput.trim()
        if (trimmed.isEmpty()) return null

        // Strip ```json ... ``` or ``` ... ``` fences if present.
        val fencedRegex = Regex("```(?:json)?\\s*([\\s\\S]*?)\\s*```", RegexOption.IGNORE_CASE)
        val candidate = fencedRegex.find(trimmed)?.groupValues?.get(1)?.trim() ?: trimmed

        if (isBalancedJson(candidate)) return candidate

        // Otherwise locate the first balanced {...} or [...] block in the output.
        val objStart = candidate.indexOf('{')
        val arrStart = candidate.indexOf('[')
        val start = when {
            objStart >= 0 && arrStart >= 0 -> minOf(objStart, arrStart)
            objStart >= 0 -> objStart
            arrStart >= 0 -> arrStart
            else -> return null
        }

        val slice = extractBalancedSlice(candidate, start) ?: return null
        return slice.takeIf { isBalancedJson(it) }
    }

    private fun extractBalancedSlice(text: String, start: Int): String? {
        val opener = text[start]
        val closer = if (opener == '{') '}' else ']'
        var depth = 0
        var inString = false
        var escape = false

        for (i in start until text.length) {
            val ch = text[i]
            if (escape) {
                escape = false
                continue
            }
            if (ch == '\\' && inString) {
                escape = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (!inString) {
                if (ch == opener) depth++
                else if (ch == closer) {
                    depth--
                    if (depth == 0) return text.substring(start, i + 1)
                }
            }
        }
        return null
    }

    private fun isBalancedJson(text: String): Boolean {
        if (text.isEmpty()) return false
        val first = text.first()
        val last = text.last()
        val validEnds = (first == '{' && last == '}') || (first == '[' && last == ']')
        if (!validEnds) return false

        val stack = ArrayDeque<Char>()
        var inString = false
        var escape = false

        for (ch in text) {
            if (escape) {
                escape = false
                continue
            }
            if (ch == '\\' && inString) {
                escape = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (inString) continue

            when (ch) {
                '{', '[' -> stack.addLast(ch)
                '}' -> if (stack.isEmpty() || stack.removeLast() != '{') return false
                ']' -> if (stack.isEmpty() || stack.removeLast() != '[') return false
            }
        }
        return !inString && stack.isEmpty()
    }
}
