package com.pennywiseai.tracker.domain.category

/**
 * Enforces a stable, closed taxonomy when an on-device LLM suggests categories or tags.
 *
 * Small models frequently drift ("Food", "Dining", "Restaurants", "Snacks" on different
 * runs). This resolver maps raw model output strictly onto the user's existing canonical
 * category names and tag spellings, falling back to [fallback] rather than inventing
 * new labels.
 */
object CategoryTaxonomyResolver {

    private val NON_ALNUM = Regex("[^a-z0-9]+")

    // Synonym -> candidate canonical category keywords (checked in order against allowedCategories).
    private val CATEGORY_SYNONYMS: Map<String, List<String>> = mapOf(
        "food" to listOf("food & dining", "food", "dining", "groceries"),
        "dining" to listOf("food & dining", "dining", "food"),
        "restaurant" to listOf("food & dining", "dining", "food"),
        "restaurants" to listOf("food & dining", "dining", "food"),
        "coffee" to listOf("food & dining", "dining", "food"),
        "tea" to listOf("food & dining", "dining", "food"),
        "snack" to listOf("food & dining", "dining", "food"),
        "snacks" to listOf("food & dining", "dining", "food"),
        "lunch" to listOf("food & dining", "dining", "food"),
        "dinner" to listOf("food & dining", "dining", "food"),
        "breakfast" to listOf("food & dining", "dining", "food"),
        "grocery" to listOf("groceries", "food & dining"),
        "groceries" to listOf("groceries", "food & dining"),
        "supermarket" to listOf("groceries", "shopping"),
        "vegetables" to listOf("groceries", "food & dining"),
        "transport" to listOf("transportation", "transport", "travel"),
        "travel" to listOf("travel", "transportation", "transport"),
        "cab" to listOf("transportation", "transport", "travel"),
        "taxi" to listOf("transportation", "transport", "travel"),
        "uber" to listOf("transportation", "transport", "travel"),
        "ola" to listOf("transportation", "transport", "travel"),
        "auto" to listOf("transportation", "transport"),
        "metro" to listOf("transportation", "transport"),
        "fuel" to listOf("transportation", "fuel", "auto"),
        "petrol" to listOf("transportation", "fuel", "auto"),
        "diesel" to listOf("transportation", "fuel", "auto"),
        "bill" to listOf("utilities", "bills & utilities", "bills"),
        "bills" to listOf("utilities", "bills & utilities", "bills"),
        "electricity" to listOf("utilities", "bills & utilities", "bills"),
        "water" to listOf("utilities", "bills & utilities", "bills"),
        "internet" to listOf("utilities", "mobile", "bills & utilities"),
        "broadband" to listOf("utilities", "mobile", "bills & utilities"),
        "wifi" to listOf("utilities", "mobile", "bills & utilities"),
        "recharge" to listOf("mobile", "utilities", "bills & utilities"),
        "phone" to listOf("mobile", "utilities"),
        "rent" to listOf("housing", "rent", "home"),
        "home" to listOf("home", "housing", "household"),
        "household" to listOf("home", "household", "housing", "groceries"),
        "fertilizer" to listOf("farming", "agriculture", "home", "supplies"),
        "fertiliser" to listOf("farming", "agriculture", "home", "supplies"),
        "urea" to listOf("farming", "agriculture", "home", "supplies"),
        "seeds" to listOf("farming", "agriculture", "home", "supplies"),
        "pesticide" to listOf("farming", "agriculture", "home", "supplies"),
        "agri" to listOf("farming", "agriculture", "home", "supplies"),
        "agriculture" to listOf("farming", "agriculture", "home", "supplies"),
        "farm" to listOf("farming", "agriculture", "home", "supplies"),
        "medical" to listOf("healthcare", "health", "medical"),
        "medicine" to listOf("healthcare", "health", "medical"),
        "pharmacy" to listOf("healthcare", "health", "medical"),
        "doctor" to listOf("healthcare", "health", "medical"),
        "hospital" to listOf("healthcare", "health", "medical"),
        "movie" to listOf("entertainment", "leisure"),
        "movies" to listOf("entertainment", "leisure"),
        "netflix" to listOf("entertainment", "subscriptions"),
        "subscription" to listOf("subscriptions", "entertainment", "bills & utilities"),
        "clothes" to listOf("shopping", "clothing"),
        "clothing" to listOf("shopping", "clothing"),
        "amazon" to listOf("shopping"),
        "flipkart" to listOf("shopping"),
        "salary" to listOf("salary", "income"),
        "refund" to listOf("refunds", "refund", "income"),
        "cashback" to listOf("cashback", "income"),
    )

    /**
     * Resolves [rawCategory] strictly onto one of [allowedCategories].
     * Never returns a label outside [allowedCategories] (except [fallback] if
     * [allowedCategories] is empty or doesn't contain it).
     */
    fun resolveCategory(
        rawCategory: String?,
        allowedCategories: List<String>,
        fallback: String = "Others"
    ): String {
        val canonicalFallback = allowedCategories.firstOrNull { it.equals(fallback, ignoreCase = true) }
            ?: fallback
        val raw = rawCategory?.trim().orEmpty()
        if (raw.isEmpty() || allowedCategories.isEmpty()) return canonicalFallback

        // 1. Exact case-insensitive match
        allowedCategories.firstOrNull { it.equals(raw, ignoreCase = true) }?.let { return it }

        val normalizedRaw = normalize(raw)
        if (normalizedRaw.isEmpty()) return canonicalFallback

        // 2. Punctuation / whitespace-insensitive match (e.g. "Food and Dining" -> "Food & Dining")
        val normalizedMap = allowedCategories.associateBy { normalize(it) }
        normalizedMap[normalizedRaw]?.let { return it }

        // 3. Exact synonym match
        val rawTokens = normalizedRaw.split(" ").filter { it.isNotBlank() }
        for (token in rawTokens) {
            val candidates = CATEGORY_SYNONYMS[token].orEmpty()
            for (candidate in candidates) {
                val match = allowedCategories.firstOrNull { it.equals(candidate, ignoreCase = true) }
                    ?: normalizedMap[normalize(candidate)]
                if (match != null) return match
            }
        }

        // 4. Token overlap match against allowed categories (e.g. "Food Delivery" -> "Food & Dining")
        var bestCategory: String? = null
        var bestScore = 0
        val rawTokenSet = rawTokens.toSet()
        for (allowed in allowedCategories) {
            val allowedTokens = normalize(allowed).split(" ").filter { it.length >= 3 }.toSet()
            val overlap = allowedTokens.intersect(rawTokenSet).size
            if (overlap > bestScore) {
                bestScore = overlap
                bestCategory = allowed
            }
        }
        return bestCategory ?: canonicalFallback
    }

    /**
     * Normalizes tag names and snaps them to [existingTags] (case-insensitive) so
     * "#Home", "home", and " Home " always map to the same canonical tag.
     */
    fun resolveTags(
        rawTags: List<String>,
        existingTags: List<String> = emptyList(),
        allowNewTags: Boolean = false
    ): List<String> {
        if (rawTags.isEmpty()) return emptyList()
        val existingByLower = existingTags.associateBy { it.trim().removePrefix("#").lowercase() }
        val result = LinkedHashSet<String>()
        for (raw in rawTags) {
            val cleaned = raw.trim().removePrefix("#").replace(Regex("\\s+"), " ")
            if (cleaned.isEmpty()) continue
            val key = cleaned.lowercase()
            val existing = existingByLower[key]
            if (existing != null) {
                result.add(existing)
            } else if (allowNewTags) {
                result.add(key)
            }
        }
        return result.toList()
    }

    private fun normalize(value: String): String =
        value.lowercase()
            .replace("&", " and ")
            .replace(NON_ALNUM, " ")
            .replace(Regex("\\band\\b"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
}
