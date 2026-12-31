package com.pennywiseai.tracker.data.service

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.net.Uri
import android.os.Build
import android.util.Log
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.internal.JsonExtractor
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.OcrLayoutMode
import com.local.nanobridge.coreai.model.OcrScript
import com.pennywiseai.tracker.data.preferences.UserPreferencesRepository
import com.pennywiseai.tracker.data.repository.CategoryRepository
import com.pennywiseai.tracker.data.repository.TagRepository
import com.pennywiseai.tracker.data.repository.TransactionRepository
import com.pennywiseai.tracker.domain.category.CategoryTaxonomyResolver
import com.pennywiseai.tracker.domain.repository.RuleRepository
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import java.io.File
import java.time.LocalDate
import java.time.temporal.ChronoUnit
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Extracts structured transaction drafts from a receipt photo or UPI screenshot
 * using two structurally separated Gemini Nano calls:
 *
 * 1. **Receipt facts** (OCR text or Vision image ONLY): extracts observable fields
 *    (`amount`, `merchant`, `category`, `type`, `account`, `currency`, `date`, `time`, `reference`).
 *    `loanDirection`, `person`, `tags`, and `note` are NOT in this schema, so the model
 *    cannot hallucinate loans, repayments, tags, or notes from receipt text.
 * 2. **User overrides** (user caption ONLY, runs only when non-blank, zero OCR noise):
 *    extracts whatever overrides the user explicitly asked for (`merchant`, `category`,
 *    `type`, `account`, `date`, `time`, `reference`, `loanDirection`, `person`, `tags`, `note`).
 *
 * Finally, the two are merged deterministically (user overrides win when provided)
 * and snapped onto PennyWise's canonical categories, tags, and unambiguous merchants.
 */
@Singleton
class ReceiptAiExtractor @Inject constructor(
    @ApplicationContext private val context: Context,
    private val localAiClient: LocalAiClient,
    private val categoryRepository: CategoryRepository,
    private val tagRepository: TagRepository,
    private val userPreferencesRepository: UserPreferencesRepository,
    private val transactionRepository: TransactionRepository,
    private val ruleRepository: RuleRepository
) {
    private val json = Json { ignoreUnknownKeys = true; isLenient = true }

    data class ExtractedReceipt(
        val items: List<Map<String, Any?>>,
        val sourceText: String,
        val usedMultimodalFallback: Boolean
    )

    suspend fun extractTransactions(
        imageUri: Uri,
        userNote: String = "",
        baseOverrides: Map<String, Any?> = emptyMap()
    ): Result<ExtractedReceipt> = withContext(Dispatchers.IO) {
        val image = AiImage.UriImage(imageUri)
        val visibleCategories = runCatching {
            categoryRepository.getVisibleCategories().first()
        }.getOrDefault(emptyList())
        val expenseCategories = visibleCategories.filter { !it.isIncome }.map { it.name }
        val incomeCategories = visibleCategories.filter { it.isIncome }.map { it.name }
        val allCategories = (expenseCategories + incomeCategories).distinct()
        val existingTags = runCatching { tagRepository.observeAllTagNames().first() }.getOrDefault(emptyList())
        val baseCurrency = runCatching { userPreferencesRepository.baseCurrency.first() }.getOrDefault("INR")
        val preferVision = runCatching { userPreferencesRepository.useVisionForReceipts.first() }.getOrDefault(true)
        // Devanagari OCR v2 reads both Latin/digits and the ₹ glyph natively (Latin OCR often confuses ₹ with 7).
        val ocrScript = if (baseCurrency.equals("INR", ignoreCase = true)) OcrScript.DEVANAGARI else OcrScript.LATIN

        // Pass 1a: optional ML Kit OCR (skipped completely in direct Vision mode)
        val ocrText = if (preferVision) {
            ""
        } else {
            when (val ocr = localAiClient.recognizeText(image, script = ocrScript, layoutMode = OcrLayoutMode.COMPACT_PIPE)) {
                is AiResult.Success -> ocr.data.fullText.trim()
                is AiResult.Failure -> {
                    Log.w(TAG, "OCR failed (${ocr.error.code}): ${ocr.error.message}")
                    ""
                }
            }
        }

        val useMultimodal = preferVision || ocrText.length < MIN_OCR_CHARS
        var effectiveMode = when {
            preferVision -> "vision_direct"
            useMultimodal -> "vision_fallback"
            else -> "ocr_extract"
        }
        val receiptInstructions = buildReceiptInstructions(expenseCategories, incomeCategories)

        // Pass 1b: extract observable receipt facts ONLY (no user message mixed in)
        val startNs = System.nanoTime()
        var rawResult = if (!useMultimodal) {
            localAiClient.extractJson(
                input = ocrText,
                jsonSchema = RECEIPT_FACTS_SCHEMA,
                extraInstructions = receiptInstructions
            )
        } else {
            if (!preferVision) {
                Log.d(TAG, "OCR text sparse (${ocrText.length} chars); falling back to multimodal Gemini Nano")
            }
            localAiClient.extractJson(
                input = "Extract the payment transaction(s) visible in this image.",
                jsonSchema = RECEIPT_FACTS_SCHEMA,
                extraInstructions = receiptInstructions,
                images = listOf(image)
            )
        }

        // If color Vision failed (e.g. safety filter false positive on phone screenshots) or yielded
        // no items, retry once with a grayscale bitmap while keeping color first for income/expense cues.
        var retryNote: String? = null
        val firstEmpty = rawResult is AiResult.Success && parseItems(rawResult.data).isEmpty()
        if (useMultimodal && (rawResult is AiResult.Failure || firstEmpty)) {
            val firstReason = when (val r = rawResult) {
                is AiResult.Failure -> "${r.error.code}: ${r.error.message}"
                is AiResult.Success -> "empty_items"
            }
            val grayBitmap = runCatching { loadGrayscaleBitmap(imageUri) }.getOrNull()
            if (grayBitmap != null) {
                try {
                    Log.d(TAG, "Color Vision failed ($firstReason); retrying with grayscale bitmap")
                    rawResult = localAiClient.extractJson(
                        input = "Extract the payment transaction(s) visible in this image.",
                        jsonSchema = RECEIPT_FACTS_SCHEMA,
                        extraInstructions = receiptInstructions,
                        images = listOf(AiImage.BitmapImage(grayBitmap))
                    )
                    effectiveMode = "vision_grayscale_retry"
                    retryNote = "retry_after=$firstReason"
                } finally {
                    if (!grayBitmap.isRecycled) grayBitmap.recycle()
                }
            }
        }
        val receiptLatencyMs = (System.nanoTime() - startNs) / 1_000_000

        val rawJson = when (rawResult) {
            is AiResult.Success -> rawResult.data
            is AiResult.Failure -> {
                ChatDebugLog.record(
                    stage = "RECEIPT_EXTRACT_FAILURE",
                    userMessage = userNote,
                    latencyMs = receiptLatencyMs,
                    parsedTool = effectiveMode,
                    note = listOfNotNull("${rawResult.error.code}: ${rawResult.error.message}", retryNote).joinToString(" | ")
                )
                return@withContext Result.failure(IllegalStateException(rawResult.error.message))
            }
        }

        val parsedItems = parseItems(rawJson)
        if (parsedItems.isEmpty()) {
            ChatDebugLog.record(
                stage = "RECEIPT_EXTRACT_EMPTY",
                userMessage = userNote,
                latencyMs = receiptLatencyMs,
                rawOutput = rawJson,
                parsedTool = effectiveMode,
                note = retryNote
            )
            return@withContext Result.failure(IllegalStateException("Could not find any transaction details in the image."))
        }

        // Pass 2: parse the user's caption ONLY (zero OCR/image noise), if present.
        val perImageOverrides = if (userNote.isNotBlank()) {
            parseUserOverridesInternal(
                userText = userNote,
                expenseCategories = expenseCategories,
                incomeCategories = incomeCategories,
                existingTags = existingTags
            )
        } else {
            emptyMap()
        }
        val overrides = buildMap<String, Any?> {
            baseOverrides.forEach { (k, v) -> if (hasValue(v)) put(k, v) }
            perImageOverrides.forEach { (k, v) -> if (hasValue(v)) put(k, v) }
        }

        // Pass 3: deterministically merge receipt facts + user overrides, then canonicalize.
        val today = LocalDate.now()
        val profileId = runCatching { userPreferencesRepository.selectedProfileId.first() }.getOrNull()
        val existingMerchants = runCatching { transactionRepository.getMerchantsInProfile(profileId) }.getOrDefault(emptyList())
        val merchantAliases = runCatching { ruleRepository.getMerchantAliases() }.getOrDefault(emptyMap())

        val normalized = parsedItems.map { item ->
            val map = mergeReceiptAndOverrides(item, overrides)

            val rawMerchant = cleanString(map["merchant"])
            map["merchant"] = rawMerchant?.let { resolveMerchant(it, existingMerchants, merchantAliases) }

            val isIncome = cleanString(map["type"])?.equals("INCOME", ignoreCase = true) == true
            val allowed = if (isIncome && incomeCategories.isNotEmpty()) incomeCategories
            else expenseCategories.ifEmpty { allCategories }
            val fallback = if (isIncome) "Income" else "Others"
            map["category"] = CategoryTaxonomyResolver.resolveCategory(
                rawCategory = cleanString(map["category"]),
                allowedCategories = allowed,
                fallback = fallback
            )

            val parsedDate = cleanString(map["date"])?.let { runCatching { LocalDate.parse(it) }.getOrNull() }
            if (parsedDate != null) {
                map["date"] = parsedDate.toString()
                map["days_ago"] = ChronoUnit.DAYS.between(parsedDate, today).toInt().coerceAtLeast(0)
            } else {
                map["date"] = null
            }

            map["time"] = cleanString(map["time"])
            map["reference"] = cleanString(map["reference"])

            val rawLoanDir = cleanString(map["loanDirection"])?.uppercase()
            val validLoanDir = rawLoanDir?.takeIf { it == "LENT" || it == "BORROWED" || it == "REPAYMENT" }
            map["loanDirection"] = validLoanDir
            map["person"] = if (validLoanDir != null) cleanString(map["person"]) else null

            val rawTags = when (val t = map["tags"]) {
                is List<*> -> t.mapNotNull { it?.toString() }
                is String -> t.split(',')
                else -> emptyList()
            }
            map["tags"] = CategoryTaxonomyResolver.resolveTags(
                rawTags = rawTags,
                existingTags = existingTags,
                allowNewTags = true
            )

            map["note"] = cleanString(map["note"])
            map
        }

        ChatDebugLog.record(
            stage = "RECEIPT_EXTRACT",
            userMessage = userNote,
            latencyMs = receiptLatencyMs,
            rawOutput = rawJson,
            parsedTool = effectiveMode,
            note = listOfNotNull(
                if (preferVision) "script=NONE items=${normalized.size}" else "script=${ocrScript.name} items=${normalized.size}",
                if (overrides.isNotEmpty()) "overrides=${overrides.keys.joinToString(",")}" else null,
                retryNote
            ).joinToString(" | ")
        )

        Result.success(
            ExtractedReceipt(
                items = normalized,
                sourceText = ocrText.ifBlank { userNote },
                usedMultimodalFallback = useMultimodal
            )
        )
    }

    /**
     * Parses a standalone user instruction/caption (with no receipt or OCR context) into
     * optional transaction override fields. Reusable for sticky batch defaults.
     */
    suspend fun parseUserOverrides(userText: String): Result<Map<String, Any?>> = withContext(Dispatchers.IO) {
        if (userText.isBlank()) return@withContext Result.success(emptyMap())
        val visibleCategories = runCatching {
            categoryRepository.getVisibleCategories().first()
        }.getOrDefault(emptyList())
        val expenseCategories = visibleCategories.filter { !it.isIncome }.map { it.name }
        val incomeCategories = visibleCategories.filter { it.isIncome }.map { it.name }
        val existingTags = runCatching { tagRepository.observeAllTagNames().first() }.getOrDefault(emptyList())
        Result.success(parseUserOverridesInternal(userText, expenseCategories, incomeCategories, existingTags))
    }

    private suspend fun parseUserOverridesInternal(
        userText: String,
        expenseCategories: List<String>,
        incomeCategories: List<String>,
        existingTags: List<String>
    ): Map<String, Any?> {
        val instructions = buildUserOverrideInstructions(expenseCategories, incomeCategories, existingTags)
        val startNs = System.nanoTime()
        val result = localAiClient.extractJson(
            input = userText,
            jsonSchema = USER_OVERRIDES_SCHEMA,
            extraInstructions = instructions
        )
        val latencyMs = (System.nanoTime() - startNs) / 1_000_000
        return when (result) {
            is AiResult.Success -> {
                val parsed = parseSingleObject(result.data)
                ChatDebugLog.record(
                    stage = "USER_OVERRIDES",
                    userMessage = userText,
                    latencyMs = latencyMs,
                    rawOutput = result.data,
                    parsedTool = "user_overrides",
                    note = "keys=${parsed.entries.filter { hasValue(it.value) }.joinToString(",") { it.key }}"
                )
                parsed
            }
            is AiResult.Failure -> {
                ChatDebugLog.record(
                    stage = "USER_OVERRIDES_FAILURE",
                    userMessage = userText,
                    latencyMs = latencyMs,
                    note = "${result.error.code}: ${result.error.message}"
                )
                emptyMap()
            }
        }
    }

    private fun mergeReceiptAndOverrides(
        receipt: Map<String, Any?>,
        overrides: Map<String, Any?>
    ): MutableMap<String, Any?> {
        val merged = receipt.toMutableMap()
        // These fields belong exclusively to the user's message, never the receipt.
        merged["loanDirection"] = null
        merged["person"] = null
        merged["tags"] = emptyList<String>()
        merged["note"] = null

        for ((key, value) in overrides) {
            if (!hasValue(value)) continue
            if (key == "loanDirection") {
                val dir = cleanString(value)?.uppercase()
                if (dir == "LENT" || dir == "BORROWED" || dir == "REPAYMENT") {
                    merged["loanDirection"] = dir
                }
                continue
            }
            merged[key] = value
        }
        return merged
    }

    private fun buildReceiptInstructions(
        expenseCategories: List<String>,
        incomeCategories: List<String>
    ): String = buildString {
        appendLine("Extract the final paid or received transaction(s) visible in this receipt or payment screenshot.")
        appendLine("Prefer the final paid total rather than subtotal, tax, discount, or balance.")
        appendLine("merchant (labeled \"Where\" in the app): shop, payee, or recipient name — not a payment app or bank name.")
        appendLine("type: EXPENSE for money paid/sent, INCOME for money received/refund/cashback.")
        appendLine("account: bank name and/or last 4 digits of the account or card if visible. Leave empty if absent.")
        appendLine("currency: ISO currency code (e.g. INR, USD) when shown or implied.")
        appendLine("date: exact transaction date visible in YYYY-MM-DD format (today is ${LocalDate.now()}). Leave empty if absent.")
        appendLine("time: exact transaction time visible in 24-hour HH:mm format (e.g. 14:35). Leave empty if absent.")
        appendLine("reference: UTR, UPI ref no, transaction ID, or order ID if visible. Leave empty if absent.")
        if (expenseCategories.isNotEmpty()) {
            appendLine("Allowed expense categories (exact names only): ${expenseCategories.joinToString(", ")}")
        }
        if (incomeCategories.isNotEmpty()) {
            appendLine("Allowed income categories (exact names only): ${incomeCategories.joinToString(", ")}")
        }
    }.trim()

    private fun buildUserOverrideInstructions(
        expenseCategories: List<String>,
        incomeCategories: List<String>,
        existingTags: List<String>
    ): String = buildString {
        appendLine("Extract ONLY the transaction fields explicitly stated by the user in this message.")
        appendLine("Leave every field empty (\"\" or []) if the user did not mention it. Do NOT invent or guess values.")
        appendLine("merchant (labeled \"Where\" in the app): set only if the user specifies a shop, payee, or \"where\" value.")
        appendLine("category: set only if the user specifies a category, using exact names from the lists below.")
        appendLine("type: \"EXPENSE\" or \"INCOME\" only if the user explicitly specifies it; otherwise \"\".")
        appendLine("account, date (YYYY-MM-DD), time (HH:mm), reference: set only if stated by the user.")
        appendLine("loanDirection: \"NONE\" unless the user explicitly describes a loan or repayment (\"LENT\", \"BORROWED\", or \"REPAYMENT\").")
        appendLine("person: counterparty name only when loanDirection is LENT, BORROWED, or REPAYMENT; otherwise \"\".")
        appendLine("tags: only tags requested by the user (match existing tag spellings when close). Empty array [] if none.")
        appendLine("note: ONLY if the user explicitly provides a note to save (e.g. via \"note:\" / \"notes:\"). Do NOT copy field overrides or \"no notes\" into note.")
        if (expenseCategories.isNotEmpty()) {
            appendLine("Allowed expense categories (exact names only): ${expenseCategories.joinToString(", ")}")
        }
        if (incomeCategories.isNotEmpty()) {
            appendLine("Allowed income categories (exact names only): ${incomeCategories.joinToString(", ")}")
        }
        if (existingTags.isNotEmpty()) {
            appendLine("Existing tags: ${existingTags.joinToString(", ")}")
        }
    }.trim()

    private fun parseSingleObject(raw: String): Map<String, Any?> {
        val extracted = JsonExtractor.extractJson(raw) ?: return emptyMap()
        return runCatching {
            when (val root = json.parseToJsonElement(extracted)) {
                is JsonObject -> jsonObjectToMap(root)
                else -> emptyMap()
            }
        }.getOrDefault(emptyMap())
    }

    private fun parseItems(raw: String): List<Map<String, Any?>> {
        val extracted = JsonExtractor.extractJson(raw) ?: return emptyList()
        return runCatching {
            when (val root = json.parseToJsonElement(extracted)) {
                is JsonArray -> root.mapNotNull { (it as? JsonObject)?.let(::jsonObjectToMap) }
                is JsonObject -> {
                    val items = root["items"]
                    if (items is JsonArray) {
                        items.mapNotNull { (it as? JsonObject)?.let(::jsonObjectToMap) }
                    } else {
                        listOf(jsonObjectToMap(root))
                    }
                }
                else -> emptyList()
            }
        }.getOrDefault(emptyList())
    }

    private fun jsonObjectToMap(obj: JsonObject): Map<String, Any?> =
        obj.mapValues { (_, v) -> jsonElementToAny(v) }

    private fun jsonElementToAny(el: JsonElement): Any? = when (el) {
        is JsonNull -> null
        is JsonPrimitive -> when {
            el.isString -> el.content
            el.booleanOrNull != null -> el.booleanOrNull
            el.intOrNull != null -> el.intOrNull
            el.doubleOrNull != null -> el.doubleOrNull
            else -> el.content
        }
        is JsonArray -> el.map { jsonElementToAny(it) }
        is JsonObject -> jsonObjectToMap(el)
    }

    private fun hasValue(value: Any?): Boolean = when (value) {
        null -> false
        is String -> cleanString(value) != null
        is Collection<*> -> value.isNotEmpty()
        else -> true
    }

    private fun cleanString(value: Any?): String? =
        value?.toString()?.trim()?.takeIf {
            it.isNotEmpty() &&
                !it.equals("null", ignoreCase = true) &&
                !it.equals("none", ignoreCase = true)
        }

    private fun loadGrayscaleBitmap(uri: Uri): Bitmap? {
        val file = uri.takeIf { it.scheme == "file" }?.path?.let { File(it) }
        val sourceBitmap = when {
            file != null && file.exists() -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    ImageDecoder.decodeBitmap(ImageDecoder.createSource(file)) { decoder, _, _ ->
                        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                        decoder.isMutableRequired = false
                    }
                } else {
                    BitmapFactory.decodeFile(file.absolutePath)
                }
            }
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P -> {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, _, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                }
            }
            else -> context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
        } ?: return null

        return try {
            val gray = Bitmap.createBitmap(sourceBitmap.width, sourceBitmap.height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(gray)
            val paint = Paint().apply {
                colorFilter = ColorMatrixColorFilter(ColorMatrix().apply { setSaturation(0f) })
            }
            canvas.drawBitmap(sourceBitmap, 0f, 0f, paint)
            gray
        } finally {
            if (!sourceBitmap.isRecycled) sourceBitmap.recycle()
        }
    }

    /**
     * Snaps an extracted merchant name onto an existing canonical merchant only on
     * high-confidence matches:
     * 1. User-defined merchant alias rule (case-insensitive)
     * 2. Exact case-insensitive match against existing merchants
     * 3. Unambiguous long prefix/truncation match (>= 12 normalized chars, single candidate)
     */
    private fun resolveMerchant(
        raw: String,
        existing: List<String>,
        aliases: Map<String, String>
    ): String {
        val cleaned = raw.trim()
        if (cleaned.isEmpty()) return raw

        aliases.entries.firstOrNull { it.key.equals(cleaned, ignoreCase = true) }?.value?.let { return it }

        val exact = existing.firstOrNull { it.equals(cleaned, ignoreCase = true) }
        if (exact != null) return exact

        val norm = { s: String -> s.lowercase().replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim() }
        val target = norm(cleaned)
        if (target.length < 12) return cleaned

        val prefixMatches = existing.filter { candidate ->
            val cand = norm(candidate)
            cand.length >= 12 && (cand.startsWith(target) || target.startsWith(cand))
        }.distinct()
        return prefixMatches.singleOrNull() ?: cleaned
    }

    private companion object {
        const val TAG = "ReceiptAiExtractor"
        const val MIN_OCR_CHARS = 10
        val RECEIPT_FACTS_SCHEMA = """
            {"items":[{"amount":number,"merchant":string,"category":string,"type":"EXPENSE|INCOME","account":string,"currency":string,"date":"YYYY-MM-DD","time":"HH:mm","reference":string}]}
        """.trimIndent()
        val USER_OVERRIDES_SCHEMA = """
            {"merchant":string,"category":string,"type":string,"account":string,"date":"YYYY-MM-DD","time":"HH:mm","reference":string,"loanDirection":"NONE|LENT|BORROWED|REPAYMENT","person":string,"tags":[string],"note":string}
        """.trimIndent()
    }
}
