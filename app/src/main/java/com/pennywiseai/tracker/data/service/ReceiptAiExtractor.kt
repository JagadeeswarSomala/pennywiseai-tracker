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
 * Extracts structured transaction drafts (including exact date, tags, and clean note)
 * from a receipt photo or UPI screenshot using a two-step hybrid pipeline:
 * 1. On-device ML Kit OCR (`OcrEngine`) for exact digits, dates, amounts, and merchant text.
 * 2. Gemini Nano (`LocalAiClient.extractJson`) mapping OCR + user note onto PennyWise's
 *    closed category taxonomy and existing tags — falling back to multimodal image input if OCR is sparse.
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
        userNote: String = ""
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

        // Step 1: optional ML Kit OCR (skipped completely in direct Vision mode)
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
        val instructions = buildInstructions(expenseCategories, incomeCategories, existingTags, userNote)

        // Step 2: Gemini Nano structured JSON extraction
        val startNs = System.nanoTime()
        var rawResult = if (!useMultimodal) {
            localAiClient.extractJson(
                input = ocrText,
                jsonSchema = RECEIPT_JSON_SCHEMA,
                extraInstructions = instructions
            )
        } else {
            if (!preferVision) {
                Log.d(TAG, "OCR text sparse (${ocrText.length} chars); falling back to multimodal Gemini Nano")
            }
            localAiClient.extractJson(
                input = userNote.ifBlank { "Extract the payment transaction(s) visible in this image." },
                jsonSchema = RECEIPT_JSON_SCHEMA,
                extraInstructions = instructions,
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
                        input = userNote.ifBlank { "Extract the payment transaction(s) visible in this image." },
                        jsonSchema = RECEIPT_JSON_SCHEMA,
                        extraInstructions = instructions,
                        images = listOf(AiImage.BitmapImage(grayBitmap))
                    )
                    effectiveMode = "vision_grayscale_retry"
                    retryNote = "retry_after=$firstReason"
                } finally {
                    if (!grayBitmap.isRecycled) grayBitmap.recycle()
                }
            }
        }
        val latencyMs = (System.nanoTime() - startNs) / 1_000_000

        val rawJson = when (rawResult) {
            is AiResult.Success -> rawResult.data
            is AiResult.Failure -> {
                ChatDebugLog.record(
                    stage = "RECEIPT_EXTRACT_FAILURE",
                    userMessage = userNote,
                    latencyMs = latencyMs,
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
                latencyMs = latencyMs,
                rawOutput = rawJson,
                parsedTool = effectiveMode,
                note = retryNote
            )
            return@withContext Result.failure(IllegalStateException("Could not find any transaction details in the image."))
        }

        // Step 3: snap categories, tags, and unambiguous merchant variants onto canonical spellings,
        // compute exact days_ago from extracted YYYY-MM-DD date, and keep notes clean
        val today = LocalDate.now()
        val profileId = runCatching { userPreferencesRepository.selectedProfileId.first() }.getOrNull()
        val existingMerchants = runCatching { transactionRepository.getMerchantsInProfile(profileId) }.getOrDefault(emptyList())
        val merchantAliases = runCatching { ruleRepository.getMerchantAliases() }.getOrDefault(emptyMap())
        val normalized = parsedItems.map { item ->
            val map = item.toMutableMap()
            val rawMerchant = map["merchant"]?.toString()?.trim().orEmpty()
            if (rawMerchant.isNotEmpty()) {
                map["merchant"] = resolveMerchant(rawMerchant, existingMerchants, merchantAliases)
            }
            val isIncome = map["type"]?.toString()?.equals("INCOME", ignoreCase = true) == true
            val allowed = if (isIncome && incomeCategories.isNotEmpty()) incomeCategories
            else expenseCategories.ifEmpty { allCategories }
            val fallback = if (isIncome) "Income" else "Others"
            map["category"] = CategoryTaxonomyResolver.resolveCategory(
                rawCategory = map["category"]?.toString(),
                allowedCategories = allowed,
                fallback = fallback
            )
            val rawDate = map["date"]?.toString()?.trim().orEmpty()
            val parsedDate = if (rawDate.isNotEmpty()) {
                runCatching { LocalDate.parse(rawDate) }.getOrNull()
            } else null
            if (parsedDate != null) {
                map["days_ago"] = ChronoUnit.DAYS.between(parsedDate, today).toInt().coerceAtLeast(0)
            }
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
            // Preserve extracted time and reference in their dedicated fields (never dump into note).
            val rawTime = map["time"]?.toString()?.trim().orEmpty()
            map["time"] = rawTime.takeIf { it.isNotEmpty() && !it.equals("null", ignoreCase = true) }
            val rawRef = map["reference"]?.toString()?.trim().orEmpty()
            map["reference"] = rawRef.takeIf { it.isNotEmpty() && !it.equals("null", ignoreCase = true) }
            val rawLoanDir = map["loanDirection"]?.toString()?.trim()?.uppercase().orEmpty()
            val allowedLoanDir = when (rawLoanDir) {
                "REPAYMENT" -> "REPAYMENT".takeIf { REPAYMENT_INTENT_REGEX.containsMatchIn(userNote) }
                "LENT" -> "LENT".takeIf { LENT_INTENT_REGEX.containsMatchIn(userNote) }
                "BORROWED" -> "BORROWED".takeIf { BORROWED_INTENT_REGEX.containsMatchIn(userNote) }
                else -> null
            }
            map["loanDirection"] = allowedLoanDir
            val rawPerson = map["person"]?.toString()?.trim()
                ?.takeIf { it.isNotEmpty() && !it.equals("null", ignoreCase = true) && !it.equals("none", ignoreCase = true) }
            map["person"] = if (allowedLoanDir != null) rawPerson else null
            // Populate note strictly when the user explicitly wrote "note:" / "notes:" in their message.
            map["note"] = extractExplicitNote(userNote)
            map
        }

        ChatDebugLog.record(
            stage = "RECEIPT_EXTRACT",
            userMessage = userNote,
            latencyMs = latencyMs,
            rawOutput = rawJson,
            parsedTool = effectiveMode,
            note = listOfNotNull(
                if (preferVision) "script=NONE items=${normalized.size}" else "script=${ocrScript.name} items=${normalized.size}",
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

    private fun buildInstructions(
        expenseCategories: List<String>,
        incomeCategories: List<String>,
        existingTags: List<String>,
        userNote: String
    ): String = buildString {
        appendLine("Extract the final paid or received transaction(s) from this receipt or payment screenshot.")
        appendLine("Prefer the final paid total rather than subtotal, tax, discount, or balance.")
        appendLine("merchant (labeled \"Where\" in the app): shop, payee, or person name — not a payment app or bank name. If the user note specifies a where/merchant override, use it here and do NOT repeat it in note.")
        appendLine("Use type EXPENSE for money paid/sent, INCOME for money received/refund/cashback.")
        appendLine("account: bank name and/or last 4 digits of the account or card if visible (e.g. \"HDFC 1234\"). Leave empty if absent.")
        appendLine("currency: ISO currency code when shown or implied.")
        appendLine("date: exact transaction date visible in YYYY-MM-DD format (today is ${LocalDate.now()}). Leave empty if absent.")
        appendLine("time: exact transaction time visible in 24-hour HH:mm format (e.g. 14:35). Leave empty if absent.")
        appendLine("reference: UTR, UPI ref no, transaction ID, or order ID if visible. Leave empty if absent.")
        appendLine("loanDirection: ONLY from the User note (never guess from the receipt text): \"REPAYMENT\" if the user says repaid/returned/paid back, \"LENT\" if they say lent/loan, \"BORROWED\" if they say borrowed; otherwise \"NONE\".")
        appendLine("person: ONLY from the User note when loanDirection is LENT, BORROWED, or REPAYMENT (empty string otherwise).")
        appendLine("tags: extract any tags requested in the user note (matching existing tag spellings when close). Empty array [] if none.")
        appendLine("note: ONLY fill if the user explicitly writes \"note:\" or \"notes:\" followed by text. Otherwise leave empty \"\".")
        if (expenseCategories.isNotEmpty()) {
            appendLine("Allowed expense categories (exact names only): ${expenseCategories.joinToString(", ")}")
        }
        if (incomeCategories.isNotEmpty()) {
            appendLine("Allowed income categories (exact names only): ${incomeCategories.joinToString(", ")}")
        }
        if (existingTags.isNotEmpty()) {
            appendLine("Existing tags: ${existingTags.joinToString(", ")}")
        }
        if (userNote.isNotBlank()) {
            appendLine("User note: $userNote")
        }
    }.trim()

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

    /**
     * Extracts text after an explicit "note:" or "notes:" label in the user's caption message.
     * Stops at newlines, hashtags, or another inline field label so field overrides never leak into notes.
     */
    private fun extractExplicitNote(text: String): String? {
        val match = EXPLICIT_NOTE_REGEX.find(text) ?: return null
        val value = match.groupValues[1]
            .replace(TRAILING_FIELD_LABEL_REGEX, "")
            .trim()
            .trimEnd(',', ';')
            .trim()
        return value.takeIf {
            it.isNotEmpty() &&
                !it.equals("none", ignoreCase = true) &&
                !it.equals("no note", ignoreCase = true) &&
                !it.equals("no notes", ignoreCase = true) &&
                !it.equals("nil", ignoreCase = true) &&
                !it.equals("null", ignoreCase = true)
        }
    }

    private companion object {
        const val TAG = "ReceiptAiExtractor"
        const val MIN_OCR_CHARS = 10
        val EXPLICIT_NOTE_REGEX = Regex("(?i)\\bnotes?\\s*:\\s*([^\\n;#]+)")
        val TRAILING_FIELD_LABEL_REGEX = Regex("(?i)\\s+(?:where|merchant|category|tags?|account|date|time|ref|reference|lent|borrowed|repay|repayment|person)\\s*:.*$")
        val REPAYMENT_INTENT_REGEX = Regex("(?i)\\b(repay|repaid|repayment|returned|paid\\s+back|gave\\s+back|settle|settled)\\b")
        val LENT_INTENT_REGEX = Regex("(?i)\\b(lent|lend|loan|advance)\\b")
        val BORROWED_INTENT_REGEX = Regex("(?i)\\b(borrowed|borrow|owe|owed)\\b")
        val RECEIPT_JSON_SCHEMA = """
            {"items":[{"amount":number,"merchant":string,"category":string,"type":"EXPENSE|INCOME","account":string,"currency":string,"date":"YYYY-MM-DD","time":"HH:mm","days_ago":number,"reference":string,"loanDirection":"NONE|LENT|BORROWED|REPAYMENT","person":string,"tags":[string],"note":string}]}
        """.trimIndent()
    }
}
