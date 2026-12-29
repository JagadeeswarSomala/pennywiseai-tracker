package com.pennywiseai.tracker.data.service

import android.net.Uri
import android.util.Log
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.internal.JsonExtractor
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.OcrLayoutMode
import com.pennywiseai.tracker.data.repository.CategoryRepository
import com.pennywiseai.tracker.domain.category.CategoryTaxonomyResolver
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
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Extracts structured transaction drafts from a receipt photo or UPI screenshot
 * (GPay, PhonePe, Paytm, bank alert) using a two-step hybrid pipeline:
 * 1. On-device ML Kit OCR (`OcrEngine`) for exact digits, amounts, and merchant text.
 * 2. Gemini Nano (`LocalAiClient.extractJson`) to map OCR text onto PennyWise's
 *    closed category taxonomy — falling back to multimodal image input if OCR is sparse.
 */
@Singleton
class ReceiptAiExtractor @Inject constructor(
    private val localAiClient: LocalAiClient,
    private val categoryRepository: CategoryRepository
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

        // Step 1: fast on-device OCR (reads amounts and UPI IDs reliably)
        val ocrText = when (val ocr = localAiClient.recognizeText(image, layoutMode = OcrLayoutMode.COMPACT_PIPE)) {
            is AiResult.Success -> ocr.data.fullText.trim()
            is AiResult.Failure -> {
                Log.w(TAG, "OCR failed (${ocr.error.code}): ${ocr.error.message}")
                ""
            }
        }

        val useMultimodal = ocrText.length < MIN_OCR_CHARS
        val instructions = buildInstructions(expenseCategories, incomeCategories, userNote)

        // Step 2: Gemini Nano structured JSON extraction
        val rawResult = if (!useMultimodal) {
            localAiClient.extractJson(
                input = ocrText,
                jsonSchema = RECEIPT_JSON_SCHEMA,
                extraInstructions = instructions
            )
        } else {
            Log.d(TAG, "OCR text sparse (${ocrText.length} chars); falling back to multimodal Gemini Nano")
            localAiClient.extractJson(
                input = userNote.ifBlank { "Extract the payment transaction(s) visible in this image." },
                jsonSchema = RECEIPT_JSON_SCHEMA,
                extraInstructions = instructions,
                images = listOf(image)
            )
        }

        val rawJson = when (rawResult) {
            is AiResult.Success -> rawResult.data
            is AiResult.Failure -> return@withContext Result.failure(IllegalStateException(rawResult.error.message))
        }

        val parsedItems = parseItems(rawJson)
        if (parsedItems.isEmpty()) {
            return@withContext Result.failure(IllegalStateException("Could not find any transaction details in the image."))
        }

        // Step 3: snap every category strictly onto the user's closed taxonomy
        // and compute exact days_ago from any extracted YYYY-MM-DD date
        val today = java.time.LocalDate.now()
        val normalized = parsedItems.map { item ->
            val map = item.toMutableMap()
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
                runCatching { java.time.LocalDate.parse(rawDate) }.getOrNull()
            } else null
            if (parsedDate != null) {
                val days = java.time.temporal.ChronoUnit.DAYS.between(parsedDate, today).toInt().coerceAtLeast(0)
                map["days_ago"] = days
            }
            map
        }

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
        userNote: String
    ): String = buildString {
        appendLine("Extract the final paid or received transaction(s) from this receipt or UPI screenshot.")
        appendLine("Prefer the GRAND TOTAL / final paid amount, NOT subtotal, tax, discount, or balance.")
        appendLine("For merchant, use the shop, payee, or person name — never a bank/UPI app name like GPay, PhonePe, Paytm, HDFC, or SBI.")
        appendLine("Use type EXPENSE for money paid/sent, INCOME for money received/refund/cashback.")
        appendLine("Use currency ISO code (e.g. INR) when shown or implied by ₹ / Rs.")
        appendLine("date: extract the exact transaction date visible on the receipt/screenshot in YYYY-MM-DD format (today is ${java.time.LocalDate.now()}). Leave empty if no date is visible.")
        appendLine("days_ago: 0 for today or unknown, 1 for yesterday.")
        if (expenseCategories.isNotEmpty()) {
            appendLine("Allowed expense categories (pick ONLY exact names): ${expenseCategories.joinToString(", ")}")
        }
        if (incomeCategories.isNotEmpty()) {
            appendLine("Allowed income categories (pick ONLY exact names): ${incomeCategories.joinToString(", ")}")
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

    private companion object {
        const val TAG = "ReceiptAiExtractor"
        const val MIN_OCR_CHARS = 10
        val RECEIPT_JSON_SCHEMA = """
            {"items":[{"amount":number,"merchant":string,"category":string,"type":"EXPENSE|INCOME","account":string,"currency":string,"date":"YYYY-MM-DD","days_ago":number}]}
        """.trimIndent()
    }
}
