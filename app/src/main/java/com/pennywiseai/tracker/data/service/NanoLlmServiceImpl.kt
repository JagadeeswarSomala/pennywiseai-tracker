package com.pennywiseai.tracker.data.service

import android.util.Log
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.internal.JsonExtractor
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.AiStatus
import com.local.nanobridge.coreai.model.ChatMessage
import com.local.nanobridge.coreai.model.ChatRole
import com.local.nanobridge.coreai.model.GenerationOptions
import com.local.nanobridge.coreai.model.GenerationRequest
import com.local.nanobridge.coreai.model.StreamEvent
import com.pennywiseai.tracker.data.repository.CategoryRepository
import com.pennywiseai.tracker.domain.category.CategoryTaxonomyResolver
import com.pennywiseai.tracker.domain.service.LlmEvent
import com.pennywiseai.tracker.domain.service.LlmService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import java.time.LocalDate
import javax.inject.Inject
import javax.inject.Singleton

/**
 * [LlmService] implementation backed by on-device Gemini Nano via Android AICore
 * (`NanoBridge/core-ai`), replacing Qwen 2.5 / LiteRT-LM.
 *
 * When tools are enabled, Gemini Nano emits a compact JSON intent envelope at
 * temperature 0.0 instead of relying on fragile multi-parameter OpenAPI tool syntax,
 * and every category field is validated against the user's closed taxonomy.
 */
@Singleton
class NanoLlmServiceImpl @Inject constructor(
    private val localAiClient: LocalAiClient,
    private val categoryRepository: CategoryRepository
) : LlmService {

    private val lifecycle = Mutex()
    private val json = Json { ignoreUnknownKeys = true; isLenient = true }

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var activeConversation: Boolean = false

    private var baseSystemPrompt: String = ""
    private var withTools: Boolean = false
    private val history = mutableListOf<ChatMessage>()

    override suspend fun initialize(modelPath: String): Result<Unit> = lifecycle.withLock {
        val status = localAiClient.getStatus()
        if (status != AiStatus.AVAILABLE) {
            return@withLock Result.failure(
                IllegalStateException(
                    when (status) {
                        AiStatus.DOWNLOADABLE -> "Gemini Nano is ready to download via AICore."
                        AiStatus.DOWNLOADING -> "Gemini Nano is currently downloading via AICore."
                        AiStatus.UNAVAILABLE -> "Gemini Nano (AICore) is not available on this device."
                        AiStatus.AVAILABLE -> "Ready"
                    }
                )
            )
        }
        val warmup = localAiClient.warmup()
        if (warmup is AiResult.Failure) {
            Log.w(TAG, "Gemini Nano warmup warning: ${warmup.error.message}")
        }
        initialized = true
        Result.success(Unit)
    }

    override suspend fun createConversation(
        systemPrompt: String,
        history: List<Pair<String, Boolean>>,
        withTools: Boolean
    ): Result<Unit> = lifecycle.withLock {
        if (!initialized) {
            val init = localAiClient.getStatus()
            if (init != AiStatus.AVAILABLE) {
                return@withLock Result.failure(IllegalStateException("Gemini Nano is not ready ($init)"))
            }
            initialized = true
        }
        this.baseSystemPrompt = systemPrompt
        this.withTools = withTools
        this.history.clear()
        history.forEach { (text, isUser) ->
            if (text.isNotBlank()) {
                this.history.add(
                    ChatMessage(
                        role = if (isUser) ChatRole.USER else ChatRole.MODEL,
                        text = text
                    )
                )
            }
        }
        activeConversation = true
        Result.success(Unit)
    }

    override fun sendMessageEvents(message: String): Flow<LlmEvent> = flow {
        val userTurn = ChatMessage(role = ChatRole.USER, text = message)
        val snapshotHistory = lifecycle.withLock {
            history.add(userTurn)
            history.toList()
        }

        if (withTools) {
            val routerSystem = buildIntentRouterPrompt(baseSystemPrompt)
            val request = GenerationRequest(
                messages = snapshotHistory.takeLast(MAX_ROUTER_MESSAGES),
                systemInstruction = routerSystem,
                options = GenerationOptions(
                    temperature = 0.0f,
                    maxOutputTokens = 384
                )
            )
            when (val result = localAiClient.generate(request)) {
                is AiResult.Success -> {
                    val raw = result.data.text
                    Log.d(TAG, "Router raw output: $raw")
                    val visibleCategories = runCatching {
                        categoryRepository.getVisibleCategories().first()
                    }.getOrDefault(emptyList())
                    val expenseCategories = visibleCategories.filter { !it.isIncome }.map { it.name }
                    val incomeCategories = visibleCategories.filter { it.isIncome }.map { it.name }
                    val events = parseRouterOutput(raw, expenseCategories, incomeCategories)
                    val assistantSummary = events.filterIsInstance<LlmEvent.Text>().joinToString("") { it.delta }
                    if (assistantSummary.isNotBlank()) {
                        lifecycle.withLock {
                            history.add(ChatMessage(role = ChatRole.MODEL, text = assistantSummary))
                        }
                    }
                    events.forEach { emit(it) }
                }
                is AiResult.Failure -> {
                    throw IllegalStateException(result.error.message)
                }
            }
        } else {
            val request = GenerationRequest(
                messages = snapshotHistory,
                systemInstruction = baseSystemPrompt.ifBlank { null },
                options = GenerationOptions(
                    temperature = 0.2f,
                    maxOutputTokens = 512
                )
            )
            val replyBuilder = StringBuilder()
            localAiClient.generateStream(request).collect { event ->
                when (event) {
                    is StreamEvent.Delta -> {
                        replyBuilder.append(event.text)
                        emit(LlmEvent.Text(event.text))
                    }
                    is StreamEvent.Thought -> Unit
                    is StreamEvent.Completed -> {
                        if (replyBuilder.isEmpty() && event.response.text.isNotBlank()) {
                            replyBuilder.append(event.response.text)
                            emit(LlmEvent.Text(event.response.text))
                        }
                    }
                    is StreamEvent.Failed -> throw IllegalStateException(event.error.message)
                }
            }
            if (replyBuilder.isNotEmpty()) {
                lifecycle.withLock {
                    history.add(ChatMessage(role = ChatRole.MODEL, text = replyBuilder.toString()))
                }
            }
        }
    }.flowOn(Dispatchers.IO)

    override fun hasActiveConversation(): Boolean = activeConversation

    override suspend fun closeConversation() = lifecycle.withLock {
        activeConversation = false
        history.clear()
    }

    override suspend fun reset() = lifecycle.withLock {
        activeConversation = false
        history.clear()
        initialized = false
    }

    override fun isInitialized(): Boolean = initialized

    override suspend fun tokenCount(): Int? {
        val snapshot = lifecycle.withLock {
            if (!activeConversation) return null
            GenerationRequest(
                messages = history.toList(),
                systemInstruction = baseSystemPrompt.ifBlank { null }
            )
        }
        return when (val result = localAiClient.countTokens(snapshot)) {
            is AiResult.Success -> result.data
            is AiResult.Failure -> null
        }
    }

    private fun buildIntentRouterPrompt(contextPrompt: String): String {
        val currentYear = LocalDate.now().year.toString()
        return """
            You are PennyWise's intent router. Respond ONLY with a single valid JSON object (no markdown, no explanation).
            Today's year is $currentYear.

            Choose the best tool for the user's latest message:
            1. Spending lookup ("how much did I spend", "top expenses this year", "explain my expenses", "top categories"):
               {"tool":"${PennyWiseTools.QUERY_SPENDING}","arguments":{"period":"this_month|last_month|this_week|last_week|today|yesterday|YYYY-MM|YYYY","from":"","to":"","category":"","merchant":"","groupBy":"none|category|merchant|account"}}
               - For "this year", "expenses in $currentYear", or "explain my expenses" with no date, use period="$currentYear" and groupBy="category".
               - For "top categories" or "biggest categories", use groupBy="category".
               - For "top merchants", use groupBy="merchant".
               - For a single total like "spending this month", use groupBy="none".
            2. Spending comparison ("compare with last month", "vs last week"):
               {"tool":"${PennyWiseTools.COMPARE_SPENDING}","arguments":{"period":"month|week","category":""}}
            3. Budgets or bills ("budget left", "bills due", "upcoming bills"):
               {"tool":"${PennyWiseTools.PLANNING_STATUS}","arguments":{"kind":"budget|bills"}}
            4. Record transactions ("paid 450 for lunch at Haldiram's", "received 5000 refund"):
               {"tool":"${PennyWiseTools.ADD_TRANSACTIONS}","arguments":{"items":[{"amount":0,"merchant":"","category":"","type":"EXPENSE|INCOME","account":"","currency":"","days_ago":0}]}}
            5. Update an existing transaction ("change uber yesterday to Transportation"):
               {"tool":"${PennyWiseTools.UPDATE_TRANSACTION}","arguments":{"merchant":"","amount":0,"daysAgo":-1,"newCategory":"","newMerchant":""}}
            6. Delete an existing transaction ("delete the starbucks coffee from yesterday"):
               {"tool":"${PennyWiseTools.DELETE_TRANSACTION}","arguments":{"merchant":"","amount":0,"daysAgo":-1}}
            7. Only for greetings or questions unrelated to finance/data:
               {"tool":"none","reply":"short friendly answer"}

            Context from the user's ledger (use ONLY exact known category names):
            $contextPrompt
        """.trimIndent()
    }

    private fun parseRouterOutput(
        raw: String,
        expenseCategories: List<String>,
        incomeCategories: List<String>
    ): List<LlmEvent> {
        val extracted = JsonExtractor.extractJson(raw)
        if (extracted == null) {
            return listOf(LlmEvent.Text(raw.trim()))
        }
        return try {
            val root = json.parseToJsonElement(extracted).jsonObject
            val toolName = (root["tool"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
            if (toolName.isEmpty() || toolName.equals("none", ignoreCase = true)) {
                val reply = (root["reply"] as? JsonPrimitive)?.contentOrNull
                    ?: (root["text"] as? JsonPrimitive)?.contentOrNull
                    ?: raw.trim()
                listOf(LlmEvent.Text(reply))
            } else {
                val argsElement = root["arguments"] as? JsonObject ?: JsonObject(emptyMap())
                val rawArgsMap = jsonObjectToMap(argsElement)
                val normalizedArgs = normalizeToolArguments(toolName, rawArgsMap, expenseCategories, incomeCategories)
                listOf(LlmEvent.ToolCall(name = toolName, arguments = normalizedArgs))
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse router JSON, falling back to plain text: ${e.message}")
            listOf(LlmEvent.Text(raw.trim()))
        }
    }

    private fun normalizeToolArguments(
        toolName: String,
        args: Map<String, Any?>,
        expenseCategories: List<String>,
        incomeCategories: List<String>
    ): Map<String, Any?> {
        val allCategories = (expenseCategories + incomeCategories).distinct()
        if (allCategories.isEmpty()) return args

        return when (toolName) {
            PennyWiseTools.ADD_TRANSACTIONS -> {
                val items = (args["items"] as? List<*>)?.map { item ->
                    val map = (item as? Map<*, *>)?.entries?.associate { (k, v) -> k.toString() to v }?.toMutableMap()
                        ?: return@map item
                    val isIncome = map["type"]?.toString()?.equals("INCOME", ignoreCase = true) == true
                    val allowed = if (isIncome && incomeCategories.isNotEmpty()) incomeCategories else expenseCategories.ifEmpty { allCategories }
                    val fallback = if (isIncome) "Income" else "Others"
                    map["category"] = CategoryTaxonomyResolver.resolveCategory(
                        rawCategory = map["category"]?.toString(),
                        allowedCategories = allowed,
                        fallback = fallback
                    )
                    map
                } ?: return args
                args.toMutableMap().apply { put("items", items) }
            }
            PennyWiseTools.UPDATE_TRANSACTION -> {
                val rawNew = args["newCategory"]?.toString()?.trim().orEmpty()
                if (rawNew.isEmpty()) args
                else args.toMutableMap().apply {
                    put("newCategory", CategoryTaxonomyResolver.resolveCategory(rawNew, allCategories))
                }
            }
            PennyWiseTools.QUERY_SPENDING, PennyWiseTools.COMPARE_SPENDING -> {
                val rawCat = args["category"]?.toString()?.trim().orEmpty()
                if (rawCat.isEmpty()) args
                else args.toMutableMap().apply {
                    put("category", CategoryTaxonomyResolver.resolveCategory(rawCat, allCategories, fallback = ""))
                }
            }
            else -> args
        }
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
        const val TAG = "NanoLlmService"
        const val MAX_ROUTER_MESSAGES = 6
    }
}
