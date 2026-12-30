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
import com.pennywiseai.tracker.data.repository.TagRepository
import com.pennywiseai.tracker.domain.category.CategoryTaxonomyResolver
import com.pennywiseai.tracker.domain.chat.LedgerQuery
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
import java.math.BigDecimal
import java.time.LocalDate
import javax.inject.Inject
import javax.inject.Singleton

/**
 * [LlmService] implementation backed by on-device Gemini Nano (`nano-v3`, 32K context)
 * via Android AICore (`NanoBridge/core-ai`).
 *
 * Uses a unified composable [LedgerQuery] tool (plus `steps: [...]` chaining),
 * `person_ledger` for friend IOUs, and `explain_last` so users can truly chat
 * about, summarize, or dig deeper into the exact numbers already shown on screen.
 */
@Singleton
class NanoLlmServiceImpl @Inject constructor(
    private val localAiClient: LocalAiClient,
    private val categoryRepository: CategoryRepository,
    private val tagRepository: TagRepository,
    private val ledgerQueryRunner: LedgerQueryRunner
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

        if (!withTools) {
            val request = GenerationRequest(
                messages = snapshotHistory,
                systemInstruction = baseSystemPrompt.ifBlank { null },
                options = GenerationOptions(temperature = 0.2f, maxOutputTokens = 512)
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
            return@flow
        }

        val visibleCategories = runCatching { categoryRepository.getVisibleCategories().first() }.getOrDefault(emptyList())
        val expenseCategories = visibleCategories.filter { !it.isIncome }.map { it.name }
        val incomeCategories = visibleCategories.filter { it.isIncome }.map { it.name }
        val existingTags = runCatching { tagRepository.observeAllTagNames().first() }.getOrDefault(emptyList())
        val lastSeen = ledgerQueryRunner.lastSeen

        val routerSystem = buildIntentRouterPrompt(
            contextPrompt = baseSystemPrompt,
            existingTags = existingTags,
            lastSeenContext = lastSeen?.toPromptContext(maxChars = 1500)
        )
        val request = GenerationRequest(
            messages = snapshotHistory.takeLast(MAX_ROUTER_MESSAGES),
            systemInstruction = routerSystem,
            options = GenerationOptions(temperature = 0.0f, maxOutputTokens = 256)
        )

        val startNs = System.nanoTime()
        when (val result = localAiClient.generate(request)) {
            is AiResult.Success -> {
                val latencyMs = (System.nanoTime() - startNs) / 1_000_000
                val raw = result.data.text
                Log.d(TAG, "Router (${latencyMs}ms): $raw")

                val events = handleRouterOutput(
                    raw = raw,
                    userMessage = message,
                    latencyMs = latencyMs,
                    expenseCategories = expenseCategories,
                    incomeCategories = incomeCategories,
                    existingTags = existingTags
                )
                val assistantSummary = events.filterIsInstance<LlmEvent.Text>().joinToString("") { it.delta }
                if (assistantSummary.isNotBlank()) {
                    lifecycle.withLock {
                        history.add(ChatMessage(role = ChatRole.MODEL, text = assistantSummary.take(1500)))
                    }
                }
                events.forEach { emit(it) }
            }
            is AiResult.Failure -> {
                val latencyMs = (System.nanoTime() - startNs) / 1_000_000
                ChatDebugLog.record(
                    stage = "ROUTER_FAILURE",
                    userMessage = message,
                    latencyMs = latencyMs,
                    note = "${result.error.code}: ${result.error.message}"
                )
                throw IllegalStateException(result.error.message)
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
        ledgerQueryRunner.clearContext()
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

    private suspend fun handleRouterOutput(
        raw: String,
        userMessage: String,
        latencyMs: Long,
        expenseCategories: List<String>,
        incomeCategories: List<String>,
        existingTags: List<String>
    ): List<LlmEvent> {
        val extracted = JsonExtractor.extractJson(raw)
        if (extracted == null) {
            ChatDebugLog.record("ROUTER_TEXT_NO_JSON", userMessage, latencyMs, raw)
            return listOf(LlmEvent.Text(raw.trim()))
        }

        val root = runCatching { json.parseToJsonElement(extracted).jsonObject }.getOrElse { e ->
            ChatDebugLog.record("ROUTER_PARSE_ERROR", userMessage, latencyMs, raw, note = e.message)
            return listOf(LlmEvent.Text(raw.trim()))
        }

        val toolName = (root["tool"] as? JsonPrimitive)?.contentOrNull?.trim().orEmpty()
        val stepsElement = root["steps"] as? JsonArray

        // 1. Multi-step query_ledger plan
        if (stepsElement != null && stepsElement.isNotEmpty()) {
            val queries = stepsElement.mapNotNull { el ->
                (el as? JsonObject)?.let { parseLedgerQuery(jsonObjectToMap(it), expenseCategories, incomeCategories, existingTags) }
            }
            if (queries.isNotEmpty()) {
                val res = ledgerQueryRunner.runPlan(queries)
                ChatDebugLog.record(
                    stage = "QUERY_LEDGER_PLAN",
                    userMessage = userMessage,
                    latencyMs = latencyMs,
                    rawOutput = raw,
                    parsedTool = "steps(${queries.size})",
                    note = "matched=${res.snapshot.matchedCount}"
                )
                return listOf(LlmEvent.Text(res.text))
            }
        }

        val argsMap = (root["arguments"] as? JsonObject)?.let(::jsonObjectToMap) ?: emptyMap()

        // 2. Unified query_ledger (single call)
        if (toolName.equals(PennyWiseTools.QUERY_LEDGER, ignoreCase = true) ||
            toolName.equals(PennyWiseTools.QUERY_SPENDING, ignoreCase = true) ||
            toolName.equals(PennyWiseTools.TOP_DATES, ignoreCase = true) ||
            toolName.equals(PennyWiseTools.LIST_TRANSACTIONS, ignoreCase = true)
        ) {
            val mappedArgs = argsMap.toMutableMap()
            if (toolName.equals(PennyWiseTools.TOP_DATES, ignoreCase = true)) {
                mappedArgs["mode"] = "group_by"
                mappedArgs["groupBy"] = "date"
            } else if (toolName.equals(PennyWiseTools.LIST_TRANSACTIONS, ignoreCase = true)) {
                mappedArgs["mode"] = "list"
            }
            val query = parseLedgerQuery(mappedArgs, expenseCategories, incomeCategories, existingTags)
            val res = ledgerQueryRunner.runQuery(query)
            ChatDebugLog.record(
                stage = "QUERY_LEDGER",
                userMessage = userMessage,
                latencyMs = latencyMs,
                rawOutput = raw,
                parsedTool = toolName,
                rawArgs = argsMap,
                note = "resolved=$query | matched=${res.snapshot.matchedCount}"
            )
            return listOf(LlmEvent.Text(res.text))
        }

        // 3. Dig-deep / summarize / chat over lastSeen data
        if (toolName.equals(PennyWiseTools.EXPLAIN_LAST, ignoreCase = true)) {
            val explanation = explainLastSeen(userMessage, routerLatencyMs = latencyMs, routerRaw = raw)
            return listOf(LlmEvent.Text(explanation))
        }

        // 4. Friend IOU / Loan ledger
        if (toolName.equals(PennyWiseTools.PERSON_LEDGER, ignoreCase = true)) {
            val person = argsMap["person"]?.toString()?.trim()?.takeIf { it.isNotEmpty() }
            val res = ledgerQueryRunner.runPersonLedger(person)
            ChatDebugLog.record(
                stage = "PERSON_LEDGER",
                userMessage = userMessage,
                latencyMs = latencyMs,
                rawOutput = raw,
                parsedTool = toolName,
                rawArgs = argsMap,
                note = "matched=${res.snapshot.matchedCount}"
            )
            return listOf(LlmEvent.Text(res.text))
        }

        // 5. General chat reply
        if (toolName.isEmpty() || toolName.equals("none", ignoreCase = true)) {
            val reply = (root["reply"] as? JsonPrimitive)?.contentOrNull
                ?: (root["text"] as? JsonPrimitive)?.contentOrNull
                ?: raw.trim()
            ChatDebugLog.record("ROUTER_CHAT", userMessage, latencyMs, raw, parsedTool = "none")
            return listOf(LlmEvent.Text(reply))
        }

        // 6. Action / planning tools handled by LlmRepository (review cards, budgets, bills)
        val normalizedArgs = normalizeActionArguments(toolName, argsMap, expenseCategories, incomeCategories)
        ChatDebugLog.record(
            stage = "ROUTER_ACTION",
            userMessage = userMessage,
            latencyMs = latencyMs,
            rawOutput = raw,
            parsedTool = toolName,
            rawArgs = argsMap,
            normalizedArgs = normalizedArgs
        )
        return listOf(LlmEvent.ToolCall(name = toolName, arguments = normalizedArgs))
    }

    private suspend fun explainLastSeen(
        userMessage: String,
        routerLatencyMs: Long,
        routerRaw: String
    ): String {
        val last = ledgerQueryRunner.lastSeen
            ?: return "I don't have a recent summary on screen yet. Ask me something like \"top spends in 2026\" or \"transactions >= 50000\" first, then I can summarize or dig deeper into it."

        val explainPrompt = """
            You are PennyWise, a concise, accurate personal finance assistant.
            Answer the user's follow-up question strictly using the REAL ledger data below.
            Do NOT invent numbers, dates, or transactions that are not listed below.
            Keep the answer clear, helpful, and concise (bullet points when summarizing).

            ${last.toPromptContext(maxChars = 6000)}
        """.trimIndent()

        val startNs = System.nanoTime()
        return when (val result = localAiClient.generate(
            GenerationRequest.single(
                prompt = userMessage,
                systemInstruction = explainPrompt,
                options = GenerationOptions(temperature = 0.2f, maxOutputTokens = 512)
            )
        )) {
            is AiResult.Success -> {
                val ms = (System.nanoTime() - startNs) / 1_000_000
                ChatDebugLog.record(
                    stage = "EXPLAIN_LAST",
                    userMessage = userMessage,
                    latencyMs = routerLatencyMs + ms,
                    rawOutput = result.data.text,
                    parsedTool = PennyWiseTools.EXPLAIN_LAST,
                    note = "router=${routerLatencyMs}ms explain=${ms}ms routerRaw=${routerRaw.take(120)}"
                )
                result.data.text.trim()
            }
            is AiResult.Failure -> {
                ChatDebugLog.record(
                    stage = "EXPLAIN_LAST_FAILURE",
                    userMessage = userMessage,
                    latencyMs = routerLatencyMs,
                    note = "${result.error.code}: ${result.error.message}"
                )
                "Couldn't generate summary right now: ${result.error.message}"
            }
        }
    }

    private fun parseLedgerQuery(
        args: Map<String, Any?>,
        expenseCategories: List<String>,
        incomeCategories: List<String>,
        existingTags: List<String>
    ): LedgerQuery {
        val allCategories = (expenseCategories + incomeCategories).distinct()
        val rawCat = args["category"]?.toString()?.trim()?.takeIf { it.isNotEmpty() }
        val resolvedCat = if (rawCat != null && allCategories.isNotEmpty()) {
            CategoryTaxonomyResolver.resolveCategory(rawCat, allCategories, fallback = rawCat)
        } else rawCat

        val rawTag = args["tag"]?.toString()?.trim()?.takeIf { it.isNotEmpty() }
        val resolvedTag = if (rawTag != null) {
            CategoryTaxonomyResolver.resolveTags(listOf(rawTag), existingTags, allowNewTags = true).firstOrNull()
        } else null

        val minAmt = (args["minAmount"] as? Number)?.toDouble()?.takeIf { it > 0.0 }?.let { BigDecimal.valueOf(it) }
        val maxAmt = (args["maxAmount"] as? Number)?.toDouble()?.takeIf { it > 0.0 }?.let { BigDecimal.valueOf(it) }
        val limit = (args["limit"] as? Number)?.toInt()

        val rawMode = args["mode"]?.toString()?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
        val explicitGroupBy = args["groupBy"]?.toString()?.trim()?.lowercase()?.takeIf { it.isNotEmpty() && it != "none" }
        val inferredMode = when {
            rawMode == "total" && explicitGroupBy != null -> "group_by"
            rawMode != null -> rawMode
            minAmt != null || maxAmt != null -> "list"
            explicitGroupBy != null -> "group_by"
            else -> "total"
        }

        return LedgerQuery(
            mode = inferredMode,
            period = args["period"]?.toString()?.trim()?.takeIf { it.isNotEmpty() },
            from = args["from"]?.toString()?.trim()?.takeIf { it.isNotEmpty() },
            to = args["to"]?.toString()?.trim()?.takeIf { it.isNotEmpty() },
            category = resolvedCat,
            merchant = args["merchant"]?.toString()?.trim()?.takeIf { it.isNotEmpty() },
            tag = resolvedTag,
            account = args["account"]?.toString()?.trim()?.takeIf { it.isNotEmpty() },
            type = args["type"]?.toString()?.trim()?.uppercase()?.takeIf { it.isNotEmpty() } ?: "EXPENSE",
            minAmount = minAmt,
            maxAmount = maxAmt,
            groupBy = explicitGroupBy ?: "category",
            sortBy = args["sortBy"]?.toString()?.trim()?.lowercase()?.takeIf { it.isNotEmpty() } ?: "amount_desc",
            limit = limit
        )
    }

    private fun buildIntentRouterPrompt(
        contextPrompt: String,
        existingTags: List<String>,
        lastSeenContext: String?
    ): String {
        val currentYear = LocalDate.now().year.toString()
        val tagsLine = if (existingTags.isNotEmpty()) existingTags.joinToString(", ") else "(none yet)"
        val lastLine = if (!lastSeenContext.isNullOrBlank()) {
            "\nLast data shown to the user (use ONLY when the user asks a follow-up about it):\n$lastSeenContext\n"
        } else ""

        return """
            You are PennyWise's intent router. Respond ONLY with ONE valid JSON object (no markdown, no prose).
            Today's date is ${LocalDate.now()}.
            Do NOT carry over category, merchant, or tag from earlier turns unless the user explicitly refers back to it.

            Available tools:
            1. Ledger queries (totals, rankings, lists, comparisons):
               {"tool":"${PennyWiseTools.QUERY_LEDGER}","arguments":{"mode":"total|list|group_by|compare","period":"today|yesterday|this_week|last_week|this_month|last_month|YYYY-MM-DD|YYYY-MM|YYYY|all","from":"","to":"","category":"","merchant":"","tag":"","account":"","type":"EXPENSE|INCOME|ALL","minAmount":0,"maxAmount":0,"groupBy":"category|merchant|account|date|month|day_of_week|tag","sortBy":"amount_desc|amount_asc|date_desc|count_desc","limit":5}}
               - mode="total": single aggregate sum (and average) for the matching filters.
               - mode="list": individual transactions (apply minAmount/maxAmount, sortBy, and limit; default limit 15).
               - mode="group_by": ranked totals grouped by the chosen groupBy dimension (default limit 5).
               - mode="compare": compare the selected period against the immediately preceding period of equal length.
               - Use exact ISO dates in period (YYYY-MM-DD for a single day, YYYY-MM for a month, YYYY for a year) or from/to for custom ranges.
               - Leave any filter empty ("") or 0 when not specified by the user.
               - For multi-part requests, emit {"steps":[{...query_ledger arguments...},{...}]} (up to 3 steps).
            2. Explain, summarize, or analyze the last displayed data:
               {"tool":"${PennyWiseTools.EXPLAIN_LAST}","arguments":{}}
            3. Person-to-person lending/borrowing balances:
               {"tool":"${PennyWiseTools.PERSON_LEDGER}","arguments":{"person":""}}
            4. Budgets or upcoming bills/subscriptions:
               {"tool":"${PennyWiseTools.PLANNING_STATUS}","arguments":{"kind":"budget|bills"}}
            5. Record new transaction(s):
               {"tool":"${PennyWiseTools.ADD_TRANSACTIONS}","arguments":{"items":[{"amount":0,"merchant":"","category":"","type":"EXPENSE|INCOME","account":"","currency":"","days_ago":0,"time":"","reference":"","loanDirection":"NONE|LENT|BORROWED|REPAYMENT","person":"","tags":[],"note":""}]}}
               - merchant (labeled "Where" in the app): shop, payee, or person name (if the user specifies where/merchant, put it here and NOT in note).
               - loanDirection: "REPAYMENT" if a loan/amount was repaid, returned, or paid back; "LENT" if lent/given to a person to be returned; "BORROWED" if borrowed from a person; else "NONE". person: counterparty name when LENT/BORROWED/REPAYMENT.
               - time: 24-hour HH:mm if stated (empty if absent). reference: UTR/UPI ref/order ID if stated (empty if absent).
               - note: ONLY fill if the user explicitly writes "note:" or "notes:" followed by text; otherwise empty "".
            6. Update an existing transaction:
               {"tool":"${PennyWiseTools.UPDATE_TRANSACTION}","arguments":{"merchant":"","amount":0,"daysAgo":-1,"newCategory":"","newMerchant":""}}
            7. Delete an existing transaction:
               {"tool":"${PennyWiseTools.DELETE_TRANSACTION}","arguments":{"merchant":"","amount":0,"daysAgo":-1}}
            8. General greeting or non-data chat:
               {"tool":"none","reply":"short friendly answer"}

            Existing tags: $tagsLine
            $lastLine
            Ledger context (pick ONLY exact category names listed below):
            $contextPrompt
        """.trimIndent()
    }

    private fun normalizeActionArguments(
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
        const val MAX_ROUTER_MESSAGES = 4
    }
}
