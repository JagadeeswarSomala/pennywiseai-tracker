package com.pennywiseai.tracker.data.service

import com.pennywiseai.tracker.data.preferences.UserPreferencesRepository
import com.pennywiseai.tracker.data.repository.LoanRepository
import com.pennywiseai.tracker.data.repository.TagRepository
import com.pennywiseai.tracker.data.repository.TransactionRepository
import com.pennywiseai.tracker.domain.chat.LastSeenSnapshot
import com.pennywiseai.tracker.domain.chat.LedgerExecutionResult
import com.pennywiseai.tracker.domain.chat.LedgerQuery
import com.pennywiseai.tracker.domain.chat.LedgerQueryEngine
import kotlinx.coroutines.flow.first
import java.time.LocalDate
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Executes [LedgerQuery] plans and friend loan queries against Room repositories,
 * and remembers the latest [LastSeenSnapshot] so follow-up chat questions can
 * summarize, dig deeper, or refine the data already shown on screen.
 */
@Singleton
class LedgerQueryRunner @Inject constructor(
    private val transactionRepository: TransactionRepository,
    private val tagRepository: TagRepository,
    private val loanRepository: LoanRepository,
    private val userPreferencesRepository: UserPreferencesRepository
) {
    @Volatile
    var lastSeen: LastSeenSnapshot? = null
        private set

    fun clearContext() {
        lastSeen = null
    }

    suspend fun runQuery(query: LedgerQuery, today: LocalDate = LocalDate.now()): LedgerExecutionResult {
        val baseCurrency = userPreferencesRepository.baseCurrency.first()
        val range = LedgerQueryEngine.resolveDateRange(query, today)
        val rows = transactionRepository.getTransactionsBetweenDatesList(range.startDateTime, range.endDateTime)
        val txTags = tagRepository.observeTransactionTagNames().first()
        val prevRows = if (query.mode.equals("compare", ignoreCase = true)) {
            val prevRange = LedgerQueryEngine.previousPeriod(range)
            transactionRepository.getTransactionsBetweenDatesList(prevRange.startDateTime, prevRange.endDateTime)
        } else {
            null
        }
        val result = LedgerQueryEngine.execute(
            query = query,
            transactions = rows,
            txTags = txTags,
            baseCurrency = baseCurrency,
            today = today,
            previousPeriodTransactions = prevRows
        )
        lastSeen = result.snapshot
        return result
    }

    suspend fun runPlan(queries: List<LedgerQuery>, today: LocalDate = LocalDate.now()): LedgerExecutionResult {
        if (queries.size == 1) return runQuery(queries.first(), today)
        val results = queries.take(MAX_STEPS).map { runQuery(it, today) }
        val combinedText = results.joinToString("\n\n") { it.text }
        val last = results.last().snapshot
        val combinedSnapshot = last.copy(
            title = results.joinToString(" + ") { it.snapshot.title },
            formattedOutput = combinedText
        )
        lastSeen = combinedSnapshot
        return LedgerExecutionResult(text = combinedText, snapshot = combinedSnapshot)
    }

    suspend fun runPersonLedger(person: String?): LedgerExecutionResult {
        val baseCurrency = userPreferencesRepository.baseCurrency.first()
        val loans = loanRepository.getAllLoans().first()
        val result = LedgerQueryEngine.formatPersonLedger(person, loans, baseCurrency)
        lastSeen = result.snapshot
        return result
    }

    private companion object {
        const val MAX_STEPS = 3
    }
}
