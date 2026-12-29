package com.pennywiseai.tracker.domain.chat

import com.pennywiseai.tracker.data.database.entity.LoanDirection
import com.pennywiseai.tracker.data.database.entity.LoanEntity
import com.pennywiseai.tracker.data.database.entity.LoanStatus
import com.pennywiseai.tracker.data.database.entity.TransactionEntity
import com.pennywiseai.tracker.data.database.entity.TransactionType
import com.pennywiseai.tracker.utils.CurrencyFormatter
import java.math.BigDecimal
import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.YearMonth
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale

/**
 * Composable read/aggregate query specification emitted by Gemini Nano.
 * Replaces fragmented single-purpose stats tools with one unified schema.
 */
data class LedgerQuery(
    val mode: String = "total",          // total | list | group_by | compare
    val period: String? = null,          // this_month | last_month | this_week | last_week | today | yesterday | YYYY-MM | YYYY | all
    val from: String? = null,            // YYYY-MM-DD
    val to: String? = null,              // YYYY-MM-DD
    val category: String? = null,
    val merchant: String? = null,
    val tag: String? = null,
    val account: String? = null,
    val type: String = "EXPENSE",        // EXPENSE | INCOME | ALL
    val minAmount: BigDecimal? = null,
    val maxAmount: BigDecimal? = null,
    val groupBy: String = "category",    // category | merchant | account | date | month | day_of_week | tag
    val sortBy: String = "amount_desc",  // amount_desc | amount_asc | date_desc | count_desc
    val limit: Int? = null
) {
    val resolvedLimit: Int
        get() = (limit ?: if (mode.equals("list", ignoreCase = true)) 15 else 5).coerceIn(1, 30)
}

data class DateRange(val start: LocalDate, val end: LocalDate) {
    val startDateTime: LocalDateTime get() = start.atStartOfDay()
    val endDateTime: LocalDateTime get() = end.atTime(LocalTime.MAX)

    fun label(): String {
        val fmt = DateTimeFormatter.ofPattern("d MMM")
        val sameYear = start.year == end.year
        return if (sameYear) {
            "${start.format(fmt)}–${end.format(fmt)} ${end.year}"
        } else {
            val fmtY = DateTimeFormatter.ofPattern("d MMM yyyy")
            "${start.format(fmtY)}–${end.format(fmtY)}"
        }
    }
}

data class LastSeenSnapshot(
    val query: LedgerQuery?,
    val title: String,
    val formattedOutput: String,
    val matchedCount: Int,
    val totalsByCurrency: Map<String, BigDecimal>,
    val updatedAt: LocalDateTime = LocalDateTime.now()
) {
    fun toPromptContext(maxChars: Int = 6000): String = buildString {
        appendLine("Last displayed data ($title, $matchedCount txns):")
        if (totalsByCurrency.isNotEmpty()) {
            val tot = totalsByCurrency.entries.joinToString(", ") { (cur, amt) ->
                CurrencyFormatter.formatCurrency(amt, cur)
            }
            appendLine("Total: $tot")
        }
        appendLine(formattedOutput.take(maxChars))
    }.trim()
}

data class LedgerExecutionResult(
    val text: String,
    val snapshot: LastSeenSnapshot
)

/**
 * Pure, deterministic execution engine for [LedgerQuery] and friend loan summaries.
 * All arithmetic happens here in Kotlin using [BigDecimal] — never inside the LLM.
 */
object LedgerQueryEngine {

    private val DAY_MONTH = DateTimeFormatter.ofPattern("d MMM")
    private val MONTH_YEAR = DateTimeFormatter.ofPattern("MMM yyyy")

    fun resolveDateRange(query: LedgerQuery, today: LocalDate = LocalDate.now()): DateRange {
        val parsedFrom = query.from?.takeIf { it.isNotBlank() }?.let { runCatching { LocalDate.parse(it.trim()) }.getOrNull() }
        val parsedTo = query.to?.takeIf { it.isNotBlank() }?.let { runCatching { LocalDate.parse(it.trim()) }.getOrNull() }
        if (parsedFrom != null) {
            val end = parsedTo ?: today
            return DateRange(minOf(parsedFrom, end), maxOf(parsedFrom, end))
        }

        val p = query.period?.trim()?.lowercase().orEmpty()
        return when {
            p == "today" -> DateRange(today, today)
            p == "yesterday" -> today.minusDays(1).let { DateRange(it, it) }
            p == "this_week" -> {
                val start = today.with(DayOfWeek.MONDAY)
                DateRange(start, today)
            }
            p == "last_week" -> {
                val start = today.with(DayOfWeek.MONDAY).minusWeeks(1)
                DateRange(start, start.plusDays(6))
            }
            p == "this_month" || p.isEmpty() -> DateRange(today.withDayOfMonth(1), today)
            p == "last_month" -> {
                val ym = YearMonth.from(today).minusMonths(1)
                DateRange(ym.atDay(1), ym.atEndOfMonth())
            }
            p == "last_year" -> {
                val y = today.year - 1
                DateRange(LocalDate.of(y, 1, 1), LocalDate.of(y, 12, 31))
            }
            p == "all" || p == "all_time" -> DateRange(LocalDate.of(2015, 1, 1), today)
            Regex("^\\d{4}$").matches(p) -> {
                val y = p.toInt()
                val end = if (y == today.year) today else LocalDate.of(y, 12, 31)
                DateRange(LocalDate.of(y, 1, 1), end)
            }
            Regex("^\\d{4}-\\d{2}-\\d{2}$").matches(p) -> {
                runCatching { LocalDate.parse(p) }.getOrNull()?.let { DateRange(it, it) }
                    ?: DateRange(today.withDayOfMonth(1), today)
            }
            Regex("^\\d{4}-\\d{2}$").matches(p) -> {
                val ym = YearMonth.parse(p)
                val end = if (ym == YearMonth.from(today)) today else ym.atEndOfMonth()
                DateRange(ym.atDay(1), end)
            }
            else -> DateRange(today.withDayOfMonth(1), today)
        }
    }

    fun previousPeriod(range: DateRange): DateRange {
        val days = java.time.temporal.ChronoUnit.DAYS.between(range.start, range.end) + 1
        return DateRange(range.start.minusDays(days), range.start.minusDays(1))
    }

    fun execute(
        query: LedgerQuery,
        transactions: List<TransactionEntity>,
        txTags: Map<Long, List<String>>,
        baseCurrency: String,
        today: LocalDate = LocalDate.now(),
        previousPeriodTransactions: List<TransactionEntity>? = null
    ): LedgerExecutionResult {
        val range = resolveDateRange(query, today)
        val filtered = filterTransactions(transactions, txTags, query)
        val totals = sumByCurrency(filtered)
        val scopeLabel = buildScopeLabel(query, range)

        val text = when (query.mode.trim().lowercase()) {
            "list" -> formatList(filtered, query, scopeLabel, baseCurrency)
            "group_by", "groupby", "top" -> formatGrouped(filtered, txTags, query, scopeLabel)
            "compare" -> {
                val prevRows = filterTransactions(previousPeriodTransactions.orEmpty(), txTags, query)
                val prevRange = previousPeriod(range)
                formatCompare(totals, filtered.size, sumByCurrency(prevRows), prevRows.size, scopeLabel, prevRange.label())
            }
            else -> formatTotal(filtered, totals, scopeLabel, baseCurrency)
        }

        val snapshot = LastSeenSnapshot(
            query = query,
            title = scopeLabel,
            formattedOutput = text,
            matchedCount = filtered.size,
            totalsByCurrency = totals
        )
        return LedgerExecutionResult(text = text, snapshot = snapshot)
    }

    fun formatPersonLedger(
        personQuery: String?,
        loans: List<LoanEntity>,
        baseCurrency: String
    ): LedgerExecutionResult {
        val query = personQuery?.trim().orEmpty()
        val matched = if (query.isEmpty() || query.equals("all", ignoreCase = true)) {
            loans
        } else {
            loans.filter { it.personName.contains(query, ignoreCase = true) }
        }

        if (matched.isEmpty()) {
            val msg = if (query.isEmpty()) "No person loans/IOUs recorded yet."
            else "No loans or IOUs found for \"$query\"."
            return LedgerExecutionResult(
                text = msg,
                snapshot = LastSeenSnapshot(null, "Person Ledger", msg, 0, emptyMap())
            )
        }

        val grouped = matched.groupBy { it.personName }
        val lines = mutableListOf<String>()
        val netTotals = mutableMapOf<String, BigDecimal>()
        for ((person, list) in grouped) {
            val active = list.filter { it.status == LoanStatus.ACTIVE }
            val byCur = mutableMapOf<String, BigDecimal>()
            for (loan in active) {
                val signed = if (loan.direction == LoanDirection.LENT) loan.remainingAmount else loan.remainingAmount.negate()
                byCur[loan.currency] = (byCur[loan.currency] ?: BigDecimal.ZERO) + signed
                netTotals[loan.currency] = (netTotals[loan.currency] ?: BigDecimal.ZERO) + signed
            }
            val openSummary = byCur.filterValues { it.signum() != 0 }
                .entries.joinToString(", ") { (cur, amt) ->
                    val absFmt = CurrencyFormatter.formatCurrency(amt.abs(), cur)
                    if (amt.signum() > 0) "owes you $absFmt" else "you owe $absFmt"
                }.ifEmpty { "Settled" }
            lines.add("• $person: $openSummary (${list.size} record${if (list.size == 1) "" else "s"})")
            if (query.isNotEmpty()) {
                list.sortedByDescending { it.createdAt }.take(5).forEach { l ->
                    val dir = if (l.direction == LoanDirection.LENT) "Sent" else "Borrowed"
                    val rem = CurrencyFormatter.formatCurrency(l.remainingAmount, l.currency)
                    val orig = CurrencyFormatter.formatCurrency(l.originalAmount, l.currency)
                    lines.add("   - ${l.createdAt.toLocalDate().format(DAY_MONTH)}: $dir $orig (rem: $rem, ${l.status.name.lowercase()})")
                }
            }
        }
        val title = if (query.isEmpty()) "Person Ledger (${grouped.size} people)" else "Person Ledger · $query"
        val text = (listOf("$title:") + lines).joinToString("\n")
        return LedgerExecutionResult(
            text = text,
            snapshot = LastSeenSnapshot(null, title, text, matched.size, netTotals.ifEmpty { mapOf(baseCurrency to BigDecimal.ZERO) })
        )
    }

    private fun filterTransactions(
        transactions: List<TransactionEntity>,
        txTags: Map<Long, List<String>>,
        query: LedgerQuery
    ): List<TransactionEntity> {
        val cat = query.category?.trim()?.takeIf { it.isNotEmpty() }
        val merch = query.merchant?.trim()?.takeIf { it.isNotEmpty() }
        val tagFilter = query.tag?.trim()?.removePrefix("#")?.takeIf { it.isNotEmpty() }
        val acct = query.account?.trim()?.takeIf { it.isNotEmpty() }
        val typeUpper = query.type.trim().uppercase()

        return transactions.filter { tx ->
            if (tx.isDeleted) return@filter false
            val typeOk = when (typeUpper) {
                "INCOME" -> tx.transactionType == TransactionType.INCOME
                "EXPENSE" -> tx.transactionType == TransactionType.EXPENSE || tx.transactionType == TransactionType.CREDIT
                else -> tx.transactionType == TransactionType.EXPENSE ||
                    tx.transactionType == TransactionType.CREDIT ||
                    tx.transactionType == TransactionType.INCOME
            }
            if (!typeOk) return@filter false
            if (cat != null && !tx.category.equals(cat, ignoreCase = true)) return@filter false
            if (merch != null && !tx.merchantName.contains(merch, ignoreCase = true)) return@filter false
            if (acct != null) {
                val acctLabel = "${tx.bankName.orEmpty()} ${tx.accountNumber.orEmpty()}".trim()
                if (!acctLabel.contains(acct, ignoreCase = true)) return@filter false
            }
            if (tagFilter != null) {
                val tags = txTags[tx.id].orEmpty()
                if (tags.none { it.equals(tagFilter, ignoreCase = true) }) return@filter false
            }
            if (query.minAmount != null && tx.amount < query.minAmount) return@filter false
            if (query.maxAmount != null && tx.amount > query.maxAmount) return@filter false
            true
        }
    }

    private fun formatTotal(
        rows: List<TransactionEntity>,
        totals: Map<String, BigDecimal>,
        scopeLabel: String,
        baseCurrency: String
    ): String {
        if (rows.isEmpty()) return "No matching transactions for $scopeLabel."
        val amtText = formatAmounts(totals, baseCurrency)
        val avg = totals.entries.joinToString(", ") { (cur, sum) ->
            val a = sum.divide(BigDecimal.valueOf(rows.size.toLong()), 2, java.math.RoundingMode.HALF_UP)
            CurrencyFormatter.formatCurrency(a, cur)
        }
        return "$scopeLabel:\nTotal: $amtText across ${rows.size} txn${if (rows.size == 1) "" else "s"} (avg $avg)"
    }

    private fun formatList(
        rows: List<TransactionEntity>,
        query: LedgerQuery,
        scopeLabel: String,
        baseCurrency: String
    ): String {
        if (rows.isEmpty()) return "No matching transactions for $scopeLabel."
        val sorted = when (query.sortBy.lowercase()) {
            "amount_desc" -> rows.sortedByDescending { it.amount }
            "amount_asc" -> rows.sortedBy { it.amount }
            else -> if (query.minAmount != null || query.maxAmount != null) {
                rows.sortedByDescending { it.amount }
            } else {
                rows.sortedByDescending { it.dateTime }
            }
        }
        val shown = sorted.take(query.resolvedLimit)
        val tot = formatAmounts(sumByCurrency(rows), baseCurrency)
        val header = "Transactions · $scopeLabel (${rows.size} match${if (rows.size == 1) "" else "es"}, total $tot):"
        val lines = shown.map { tx ->
            val d = tx.dateTime.toLocalDate().format(DAY_MONTH)
            val a = CurrencyFormatter.formatCurrency(tx.amount, tx.currency)
            "• $d · ${tx.merchantName} · $a (${tx.category})"
        }
        val footer = if (rows.size > shown.size) "\n…and ${rows.size - shown.size} more." else ""
        return (listOf(header) + lines).joinToString("\n") + footer
    }

    private fun formatGrouped(
        rows: List<TransactionEntity>,
        txTags: Map<Long, List<String>>,
        query: LedgerQuery,
        scopeLabel: String
    ): String {
        if (rows.isEmpty()) return "No matching transactions for $scopeLabel."
        val groupKey = query.groupBy.trim().lowercase()
        val buckets = mutableMapOf<String, MutableList<TransactionEntity>>()
        for (tx in rows) {
            when (groupKey) {
                "merchant" -> buckets.getOrPut(tx.merchantName.ifBlank { "Unknown" }) { mutableListOf() }.add(tx)
                "account" -> {
                    val key = listOfNotNull(tx.bankName?.takeIf { it.isNotBlank() }, tx.accountNumber?.takeIf { it.isNotBlank() })
                        .joinToString(" ").ifBlank { "Unknown" }
                    buckets.getOrPut(key) { mutableListOf() }.add(tx)
                }
                "date", "day" -> buckets.getOrPut(tx.dateTime.toLocalDate().format(DAY_MONTH) + " ${tx.dateTime.year}") { mutableListOf() }.add(tx)
                "month" -> buckets.getOrPut(YearMonth.from(tx.dateTime.toLocalDate()).format(MONTH_YEAR)) { mutableListOf() }.add(tx)
                "day_of_week", "weekday" -> {
                    val label = tx.dateTime.dayOfWeek.getDisplayName(TextStyle.FULL, Locale.ENGLISH)
                    buckets.getOrPut(label) { mutableListOf() }.add(tx)
                }
                "tag" -> {
                    val tags = txTags[tx.id].orEmpty().ifEmpty { listOf("(untagged)") }
                    tags.forEach { t -> buckets.getOrPut(t) { mutableListOf() }.add(tx) }
                }
                else -> buckets.getOrPut(tx.category.ifBlank { "Others" }) { mutableListOf() }.add(tx)
            }
        }

        val ranked = buckets.entries.map { (k, list) ->
            val totals = sumByCurrency(list)
            val magnitude = totals.values.fold(BigDecimal.ZERO) { acc, v -> acc + v }
            Triple(k, totals, list.size to magnitude)
        }.let { list ->
            when (query.sortBy.lowercase()) {
                "count_desc" -> list.sortedByDescending { it.third.first }
                "amount_asc" -> list.sortedBy { it.third.second }
                else -> list.sortedByDescending { it.third.second }
            }
        }.take(query.resolvedLimit)

        val byLabel = groupKey.replace('_', ' ')
        val header = "Top ${ranked.size} by $byLabel · $scopeLabel:"
        val lines = ranked.mapIndexed { idx, (label, totals, pair) ->
            val amt = totals.entries.joinToString(", ") { (cur, v) -> CurrencyFormatter.formatCurrency(v, cur) }
            "${idx + 1}. $label: $amt (${pair.first} txn${if (pair.first == 1) "" else "s"})"
        }
        return (listOf(header) + lines).joinToString("\n")
    }

    private fun formatCompare(
        currTotals: Map<String, BigDecimal>,
        currCount: Int,
        prevTotals: Map<String, BigDecimal>,
        prevCount: Int,
        currLabel: String,
        prevLabel: String
    ): String {
        val currencies = (currTotals.keys + prevTotals.keys).distinct()
        if (currencies.isEmpty()) return "No transactions to compare between $currLabel and $prevLabel."
        val lines = currencies.map { cur ->
            val c = currTotals[cur] ?: BigDecimal.ZERO
            val p = prevTotals[cur] ?: BigDecimal.ZERO
            val diff = c - p
            val arrow = when {
                diff.signum() > 0 -> "up"
                diff.signum() < 0 -> "down"
                else -> "same"
            }
            val pct = if (p.signum() != 0) {
                val ratio = diff.multiply(BigDecimal(100)).divide(p, 1, java.math.RoundingMode.HALF_UP).abs()
                " ($ratio% $arrow)"
            } else ""
            "• $cur: ${CurrencyFormatter.formatCurrency(c, cur)} vs ${CurrencyFormatter.formatCurrency(p, cur)} · ${CurrencyFormatter.formatCurrency(diff.abs(), cur)} $arrow$pct"
        }
        return (listOf("Comparison · $currLabel ($currCount txns) vs $prevLabel ($prevCount txns):") + lines).joinToString("\n")
    }

    private fun sumByCurrency(rows: List<TransactionEntity>): Map<String, BigDecimal> =
        rows.groupBy { it.currency }.mapValues { (_, list) ->
            list.fold(BigDecimal.ZERO) { acc, tx -> acc + tx.amount }
        }

    private fun formatAmounts(totals: Map<String, BigDecimal>, fallbackCurrency: String): String =
        if (totals.isEmpty()) CurrencyFormatter.formatCurrency(BigDecimal.ZERO, fallbackCurrency)
        else totals.entries.joinToString(", ") { (cur, amt) -> CurrencyFormatter.formatCurrency(amt, cur) }

    private fun buildScopeLabel(query: LedgerQuery, range: DateRange): String = buildString {
        append(range.label())
        query.category?.takeIf { it.isNotBlank() }?.let { append(" · $it") }
        query.merchant?.takeIf { it.isNotBlank() }?.let { append(" · $it") }
        query.tag?.takeIf { it.isNotBlank() }?.let { append(" · #$it") }
        query.minAmount?.let { append(" · >= ${it.stripTrailingZeros().toPlainString()}") }
        query.maxAmount?.let { append(" · <= ${it.stripTrailingZeros().toPlainString()}") }
    }
}
