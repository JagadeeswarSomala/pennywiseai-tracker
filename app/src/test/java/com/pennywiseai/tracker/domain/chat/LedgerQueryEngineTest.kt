package com.pennywiseai.tracker.domain.chat

import com.pennywiseai.tracker.data.database.entity.LoanDirection
import com.pennywiseai.tracker.data.database.entity.LoanEntity
import com.pennywiseai.tracker.data.database.entity.LoanStatus
import com.pennywiseai.tracker.data.database.entity.TransactionEntity
import com.pennywiseai.tracker.data.database.entity.TransactionType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.math.BigDecimal
import java.time.LocalDate
import java.time.LocalDateTime

class LedgerQueryEngineTest {

    private val today = LocalDate.of(2026, 12, 29)

    private val sampleTxns = listOf(
        tx(1, "Swiggy", 450, "Food & Dining", LocalDateTime.of(2026, 12, 10, 13, 0)),
        tx(2, "Agro Store", 55000, "Others", LocalDateTime.of(2026, 12, 12, 10, 0)),
        tx(3, "Big Basket", 1200, "Groceries", LocalDateTime.of(2026, 12, 12, 18, 0)),
        tx(4, "Builder", 75000, "Others", LocalDateTime.of(2026, 11, 5, 9, 0)),
    )

    private val txTags = mapOf(
        2L to listOf("home", "fertilizer"),
        3L to listOf("home"),
        1L to listOf("self"),
    )

    @Test
    fun `list mode with minAmount filters and sorts descending`() {
        val result = LedgerQueryEngine.execute(
            query = LedgerQuery(mode = "list", period = "2026", minAmount = BigDecimal("50000")),
            transactions = sampleTxns,
            txTags = txTags,
            baseCurrency = "INR",
            today = today
        )
        assertEquals(2, result.snapshot.matchedCount)
        assertTrue(result.text.contains("Builder"))
        assertTrue(result.text.contains("Agro Store"))
        assertTrue(result.text.indexOf("Builder") < result.text.indexOf("Agro Store"))
    }

    @Test
    fun `group_by date respects category and limit`() {
        val result = LedgerQueryEngine.execute(
            query = LedgerQuery(mode = "group_by", groupBy = "date", category = "Others", period = "2026", limit = 2),
            transactions = sampleTxns,
            txTags = txTags,
            baseCurrency = "INR",
            today = today
        )
        assertEquals(2, result.snapshot.matchedCount)
        assertTrue(result.text.contains("Top 2 by date"))
        assertTrue(result.text.contains("5 Nov 2026"))
        assertTrue(result.text.contains("12 Dec 2026"))
    }

    @Test
    fun `tag filter sums only matching tag`() {
        val result = LedgerQueryEngine.execute(
            query = LedgerQuery(mode = "total", tag = "home", period = "2026"),
            transactions = sampleTxns,
            txTags = txTags,
            baseCurrency = "INR",
            today = today
        )
        assertEquals(2, result.snapshot.matchedCount)
        assertEquals(0, BigDecimal("56200").compareTo(result.snapshot.totalsByCurrency["INR"]))
    }

    @Test
    fun `person_ledger computes net open balance`() {
        val loans = listOf(
            LoanEntity(
                id = 1,
                personName = "Rahul",
                direction = LoanDirection.LENT,
                originalAmount = BigDecimal("5000"),
                remainingAmount = BigDecimal("2000"),
                currency = "INR",
                status = LoanStatus.ACTIVE
            )
        )
        val result = LedgerQueryEngine.formatPersonLedger("Rahul", loans, "INR")
        assertTrue(result.text.contains("Rahul"))
        assertTrue(result.text.contains("owes you"))
        assertEquals(1, result.snapshot.matchedCount)
    }

    private fun tx(
        id: Long,
        merchant: String,
        amount: Int,
        category: String,
        dateTime: LocalDateTime
    ) = TransactionEntity(
        id = id,
        merchantName = merchant,
        amount = BigDecimal(amount),
        currency = "INR",
        category = category,
        transactionType = TransactionType.EXPENSE,
        dateTime = dateTime,
        transactionHash = "hash-$id"
    )
}
