package com.pennywiseai.tracker.data.service

/**
 * Tool identifiers used by chat intent routing and reply presentation.
 *
 * Routed via Gemini Nano structured JSON extraction in [NanoLlmServiceImpl].
 */
object PennyWiseTools {
    const val QUERY_LEDGER = "query_ledger"
    const val EXPLAIN_LAST = "explain_last"
    const val PERSON_LEDGER = "person_ledger"
    const val COMPARE_SPENDING = "compare_spending"
    const val ADD_TRANSACTIONS = "add_transactions"
    const val QUERY_SPENDING = "query_spending"
    const val TOP_DATES = "top_dates"
    const val LIST_TRANSACTIONS = "list_transactions"
    const val PLANNING_STATUS = "planning_status"
    const val DELETE_TRANSACTION = "delete_transaction"
    const val UPDATE_TRANSACTION = "update_transaction"
}
