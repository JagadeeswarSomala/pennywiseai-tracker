package com.pennywiseai.tracker.data.service

/**
 * Tool identifiers used by chat intent routing and reply presentation.
 *
 * Previously annotated for LiteRT-LM / Qwen 2.5 tool calling; now routed via
 * Gemini Nano structured JSON extraction in [NanoLlmServiceImpl].
 */
object PennyWiseTools {
    const val COMPARE_SPENDING = "compare_spending"
    const val ADD_TRANSACTIONS = "add_transactions"
    const val QUERY_SPENDING = "query_spending"
    const val PLANNING_STATUS = "planning_status"
    const val DELETE_TRANSACTION = "delete_transaction"
    const val UPDATE_TRANSACTION = "update_transaction"
}
