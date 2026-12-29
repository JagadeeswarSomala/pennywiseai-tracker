package com.local.nanobridge.coreai

/**
 * Hook invoked around every AICore inference call.
 *
 * - Normal foreground Android apps use [NoOp] (default).
 * - A local HTTP gateway app can plug in an implementation that launches a
 *   translucent foreground overlay (for example, a camera-ring loader) so
 *   AICore permits execution while another app is active.
 */
interface ExecutionInterceptor {
    suspend fun <T> intercept(operation: String, requiresForeground: Boolean, block: suspend () -> T): T

    companion object {
        val NoOp: ExecutionInterceptor = object : ExecutionInterceptor {
            override suspend fun <T> intercept(
                operation: String,
                requiresForeground: Boolean,
                block: suspend () -> T
            ): T = block()
        }
    }
}
