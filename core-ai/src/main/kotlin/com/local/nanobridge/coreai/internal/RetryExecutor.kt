package com.local.nanobridge.coreai.internal

import com.local.nanobridge.coreai.ExecutionInterceptor
import com.local.nanobridge.coreai.model.AiErrorCode
import com.local.nanobridge.coreai.model.AiResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Coordinates single-flight access to AICore and retries transient [AiErrorCode.BUSY] failures
 * using AICore's reported retry delay or exponential backoff.
 *
 * Non-retryable failures such as [AiErrorCode.QUOTA_EXCEEDED] and
 * [AiErrorCode.BACKGROUND_USE_BLOCKED] return immediately without looping.
 */
class RetryExecutor(
    private val interceptor: ExecutionInterceptor = ExecutionInterceptor.NoOp,
    private val maxBusyRetries: Int = 5,
    private val initialBackoffMs: Long = 300L,
    private val maxBackoffMs: Long = 4_000L,
    private val delayFn: suspend (Long) -> Unit = { delay(it) }
) {
    private val mutex = Mutex()

    suspend fun <T> execute(
        operation: String,
        requiresForeground: Boolean = true,
        block: suspend () -> T
    ): AiResult<T> = mutex.withLock {
        interceptor.intercept(operation, requiresForeground) {
            var attempt = 0
            var backoffMs = initialBackoffMs
            while (true) {
                try {
                    return@intercept AiResult.Success(block())
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    val error = AiErrorMapper.map(t)
                    if (error.code == AiErrorCode.BUSY && attempt < maxBusyRetries) {
                        val waitMs = if (error.retryDelayMs > 0L) {
                            error.retryDelayMs.coerceAtMost(maxBackoffMs)
                        } else {
                            backoffMs
                        }
                        attempt++
                        backoffMs = (backoffMs * 2).coerceAtMost(maxBackoffMs)
                        delayFn(waitMs)
                    } else {
                        return@intercept AiResult.Failure(error)
                    }
                }
            }
            @Suppress("UNREACHABLE_CODE")
            error("Unreachable")
        }
    }
}
