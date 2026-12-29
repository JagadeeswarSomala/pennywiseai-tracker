package com.local.nanobridge.coreai.model

/**
 * Typed result wrapper so callers never have to catch raw ML Kit exceptions.
 */
sealed interface AiResult<out T> {
    data class Success<T>(val data: T) : AiResult<T>
    data class Failure(val error: AiError) : AiResult<Nothing>

    val isSuccess: Boolean get() = this is Success
    val isFailure: Boolean get() = this is Failure

    fun getOrNull(): T? = (this as? Success)?.data
    fun errorOrNull(): AiError? = (this as? Failure)?.error
}

inline fun <T, R> AiResult<T>.map(transform: (T) -> R): AiResult<R> = when (this) {
    is AiResult.Success -> AiResult.Success(transform(data))
    is AiResult.Failure -> this
}

/**
 * Friendly, actionable error codes mapped from Android AICore / ML Kit errors.
 */
enum class AiErrorCode {
    BUSY,
    QUOTA_EXCEEDED,
    BACKGROUND_USE_BLOCKED,
    TOKEN_LIMIT_EXCEEDED,
    INPUT_TOO_SMALL,
    INVALID_IMAGE,
    NOT_ENOUGH_STORAGE,
    FEATURE_NOT_FOUND,
    NEEDS_SYSTEM_UPDATE,
    AICORE_INCOMPATIBLE,
    UNAVAILABLE,
    NOT_SUPPORTED,
    INVALID_OUTPUT,
    CANCELLED,
    UNKNOWN
}

data class AiError(
    val code: AiErrorCode,
    val message: String,
    val retryDelayMs: Long = 0L,
    val rawAiCoreErrorCode: Int? = null,
    val rawAiCoreErrorType: Int? = null,
    val cause: Throwable? = null
) {
    val isRetryable: Boolean get() = code == AiErrorCode.BUSY
}
