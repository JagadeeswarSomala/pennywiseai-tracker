package com.local.nanobridge.coreai.internal

import com.google.mlkit.genai.common.GenAiException
import com.local.nanobridge.coreai.model.AiError
import com.local.nanobridge.coreai.model.AiErrorCode
import kotlinx.coroutines.CancellationException

/**
 * Translates raw ML Kit / AICore exceptions into clean, actionable [AiError] values.
 */
object AiErrorMapper {

    fun map(throwable: Throwable): AiError {
        if (throwable is CancellationException) {
            return AiError(
                code = AiErrorCode.CANCELLED,
                message = "Request was cancelled.",
                cause = throwable
            )
        }
        val genAi = throwable as? GenAiException ?: findGenAiCause(throwable)
        if (genAi != null) {
            val retryMs = genAi.retryDelay?.toMillis()?.coerceAtLeast(0L) ?: 0L
            return mapGenAiError(
                errorCode = genAi.errorCode,
                retryDelayMs = retryMs,
                aiCoreErrorCode = genAi.aiCoreErrorCode,
                aiCoreErrorType = genAi.aiCoreErrorType,
                rawMessage = genAi.message,
                cause = genAi
            )
        }
        return AiError(
            code = AiErrorCode.UNKNOWN,
            message = throwable.message ?: "Unexpected on-device AI error.",
            cause = throwable
        )
    }

    internal fun mapGenAiError(
        errorCode: Int,
        retryDelayMs: Long = 0L,
        aiCoreErrorCode: Int? = null,
        aiCoreErrorType: Int? = null,
        rawMessage: String? = null,
        cause: Throwable? = null
    ): AiError {
        val (code, friendlyMessage) = when (errorCode) {
            GenAiException.ErrorCode.BUSY ->
                AiErrorCode.BUSY to "On-device AI is busy right now. Please try again in a moment."

            GenAiException.ErrorCode.PER_APP_BATTERY_USE_QUOTA_EXCEEDED ->
                AiErrorCode.QUOTA_EXCEEDED to "Battery usage quota reached for this app. Wait before sending more requests."

            GenAiException.ErrorCode.BACKGROUND_USE_BLOCKED ->
                AiErrorCode.BACKGROUND_USE_BLOCKED to "AICore blocked this request because the app is in the background."

            GenAiException.ErrorCode.REQUEST_TOO_LARGE ->
                AiErrorCode.TOKEN_LIMIT_EXCEEDED to "Input is too long for Gemini Nano's ~4,000-token context window."

            GenAiException.ErrorCode.REQUEST_TOO_SMALL ->
                AiErrorCode.INPUT_TOO_SMALL to "Input is too short for this task (Summarize needs ~400+ characters / ~70 words for articles)."

            GenAiException.ErrorCode.INVALID_INPUT_IMAGE ->
                AiErrorCode.INVALID_IMAGE to "The provided image could not be processed."

            GenAiException.ErrorCode.NOT_ENOUGH_DISK_SPACE ->
                AiErrorCode.NOT_ENOUGH_STORAGE to "Not enough free storage on device to download the AI model."

            GenAiException.ErrorCode.FEATURE_NOT_FOUND ->
                AiErrorCode.FEATURE_NOT_FOUND to "AI feature not found. Ensure AICore is updated, online briefly for setup, and the bootloader is locked."

            GenAiException.ErrorCode.NEEDS_SYSTEM_UPDATE ->
                AiErrorCode.NEEDS_SYSTEM_UPDATE to "System or Android AICore update is required."

            GenAiException.ErrorCode.AICORE_INCOMPATIBLE ->
                AiErrorCode.AICORE_INCOMPATIBLE to "Installed Android AICore version is incompatible."

            GenAiException.ErrorCode.NOT_AVAILABLE ->
                AiErrorCode.UNAVAILABLE to "Gemini Nano is not available on this device right now."

            GenAiException.ErrorCode.NOT_SUPPORTED ->
                AiErrorCode.NOT_SUPPORTED to "This feature or configuration is not supported on this device."

            GenAiException.ErrorCode.CANCELLED ->
                AiErrorCode.CANCELLED to "Request was cancelled."

            GenAiException.ErrorCode.STRUCTURED_OUTPUT_MAX_TOKENS_ERROR ->
                AiErrorCode.TOKEN_LIMIT_EXCEEDED to "Structured output ran out of output tokens before closing JSON."

            GenAiException.ErrorCode.STRUCTURED_OUTPUT_REQUEST_ERROR,
            GenAiException.ErrorCode.STRUCTURED_OUTPUT_RESPONSE_ERROR,
            GenAiException.ErrorCode.RESPONSE_PROCESSING_ERROR ->
                AiErrorCode.INVALID_OUTPUT to (rawMessage ?: "Could not parse the model's response.")

            else ->
                AiErrorCode.UNKNOWN to (rawMessage ?: "On-device AI error (code $errorCode).")
        }

        return AiError(
            code = code,
            message = friendlyMessage,
            retryDelayMs = retryDelayMs,
            rawAiCoreErrorCode = aiCoreErrorCode,
            rawAiCoreErrorType = aiCoreErrorType,
            cause = cause
        )
    }

    private fun findGenAiCause(throwable: Throwable): GenAiException? {
        var current: Throwable? = throwable.cause
        var depth = 0
        while (current != null && depth < 6) {
            if (current is GenAiException) return current
            current = current.cause
            depth++
        }
        return null
    }
}
