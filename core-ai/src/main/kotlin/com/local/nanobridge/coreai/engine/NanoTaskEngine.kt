package com.local.nanobridge.coreai.engine

import android.content.Context
import com.google.mlkit.genai.imagedescription.ImageDescriberOptions
import com.google.mlkit.genai.imagedescription.ImageDescription
import com.google.mlkit.genai.imagedescription.ImageDescriptionRequest
import com.google.mlkit.genai.proofreading.ProofreaderOptions
import com.google.mlkit.genai.proofreading.Proofreading
import com.google.mlkit.genai.proofreading.ProofreadingRequest
import com.google.mlkit.genai.rewriting.RewriterOptions
import com.google.mlkit.genai.rewriting.Rewriting
import com.google.mlkit.genai.rewriting.RewritingRequest
import com.google.mlkit.genai.summarization.Summarization
import com.google.mlkit.genai.summarization.SummarizationRequest
import com.google.mlkit.genai.summarization.SummarizerOptions
import com.local.nanobridge.coreai.internal.BitmapLoader
import com.local.nanobridge.coreai.internal.RetryExecutor
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.ProofreadInputType
import com.local.nanobridge.coreai.model.RewriteTone
import com.local.nanobridge.coreai.model.SummaryInputType
import com.local.nanobridge.coreai.model.SummaryLanguage
import com.local.nanobridge.coreai.model.SummaryLength
import com.local.nanobridge.coreai.model.TextLanguage
import kotlinx.coroutines.guava.await

/**
 * Wraps ML Kit's turnkey LoRA task APIs (Summarization, Proofreading, Rewriting, Image Description).
 * Each client is created on demand and closed immediately to minimize idle AICore bindings.
 */
internal class NanoTaskEngine(
    private val context: Context,
    private val executor: RetryExecutor
) {

    suspend fun summarize(
        text: String,
        inputType: SummaryInputType,
        length: SummaryLength,
        language: SummaryLanguage,
        autoTruncate: Boolean
    ): AiResult<String> = executor.execute("summarize") {
        val options = SummarizerOptions.builder(context)
            .setInputType(
                when (inputType) {
                    SummaryInputType.ARTICLE -> SummarizerOptions.InputType.ARTICLE
                    SummaryInputType.CONVERSATION -> SummarizerOptions.InputType.CONVERSATION
                }
            )
            .setOutputType(
                when (length) {
                    SummaryLength.ONE_BULLET -> SummarizerOptions.OutputType.ONE_BULLET
                    SummaryLength.TWO_BULLETS -> SummarizerOptions.OutputType.TWO_BULLETS
                    SummaryLength.THREE_BULLETS -> SummarizerOptions.OutputType.THREE_BULLETS
                }
            )
            .setLanguage(
                when (language) {
                    SummaryLanguage.ENGLISH -> SummarizerOptions.Language.ENGLISH
                    SummaryLanguage.JAPANESE -> SummarizerOptions.Language.JAPANESE
                    SummaryLanguage.KOREAN -> SummarizerOptions.Language.KOREAN
                }
            )
            .setLongInputAutoTruncationEnabled(autoTruncate)
            .build()

        val client = Summarization.getClient(options)
        try {
            val request = SummarizationRequest.builder(text).build()
            client.runInference(request).await().summary
        } finally {
            client.close()
        }
    }

    suspend fun proofread(
        text: String,
        inputType: ProofreadInputType,
        language: TextLanguage
    ): AiResult<String> = executor.execute("proofread") {
        val options = ProofreaderOptions.builder(context)
            .setInputType(
                when (inputType) {
                    ProofreadInputType.KEYBOARD -> ProofreaderOptions.InputType.KEYBOARD
                    ProofreadInputType.VOICE -> ProofreaderOptions.InputType.VOICE
                }
            )
            .setLanguage(language.toProofreaderLanguage())
            .build()

        val client = Proofreading.getClient(options)
        try {
            val request = ProofreadingRequest.builder(text).build()
            client.runInference(request).await().results.firstOrNull()?.text.orEmpty()
        } finally {
            client.close()
        }
    }

    suspend fun rewrite(
        text: String,
        tone: RewriteTone,
        language: TextLanguage
    ): AiResult<String> = executor.execute("rewrite") {
        val options = RewriterOptions.builder(context)
            .setOutputType(
                when (tone) {
                    RewriteTone.ELABORATE -> RewriterOptions.OutputType.ELABORATE
                    RewriteTone.EMOJIFY -> RewriterOptions.OutputType.EMOJIFY
                    RewriteTone.SHORTEN -> RewriterOptions.OutputType.SHORTEN
                    RewriteTone.FRIENDLY -> RewriterOptions.OutputType.FRIENDLY
                    RewriteTone.PROFESSIONAL -> RewriterOptions.OutputType.PROFESSIONAL
                    RewriteTone.REPHRASE -> RewriterOptions.OutputType.REPHRASE
                }
            )
            .setLanguage(language.toRewriterLanguage())
            .build()

        val client = Rewriting.getClient(options)
        try {
            val request = RewritingRequest.builder(text).build()
            client.runInference(request).await().results.firstOrNull()?.text.orEmpty()
        } finally {
            client.close()
        }
    }

    suspend fun describeImage(image: AiImage): AiResult<String> = executor.execute("describeImage") {
        val loaded = BitmapLoader.load(context, image)
        val client = ImageDescription.getClient(ImageDescriberOptions.builder(context).build())
        try {
            val request = ImageDescriptionRequest.builder(loaded.bitmap).build()
            client.runInference(request).await().description
        } finally {
            client.close()
            if (loaded.shouldRecycle && !loaded.bitmap.isRecycled) {
                loaded.bitmap.recycle()
            }
        }
    }

    private fun TextLanguage.toProofreaderLanguage(): Int = when (this) {
        TextLanguage.ENGLISH -> ProofreaderOptions.Language.ENGLISH
        TextLanguage.JAPANESE -> ProofreaderOptions.Language.JAPANESE
        TextLanguage.KOREAN -> ProofreaderOptions.Language.KOREAN
        TextLanguage.GERMAN -> ProofreaderOptions.Language.GERMAN
        TextLanguage.FRENCH -> ProofreaderOptions.Language.FRENCH
        TextLanguage.ITALIAN -> ProofreaderOptions.Language.ITALIAN
        TextLanguage.SPANISH -> ProofreaderOptions.Language.SPANISH
    }

    private fun TextLanguage.toRewriterLanguage(): Int = when (this) {
        TextLanguage.ENGLISH -> RewriterOptions.Language.ENGLISH
        TextLanguage.JAPANESE -> RewriterOptions.Language.JAPANESE
        TextLanguage.KOREAN -> RewriterOptions.Language.KOREAN
        TextLanguage.GERMAN -> RewriterOptions.Language.GERMAN
        TextLanguage.FRENCH -> RewriterOptions.Language.FRENCH
        TextLanguage.ITALIAN -> RewriterOptions.Language.ITALIAN
        TextLanguage.SPANISH -> RewriterOptions.Language.SPANISH
    }
}
