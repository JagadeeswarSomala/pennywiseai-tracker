package com.local.nanobridge.coreai.model

enum class SummaryInputType {
    ARTICLE,
    CONVERSATION
}

enum class SummaryLength {
    ONE_BULLET,
    TWO_BULLETS,
    THREE_BULLETS
}

enum class SummaryLanguage {
    ENGLISH,
    JAPANESE,
    KOREAN
}

enum class ProofreadInputType {
    KEYBOARD,
    VOICE
}

enum class TextLanguage {
    ENGLISH,
    JAPANESE,
    KOREAN,
    GERMAN,
    FRENCH,
    ITALIAN,
    SPANISH
}

enum class RewriteTone {
    ELABORATE,
    EMOJIFY,
    SHORTEN,
    FRIENDLY,
    PROFESSIONAL,
    REPHRASE
}

enum class OcrScript {
    LATIN,
    DEVANAGARI
}

enum class OcrLayoutMode {
    COMPACT_PIPE,
    SPACED_COLUMNS
}

data class OcrLine(
    val text: String,
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
)

data class OcrRow(
    val items: List<OcrLine>
)

data class OcrResult(
    val fullText: String,
    val blockCount: Int,
    val rows: List<OcrRow> = emptyList()
)
