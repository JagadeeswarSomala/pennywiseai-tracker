package com.local.nanobridge.coreai.engine

import android.content.Context
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.local.nanobridge.coreai.internal.AiErrorMapper
import com.local.nanobridge.coreai.internal.BitmapLoader
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.OcrLayoutMode
import com.local.nanobridge.coreai.model.OcrLine
import com.local.nanobridge.coreai.model.OcrResult
import com.local.nanobridge.coreai.model.OcrRow
import com.local.nanobridge.coreai.model.OcrScript
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.tasks.await
import java.io.Closeable
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Companion on-device OCR powered by ML Kit Text Recognition v2.
 * Runs independently of Android AICore, so it does not consume Gemini Nano quotas.
 *
 * Supports both Latin (default, English-tuned) and Devanagari (recognizes `₹` as well as English/digits)
 * scripts, and formats detected lines either compactly (` | ` separated) or as spaced columns
 * derived from bounding-box coordinates.
 */
internal class OcrEngine(
    private val context: Context
) : Closeable {

    private var latinRecognizerCreated = false
    private val latinRecognizer by lazy {
        latinRecognizerCreated = true
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    private var devanagariRecognizerCreated = false
    private val devanagariRecognizer by lazy {
        devanagariRecognizerCreated = true
        TextRecognition.getClient(DevanagariTextRecognizerOptions.Builder().build())
    }

    suspend fun recognizeText(
        image: AiImage,
        script: OcrScript = OcrScript.LATIN,
        layoutMode: OcrLayoutMode = OcrLayoutMode.COMPACT_PIPE
    ): AiResult<OcrResult> {
        var loaded: BitmapLoader.LoadedBitmap? = null
        return try {
            val inputImage = when (image) {
                is AiImage.BitmapImage -> InputImage.fromBitmap(image.bitmap, 0)
                is AiImage.UriImage -> InputImage.fromFilePath(context, image.uri)
                is AiImage.ByteArrayImage -> {
                    loaded = BitmapLoader.load(context, image)
                    InputImage.fromBitmap(loaded.bitmap, 0)
                }
            }
            val recognizer = when (script) {
                OcrScript.LATIN -> latinRecognizer
                OcrScript.DEVANAGARI -> devanagariRecognizer
            }
            val result = recognizer.process(inputImage).await()
            val boxes = result.textBlocks.flatMap { block ->
                block.lines.mapNotNull { line ->
                    val clean = line.text.trim()
                    val rect = line.boundingBox
                    if (clean.isEmpty()) null
                    else OcrLineBox(
                        text = clean,
                        top = rect?.top ?: 0,
                        bottom = rect?.bottom ?: 0,
                        left = rect?.left ?: 0,
                        right = rect?.right ?: 0
                    )
                }
            }
            val groupedRows = groupLinesIntoRows(boxes)
            val structuredRows = groupedRows.map { row ->
                OcrRow(
                    items = row.map { b ->
                        OcrLine(text = b.text, left = b.left, top = b.top, right = b.right, bottom = b.bottom)
                    }
                )
            }
            val orderedText = if (boxes.isNotEmpty()) {
                when (layoutMode) {
                    OcrLayoutMode.COMPACT_PIPE -> formatRowsPipe(groupedRows)
                    OcrLayoutMode.SPACED_COLUMNS -> formatLinesSpaced(boxes)
                }
            } else {
                result.text
            }
            AiResult.Success(
                OcrResult(
                    fullText = orderedText,
                    blockCount = result.textBlocks.size,
                    rows = structuredRows
                )
            )
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            AiResult.Failure(AiErrorMapper.map(t))
        } finally {
            if (loaded != null && loaded.shouldRecycle && !loaded.bitmap.isRecycled) {
                loaded.bitmap.recycle()
            }
        }
    }

    override fun close() {
        if (latinRecognizerCreated) latinRecognizer.close()
        if (devanagariRecognizerCreated) devanagariRecognizer.close()
    }

    internal data class OcrLineBox(
        val text: String,
        val top: Int,
        val bottom: Int,
        val left: Int,
        val right: Int = left
    ) {
        val height: Int get() = max(1, bottom - top)
        val centerY: Int get() = (top + bottom) / 2
    }

    companion object {
        internal fun groupLinesIntoRows(lines: List<OcrLineBox>): List<List<OcrLineBox>> {
            if (lines.isEmpty()) return emptyList()
            val sorted = lines.sortedWith(compareBy<OcrLineBox> { it.centerY }.thenBy { it.left })
            val rows = mutableListOf<MutableList<OcrLineBox>>()
            for (line in sorted) {
                val lastRow = rows.lastOrNull()
                if (lastRow != null) {
                    val rowRef = lastRow.first()
                    val verticalGap = abs(line.centerY - rowRef.centerY)
                    val tolerance = (min(line.height, rowRef.height) * 0.65f).toInt().coerceAtLeast(8)
                    if (verticalGap <= tolerance) {
                        lastRow.add(line)
                        continue
                    }
                }
                rows.add(mutableListOf(line))
            }
            return rows.map { row -> row.sortedBy { it.left } }
        }

        private fun formatRowsPipe(rows: List<List<OcrLineBox>>): String =
            rows.joinToString("\n") { row ->
                row.joinToString(" | ") { it.text }
            }

        internal fun formatLinesInReadingOrder(lines: List<OcrLineBox>): String =
            formatRowsPipe(groupLinesIntoRows(lines))

        /**
         * Preserves visual horizontal alignment using bounding-box `left`/`right` offsets
         * for display in a monospace font. Caps width cleanly so phone screenshots stay readable.
         */
        internal fun formatLinesSpaced(
            lines: List<OcrLineBox>,
            maxWidthChars: Int = 52
        ): String {
            val rows = groupLinesIntoRows(lines)
            if (rows.isEmpty()) return ""

            val minLeft = lines.minOf { it.left }
            val maxRight = lines.maxOf { max(it.right, it.left + it.text.length * 10) }
            val spanPx = max(1, maxRight - minLeft).toFloat()

            // Estimate characters per pixel from lines with reliable width, then clamp to keep lines readable.
            val charWidths = lines.mapNotNull { box ->
                val widthPx = box.right - box.left
                if (widthPx > 0 && box.text.isNotEmpty()) widthPx.toFloat() / box.text.length else null
            }
            val estimatedCols = if (charWidths.isNotEmpty()) {
                val medianCharPx = charWidths.sorted()[charWidths.size / 2].coerceAtLeast(1f)
                (spanPx / medianCharPx).roundToInt().coerceIn(28, maxWidthChars)
            } else {
                min(maxWidthChars, 44)
            }

            return rows.joinToString("\n") { row ->
                val sb = StringBuilder()
                for ((index, box) in row.withIndex()) {
                    val targetCol = (((box.left - minLeft).toFloat() / spanPx) * estimatedCols)
                        .roundToInt()
                        .coerceAtLeast(0)
                    val desiredCol = if (index == 0) {
                        targetCol.coerceAtMost(6) // Keep left margin tidy for single/leading text
                    } else {
                        max(sb.length + 2, targetCol)
                    }
                    if (desiredCol > sb.length) {
                        sb.append(" ".repeat(desiredCol - sb.length))
                    }
                    sb.append(box.text)
                }
                sb.toString().trimEnd()
            }
        }
    }
}
