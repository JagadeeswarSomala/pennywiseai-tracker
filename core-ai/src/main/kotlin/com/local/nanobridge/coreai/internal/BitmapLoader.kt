package com.local.nanobridge.coreai.internal

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.os.Build
import com.local.nanobridge.coreai.model.AiImage
import java.io.IOException

/**
 * Loads an [AiImage] into a [Bitmap] and reports whether the caller owns (and should recycle) it.
 */
internal object BitmapLoader {

    data class LoadedBitmap(val bitmap: Bitmap, val shouldRecycle: Boolean)

    fun load(context: Context, image: AiImage): LoadedBitmap = when (image) {
        is AiImage.BitmapImage -> LoadedBitmap(image.bitmap, shouldRecycle = false)

        is AiImage.ByteArrayImage -> {
            val bitmap = BitmapFactory.decodeByteArray(image.bytes, 0, image.bytes.size)
                ?: throw IOException("Failed to decode image bytes.")
            LoadedBitmap(bitmap, shouldRecycle = true)
        }

        is AiImage.UriImage -> {
            val file = image.uri.takeIf { it.scheme == "file" }?.path?.let { java.io.File(it) }
            val bitmap = if (file != null) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    val source = ImageDecoder.createSource(file)
                    ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                        decoder.isMutableRequired = false
                    }
                } else {
                    BitmapFactory.decodeFile(file.absolutePath)
                        ?: throw IOException("Unable to decode image file: ${file.absolutePath}")
                }
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(context.contentResolver, image.uri)
                ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                }
            } else {
                context.contentResolver.openInputStream(image.uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream)
                } ?: throw IOException("Unable to open image URI: ${image.uri}")
            }
            LoadedBitmap(bitmap, shouldRecycle = true)
        }
    }
}
