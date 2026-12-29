package com.pennywiseai.tracker.data.manager

import android.util.Log
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.model.ModelDownloadState
import com.pennywiseai.tracker.core.ApplicationScope
import com.pennywiseai.tracker.data.repository.ModelRepository
import com.pennywiseai.tracker.data.repository.ModelState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Triggers Android AICore's on-device Gemini Nano download via `NanoBridge/core-ai`,
 * replacing the legacy Cloudflare R2 Qwen 2.5 `.litertlm` downloader.
 */
@Singleton
class ModelDownloader @Inject constructor(
    private val localAiClient: LocalAiClient,
    private val modelRepository: ModelRepository,
    @ApplicationScope private val scope: CoroutineScope,
) {
    enum class Failure { NO_SPACE, NETWORK, INTEGRITY, ROAMING }

    data class Progress(
        val downloadedBytes: Long = 0,
        val totalBytes: Long = 0,
        val failure: Failure? = null,
    )

    private val _progress = MutableStateFlow(Progress())
    val progress: StateFlow<Progress> = _progress.asStateFlow()

    private var job: Job? = null
    val isRunning: Boolean get() = job?.isActive == true

    fun start() {
        if (isRunning) return
        val previous = job
        job = scope.launch(Dispatchers.IO) {
            previous?.join()
            download()
        }
    }

    fun resumeIfInterrupted(): Boolean = isRunning

    suspend fun adoptLegacyDownload(): Boolean = false

    fun cancel() {
        val running = job?.takeIf { it.isActive } ?: return
        running.cancel()
        _progress.value = Progress()
        modelRepository.updateModelState(ModelState.NOT_DOWNLOADED)
    }

    private suspend fun download() {
        try {
            modelRepository.updateModelState(ModelState.DOWNLOADING)
            _progress.value = Progress()
            localAiClient.downloadModel().collect { state ->
                when (state) {
                    is ModelDownloadState.Started -> {
                        _progress.value = Progress(downloadedBytes = 0, totalBytes = state.bytesToDownload)
                    }
                    is ModelDownloadState.Progress -> {
                        _progress.value = _progress.value.copy(downloadedBytes = state.bytesDownloaded)
                    }
                    is ModelDownloadState.Completed -> {
                        modelRepository.updateModelState(ModelState.READY)
                    }
                    is ModelDownloadState.Failed -> {
                        Log.w(TAG, "AICore Gemini Nano download failed: ${state.error.message}")
                        modelRepository.updateModelState(ModelState.ERROR)
                        _progress.value = Progress(failure = Failure.NETWORK)
                    }
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "AICore Gemini Nano download error", e)
            modelRepository.updateModelState(ModelState.ERROR)
            _progress.value = Progress(failure = Failure.NETWORK)
        }
    }

    private companion object {
        const val TAG = "ModelDownloader"
    }
}
