package com.pennywiseai.tracker.data.repository

import android.content.Context
import android.os.Environment
import android.util.Log
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.model.AiStatus
import com.pennywiseai.tracker.core.Constants
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Tracks on-device Gemini Nano availability via Android AICore (`NanoBridge/core-ai`),
 * replacing the 1.5 GB Qwen 2.5 `.litertlm` file download and SHA-256 checks.
 */
@Singleton
class ModelRepository @Inject constructor(
    @ApplicationContext private val context: Context,
    private val localAiClient: LocalAiClient
) {
    private val _modelState = MutableStateFlow(ModelState.LOADING)
    val modelState: Flow<ModelState> = _modelState.asStateFlow()

    fun getModelFile(): File =
        File(context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS), Constants.ModelDownload.MODEL_FILE_NAME)

    fun isModelDownloaded(): Boolean =
        _modelState.value == ModelState.READY || runCatching {
            runBlocking(Dispatchers.IO) { localAiClient.getStatus() == AiStatus.AVAILABLE }
        }.getOrDefault(false)

    suspend fun verifyModelIntegrity(): Boolean = withContext(Dispatchers.IO) {
        val ready = localAiClient.getStatus() == AiStatus.AVAILABLE
        Log.d(TAG, "Gemini Nano AICore status check: ready=$ready")
        ready
    }

    fun isModelVerified(): Boolean = isModelDownloaded()

    fun updateModelState(state: ModelState) {
        Log.d(TAG, "Updating model state from ${_modelState.value} to $state")
        _modelState.value = state
    }

    suspend fun refreshModelState(): Unit = withContext(Dispatchers.IO) {
        val status = runCatching { localAiClient.getStatus() }
            .onFailure { Log.e(TAG, "Failed to query AICore status", it) }
            .getOrDefault(AiStatus.UNAVAILABLE)
        when (status) {
            AiStatus.AVAILABLE -> updateModelState(ModelState.READY)
            AiStatus.DOWNLOADABLE -> updateModelState(ModelState.NOT_DOWNLOADED)
            AiStatus.DOWNLOADING -> updateModelState(ModelState.DOWNLOADING)
            AiStatus.UNAVAILABLE -> updateModelState(ModelState.ERROR)
        }
    }

    suspend fun finalizeDownloadedModel(): Boolean {
        refreshModelState()
        return _modelState.value == ModelState.READY
    }

    fun deleteModel(): Boolean {
        val modelFile = getModelFile()
        if (modelFile.exists()) modelFile.delete()
        val marker = File(modelFile.parentFile, Constants.ModelDownload.MODEL_FILE_NAME + ".verified")
        if (marker.exists()) marker.delete()
        _modelState.value = ModelState.NOT_DOWNLOADED
        return false
    }

    private companion object {
        const val TAG = "ModelRepository"
    }
}

enum class ModelState {
    NOT_DOWNLOADED,
    DOWNLOADING,
    READY,
    LOADING,
    ERROR
}