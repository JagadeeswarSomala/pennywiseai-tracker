package com.pennywiseai.tracker.di

import android.content.Context
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.engine.NanoAiClient
import com.pennywiseai.tracker.data.service.NanoLlmServiceImpl
import com.pennywiseai.tracker.domain.service.LlmService
import dagger.Binds
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.android.qualifiers.ApplicationContext
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

@Module
@InstallIn(SingletonComponent::class)
abstract class LlmModule {

    @Binds
    @Singleton
    abstract fun bindLlmService(
        nanoLlmServiceImpl: NanoLlmServiceImpl
    ): LlmService

    companion object {
        @Provides
        @Singleton
        fun provideLocalAiClient(
            @ApplicationContext context: Context
        ): LocalAiClient = NanoAiClient(context)
    }
}