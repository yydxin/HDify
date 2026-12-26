package com.example.hdify.data.preferences

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import javax.inject.Inject
import javax.inject.Singleton

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "user_settings")

@Singleton
class UserPreferencesRepository @Inject constructor(
    @ApplicationContext private val context: Context
) {
    companion object {
        val KEY_THEME = stringPreferencesKey("theme_mode")
        val KEY_LANGUAGE = stringPreferencesKey("app_language")
        val KEY_VERBOSE_LOG = booleanPreferencesKey("verbose_logging")
        val KEY_ALLOW_CPU = booleanPreferencesKey("allow_cpu_fallback")
        val KEY_VIDEO_MODEL = stringPreferencesKey("video_model")
        val KEY_INTERP_ENGINE = stringPreferencesKey("interp_engine")
        val KEY_FLOW_TIER = intPreferencesKey("flow_tier")
        val KEY_DEDUP = booleanPreferencesKey("interp_dedup")
        val KEY_SCENE_CUT = booleanPreferencesKey("interp_scene_cut")
        val KEY_BLACK_BARS = booleanPreferencesKey("black_bars_pure_black")
        val KEY_HYBRID = booleanPreferencesKey("hybrid_cpu_gpu")
        val KEY_PP_ENABLED = booleanPreferencesKey("postprocess_enabled")
        val KEY_PP_SHARPEN = floatPreferencesKey("postprocess_sharpen")
        val KEY_PP_DENOISE = floatPreferencesKey("postprocess_denoise")
        val KEY_PP_SATURATION = floatPreferencesKey("postprocess_saturation")
        val KEY_PP_CONTRAST = floatPreferencesKey("postprocess_contrast")
    }

    val themeModeFlow: Flow<String> = context.dataStore.data.map { prefs ->
        prefs[KEY_THEME] ?: "system"
    }

    val languageFlow: Flow<String> = context.dataStore.data.map { prefs ->
        prefs[KEY_LANGUAGE] ?: "system"
    }

    val verboseLoggingFlow: Flow<Boolean> = context.dataStore.data.map { prefs ->
        prefs[KEY_VERBOSE_LOG] ?: false
    }

    val allowCpuFallbackFlow: Flow<Boolean> = context.dataStore.data.map { prefs ->
        prefs[KEY_ALLOW_CPU] ?: true
    }

    val videoModelFlow: Flow<String> = context.dataStore.data.map { it[KEY_VIDEO_MODEL] ?: "realesr-animevideov3" }
    val interpEngineFlow: Flow<String> = context.dataStore.data.map { it[KEY_INTERP_ENGINE] ?: "rife46" }
    val flowTierFlow: Flow<Int> = context.dataStore.data.map { (it[KEY_FLOW_TIER] ?: 1).coerceIn(0, 2) }
    val dedupFlow: Flow<Boolean> = context.dataStore.data.map { it[KEY_DEDUP] ?: true }
    val sceneCutFlow: Flow<Boolean> = context.dataStore.data.map { it[KEY_SCENE_CUT] ?: true }
    val blackBarsFlow: Flow<Boolean> = context.dataStore.data.map { it[KEY_BLACK_BARS] ?: false }
    val hybridFlow: Flow<Boolean> = context.dataStore.data.map { it[KEY_HYBRID] ?: false }
    val postProcessEnabledFlow: Flow<Boolean> = context.dataStore.data.map { it[KEY_PP_ENABLED] ?: false }
    val postProcessSharpenFlow: Flow<Float> = context.dataStore.data.map { it[KEY_PP_SHARPEN] ?: 0f }
    val postProcessDenoiseFlow: Flow<Float> = context.dataStore.data.map { it[KEY_PP_DENOISE] ?: 0f }
    val postProcessSaturationFlow: Flow<Float> = context.dataStore.data.map { it[KEY_PP_SATURATION] ?: 1f }
    val postProcessContrastFlow: Flow<Float> = context.dataStore.data.map { it[KEY_PP_CONTRAST] ?: 1f }

    suspend fun setVideoModel(v: String) { context.dataStore.edit { it[KEY_VIDEO_MODEL] = v } }
    suspend fun setInterpEngine(v: String) { context.dataStore.edit { it[KEY_INTERP_ENGINE] = v } }
    suspend fun setFlowTier(v: Int) { context.dataStore.edit { it[KEY_FLOW_TIER] = v.coerceIn(0, 2) } }
    suspend fun setDedup(v: Boolean) { context.dataStore.edit { it[KEY_DEDUP] = v } }
    suspend fun setSceneCut(v: Boolean) { context.dataStore.edit { it[KEY_SCENE_CUT] = v } }
    suspend fun setBlackBars(v: Boolean) { context.dataStore.edit { it[KEY_BLACK_BARS] = v } }
    suspend fun setHybrid(v: Boolean) { context.dataStore.edit { it[KEY_HYBRID] = v } }
    suspend fun setPostProcess(enabled: Boolean, sharpen: Float, denoise: Float, saturation: Float, contrast: Float) {
        context.dataStore.edit {
            it[KEY_PP_ENABLED] = enabled
            it[KEY_PP_SHARPEN] = sharpen
            it[KEY_PP_DENOISE] = denoise
            it[KEY_PP_SATURATION] = saturation
            it[KEY_PP_CONTRAST] = contrast
        }
    }

    suspend fun getThemeMode(): String {
        return try {
            themeModeFlow.first()
        } catch (_: Exception) {
            "system"
        }
    }

    suspend fun setThemeMode(mode: String) {
        context.dataStore.edit { prefs ->
            prefs[KEY_THEME] = mode
        }
    }

    suspend fun getLanguage(): String {
        return try {
            languageFlow.first()
        } catch (_: Exception) {
            "system"
        }
    }

    suspend fun setLanguage(lang: String) {
        context.dataStore.edit { prefs ->
            prefs[KEY_LANGUAGE] = lang
        }
    }

    suspend fun setVerboseLogging(enabled: Boolean) {
        context.dataStore.edit { prefs ->
            prefs[KEY_VERBOSE_LOG] = enabled
        }
    }

    suspend fun setAllowCpuFallback(enabled: Boolean) {
        context.dataStore.edit { prefs ->
            prefs[KEY_ALLOW_CPU] = enabled
        }
    }
}
