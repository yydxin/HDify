package com.example.hdify.engine

import android.content.res.AssetManager
import android.graphics.Bitmap
import com.example.hdify.domain.model.EngineInfo
import com.example.hdify.logging.HdLogger
import java.util.concurrent.atomic.AtomicBoolean

/**
 * CPU bidirectional optical-flow interpolation ("ALH Frame" style engine,
 * HDify's own implementation in engines/flow/hdify_flow.cpp).
 *
 * Tiers: 0 = Lite (fast), 1 = Standard, 2 = Pro (quality first).
 * No model files or GPU required.
 */
class FlowInterpolationEngine(private val tier: Int = 1) : InterpolationEngine {

    companion object {
        private const val TAG = "FlowEngine"
    }

    private var handle: Long = 0L
    private val cancelled = AtomicBoolean(false)

    @Synchronized
    override fun init(
        assetManager: AssetManager,
        modelDir: String,
        gpuIndex: Int,
        useFp16: Boolean,
        uhdMode: Boolean,
        allowCpuFallback: Boolean
    ): EngineInfo {
        if (!NativeBridge.isNativeLoaded()) {
            throw EngineInitException("HD-SYS-901", "Native library hdify_native gagal dimuat")
        }
        release()
        val newHandle = NativeBridge.createFlowEngine(tier.coerceIn(0, 2))
        if (newHandle == 0L) {
            throw EngineInitException("HD-SYS-901", "Gagal mengalokasikan konteks engine Flow native")
        }
        handle = newHandle
        cancelled.set(false)
        HdLogger.i(TAG, "Flow engine initialized tier=$tier")
        return EngineInfo(
            backend = "cpu-flow",
            deviceName = "CPU",
            fp16Active = false,
            tileSize = 0
        )
    }

    @Synchronized
    override fun interpolate(
        in0Bitmap: Bitmap,
        in1Bitmap: Bitmap,
        timestep: Float,
        outBitmap: Bitmap,
        checkSceneCut: Boolean,
        sceneCutThreshold: Float
    ): InterpolationResult {
        val start = System.currentTimeMillis()
        if (cancelled.get()) return InterpolationResult.Canceled(0)
        if (handle == 0L) {
            return InterpolationResult.Error("HD-SYS-901", "Flow engine belum diinisialisasi")
        }
        val rc = NativeBridge.interpolateFlow(handle, in0Bitmap, in1Bitmap, timestep, outBitmap)
        val duration = System.currentTimeMillis() - start
        return when {
            cancelled.get() -> InterpolationResult.Canceled(duration)
            rc == 0 -> InterpolationResult.Success(duration)
            else -> InterpolationResult.Error("HD-FLOW-501", "Flow interpolation failed rc=$rc")
        }
    }

    override fun cancel() {
        cancelled.set(true)
    }

    @Synchronized
    override fun release() {
        if (handle != 0L) {
            NativeBridge.releaseFlowEngine(handle)
            handle = 0L
        }
    }
}
