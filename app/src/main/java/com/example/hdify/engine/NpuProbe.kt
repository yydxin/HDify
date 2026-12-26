package com.example.hdify.engine

import android.os.Build
import java.io.File

/**
 * Minimal Snapdragon NPU (Hexagon HTP) availability probe.
 *
 * Read-only: identifies the SoC and checks for vendor QNN/CDSP libraries.
 * Does not load any proprietary library and does not claim NPU inference;
 * the active backend remains Vulkan until a full QNN integration lands.
 */
object NpuProbe {

    data class Result(
        val socModel: String,
        val htpGeneration: String?,
        val vendorLibsPresent: Boolean
    ) {
        val supported: Boolean get() = htpGeneration != null
    }

    // Snapdragon SoC -> Hexagon HTP generation (fp16-capable generations).
    private val htpBySoc = mapOf(
        "SM8450" to "HTP v69",
        "SM8475" to "HTP v69",
        "SM8550" to "HTP v73",
        "SM8650" to "HTP v75",
        "SM8750" to "HTP v79",
        "SM8850" to "HTP v81"
    )

    fun probe(): Result {
        val raw = if (Build.VERSION.SDK_INT >= 31) {
            Build.SOC_MODEL ?: ""
        } else {
            ""
        }
        // Normalize suffix variants such as SM8550-AB / SM8650-AC.
        val soc = raw.uppercase().substringBefore("-").trim()
        val libs = File("/vendor/lib64/libcdsprpc.so").exists() ||
            File("/vendor/lib64/libQnnHtp.so").exists()
        return Result(
            socModel = if (soc.isEmpty()) raw.ifEmpty { "Unknown" } else soc,
            htpGeneration = htpBySoc[soc],
            vendorLibsPresent = libs
        )
    }
}
