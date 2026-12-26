package com.example.hdify.engine

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Parameters for the optional post-processing stage applied after upscaling.
 *
 * All defaults are neutral: a default-constructed [PostProcessParams] must not
 * change the image at all (see [PostProcess.apply]).
 *
 * Semantics (values outside these ranges are clamped by [clamped]):
 * - [sharpen]    0..2, unsharp-mask amount. 0 = off, ~0.5 = mild, 1 = strong.
 * - [denoise]    0..1, edge-preserving smoothing strength. 0 = off, 1 = full.
 * - [saturation] 0..2 multiplier. 1 = unchanged, 0 = grayscale.
 * - [contrast]   0..2 multiplier around mid gray. 1 = unchanged.
 * - [brightness] -1..1 additive offset in normalized units (multiplied by 255).
 * - [gamma]      0.1..3. Output = input^(1/gamma), so gamma > 1 brightens
 *                mid-tones and gamma < 1 darkens them. 1 = unchanged.
 *
 * This is an original implementation written for HDify; only the parameter
 * semantics are borrowed from common post-processing practice.
 */
data class PostProcessParams(
    val sharpen: Float = 0f,
    val denoise: Float = 0f,
    val saturation: Float = 1f,
    val contrast: Float = 1f,
    val brightness: Float = 0f,
    val gamma: Float = 1f
) {
    /** True when every parameter is (within float tolerance) at its neutral value. */
    val isNeutral: Boolean
        get() = abs(sharpen) < EPSILON &&
            abs(denoise) < EPSILON &&
            abs(saturation - 1f) < EPSILON &&
            abs(contrast - 1f) < EPSILON &&
            abs(brightness) < EPSILON &&
            abs(gamma - 1f) < EPSILON

    /** Returns a copy with every parameter clamped to its documented range. */
    fun clamped(): PostProcessParams = copy(
        sharpen = sharpen.coerceIn(0f, 2f),
        denoise = denoise.coerceIn(0f, 1f),
        saturation = saturation.coerceIn(0f, 2f),
        contrast = contrast.coerceIn(0f, 2f),
        brightness = brightness.coerceIn(-1f, 1f),
        gamma = gamma.coerceIn(0.1f, 3f)
    )

    private companion object {
        const val EPSILON = 1e-4f
    }
}

/**
 * Single-pass, strip-based post-processing.
 *
 * Pipeline order: denoise -> sharpen -> brightness/contrast/gamma (LUT) ->
 * saturation. Denoise and sharpen share one 3x3 Gaussian blur of the source:
 * denoise blends each pixel toward the blur by a weight that decays with the
 * local edge strength (a bilateral-style approximation, so flat areas smooth
 * out while edges stay), then sharpen adds back `sharpen * (pixel - blur)`
 * (classic unsharp mask). When both are enabled the sharpen term therefore
 * acts on the denoised pixel against the original blur; this keeps the whole
 * stage to one pass over the image.
 *
 * Memory: the image is processed in horizontal strips of [STRIP_ROWS] rows
 * (plus one halo row above and below for the 3x3 kernel). Exactly two strip
 * buffers are allocated and reused for every strip, so peak extra memory is
 * O(width * STRIP_ROWS) instead of several full-image copies, which matters
 * for multi-megapixel upscale results. The only full-size allocation is the
 * output bitmap itself.
 *
 * Alpha is preserved exactly; only RGB channels are modified.
 */
object PostProcess {

    /** Rows processed per strip; bounds the two reusable strip buffers. */
    private const val STRIP_ROWS = 64

    /**
     * Edge scale for denoise blending, in 0..255 luminance units. The blend
     * weight falls off as exp(-(edge/scale)^2): near-full smoothing in flat
     * areas, ~37% at an edge of this size, and under 10% at a hard step
     * edge (~38 levels), so edges are kept while noise is smoothed.
     */
    private const val DENOISE_EDGE_SCALE = 24f

    /**
     * Applies [params] to [bitmap] and returns the result.
     *
     * If [params] is neutral the *same* [bitmap] instance is returned
     * unchanged (no copy, no allocation), so callers can apply this
     * unconditionally. Otherwise a new ARGB_8888 bitmap is returned and the
     * input is left untouched; ownership of both stays with the caller.
     */
    fun apply(bitmap: Bitmap, params: PostProcessParams): Bitmap {
        val p = params.clamped()
        if (p.isNeutral) return bitmap
        require(!bitmap.isRecycled) { "Cannot post-process a recycled bitmap" }

        val width = bitmap.width
        val height = bitmap.height
        val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)

        val needsBlur = p.sharpen > 0f || p.denoise > 0f
        val lut = buildColorLut(p)
        val saturation = p.saturation

        // Two reusable strip buffers: source (with halo rows) and destination.
        val src = IntArray(width * (STRIP_ROWS + 2))
        val dst = IntArray(width * STRIP_ROWS)

        var stripTop = 0
        while (stripTop < height) {
            val rows = minOf(STRIP_ROWS, height - stripTop)

            // Fill src with rows [stripTop-1, stripTop+rows], clamping the
            // halo rows at the image edges (edge replication).
            for (i in 0 until rows + 2) {
                val y = (stripTop + i - 1).coerceIn(0, height - 1)
                bitmap.getPixels(src, i * width, width, 0, y, width, 1)
            }

            for (row in 0 until rows) {
                val centerBase = (row + 1) * width
                val dstBase = row * width
                for (x in 0 until width) {
                    val center = src[centerBase + x]
                    var r = (center shr 16) and 0xFF
                    var g = (center shr 8) and 0xFF
                    var b = center and 0xFF

                    if (needsBlur) {
                        val blur = gaussianBlur3x3(src, width, row + 1, x)
                        val blurR = (blur shr 16) and 0xFF
                        val blurG = (blur shr 8) and 0xFF
                        val blurB = blur and 0xFF

                        if (p.denoise > 0f) {
                            // Edge-preserving blend: strong in flat areas,
                            // fading out where pixel-vs-blur difference (a
                            // cheap edge detector) is large.
                            val edge = abs(luminance(r, g, b) - luminance(blurR, blurG, blurB))
                            val ratio = edge / DENOISE_EDGE_SCALE
                            val weight = p.denoise * exp(-ratio * ratio)
                            r = mix(r, blurR, weight)
                            g = mix(g, blurG, weight)
                            b = mix(b, blurB, weight)
                        }
                        if (p.sharpen > 0f) {
                            r = clamp255(r + p.sharpen * (r - blurR))
                            g = clamp255(g + p.sharpen * (g - blurG))
                            b = clamp255(b + p.sharpen * (b - blurB))
                        }
                    }

                    // Brightness/contrast/gamma via per-channel LUT.
                    r = lut[r]
                    g = lut[g]
                    b = lut[b]

                    if (abs(saturation - 1f) >= 1e-4f) {
                        val gray = luminance(r, g, b)
                        r = clamp255(gray + (r - gray) * saturation)
                        g = clamp255(gray + (g - gray) * saturation)
                        b = clamp255(gray + (b - gray) * saturation)
                    }

                    dst[dstBase + x] = (center and ALPHA_MASK) or (r shl 16) or (g shl 8) or b
                }
            }

            output.setPixels(dst, 0, width, 0, stripTop, width, rows)
            stripTop += rows
        }
        return output
    }

    private const val ALPHA_MASK = -0x1000000 // 0xFF000000 as a signed Int

    /**
     * 3x3 Gaussian blur (kernel 1 2 1 / 2 4 2 / 1 2 1, sum 16) of the pixel at
     * ([x], [rowInSrc]) inside the strip buffer [src] whose rows are [width]
     * wide. Horizontal neighbours clamp at the strip edges. Alpha of the
     * returned packed pixel is meaningless and must be ignored by callers.
     */
    private fun gaussianBlur3x3(src: IntArray, width: Int, rowInSrc: Int, x: Int): Int {
        val xLeft = if (x > 0) x - 1 else 0
        val xRight = if (x < width - 1) x + 1 else width - 1
        val top = (rowInSrc - 1) * width
        val mid = rowInSrc * width
        val bottom = (rowInSrc + 1) * width

        var sumR = 0
        var sumG = 0
        var sumB = 0
        // Unrolled kernel accumulation; weights: corners 1, edges 2, center 4.
        sumR += channel(src[top + xLeft], 16); sumG += channel(src[top + xLeft], 8); sumB += channel(src[top + xLeft], 0)
        sumR += 2 * channel(src[top + x], 16); sumG += 2 * channel(src[top + x], 8); sumB += 2 * channel(src[top + x], 0)
        sumR += channel(src[top + xRight], 16); sumG += channel(src[top + xRight], 8); sumB += channel(src[top + xRight], 0)
        sumR += 2 * channel(src[mid + xLeft], 16); sumG += 2 * channel(src[mid + xLeft], 8); sumB += 2 * channel(src[mid + xLeft], 0)
        sumR += 4 * channel(src[mid + x], 16); sumG += 4 * channel(src[mid + x], 8); sumB += 4 * channel(src[mid + x], 0)
        sumR += 2 * channel(src[mid + xRight], 16); sumG += 2 * channel(src[mid + xRight], 8); sumB += 2 * channel(src[mid + xRight], 0)
        sumR += channel(src[bottom + xLeft], 16); sumG += channel(src[bottom + xLeft], 8); sumB += channel(src[bottom + xLeft], 0)
        sumR += 2 * channel(src[bottom + x], 16); sumG += 2 * channel(src[bottom + x], 8); sumB += 2 * channel(src[bottom + x], 0)
        sumR += channel(src[bottom + xRight], 16); sumG += channel(src[bottom + xRight], 8); sumB += channel(src[bottom + xRight], 0)

        // +8 rounds to nearest instead of truncating.
        val r = (sumR + 8) shr 4
        val g = (sumG + 8) shr 4
        val b = (sumB + 8) shr 4
        return (r shl 16) or (g shl 8) or b
    }

    private fun channel(pixel: Int, shift: Int): Int = (pixel shr shift) and 0xFF

    /** Rec. 601 luminance, 0..255. */
    private fun luminance(r: Int, g: Int, b: Int): Float =
        0.299f * r + 0.587f * g + 0.114f * b

    private fun mix(from: Int, to: Int, weight: Float): Int =
        clamp255(from + (to - from) * weight)

    private fun clamp255(value: Float): Int =
        value.roundToInt().coerceIn(0, 255)

    /**
     * Combined brightness/contrast/gamma lookup table (256 entries), so the
     * per-pixel cost is three array reads regardless of which of the three
     * adjustments are active. Identity when all three are neutral.
     * Order: contrast around 0.5, then brightness offset, then gamma.
     */
    internal fun buildColorLut(params: PostProcessParams): IntArray {
        val p = params.clamped()
        val invGamma = 1f / p.gamma
        return IntArray(256) { i ->
            var v = i / 255f
            v = (v - 0.5f) * p.contrast + 0.5f + p.brightness
            v = v.coerceIn(0f, 1f)
            if (abs(p.gamma - 1f) >= 1e-4f) {
                v = v.pow(invGamma)
            }
            (v * 255f).roundToInt().coerceIn(0, 255)
        }
    }
}
