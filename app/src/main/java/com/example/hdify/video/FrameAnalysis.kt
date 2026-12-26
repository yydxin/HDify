package com.example.hdify.video

import android.graphics.Bitmap
import kotlin.math.abs

/** Black-bar thickness in pixels on each side of a frame; 0 = no bar. */
data class BlackBars(
    val top: Int = 0,
    val bottom: Int = 0,
    val left: Int = 0,
    val right: Int = 0
) {
    val hasBars: Boolean get() = top > 0 || bottom > 0 || left > 0 || right > 0
}

/**
 * Relationship between two consecutive frames.
 *
 * - [meanAbsDiff]: mean absolute per-pixel luminance difference, 0..255,
 *   measured on a [FrameAnalysis.SAMPLE_SIZE] square downscale.
 * - [histogramDiff]: normalized histogram distance, 0..1 (0 = identical
 *   luminance distribution, 1 = no overlap at all).
 * - [isDuplicate]: the frames are near-identical (static shot / repeated
 *   frame), so interpolation or re-processing can be skipped.
 * - [isSceneCut]: the frames belong to different shots; interpolating across
 *   the cut would produce ghosting, so the caller should duplicate instead.
 * - [blackBars]: letterbox/pillarbox bars detected on the *current* frame,
 *   in original-frame pixels, so callers can crop before processing.
 */
data class FrameRelation(
    val meanAbsDiff: Float,
    val histogramDiff: Float,
    val isDuplicate: Boolean,
    val isSceneCut: Boolean,
    val blackBars: BlackBars
)

/**
 * Cheap consecutive-frame analysis for the video pipeline (duplicate-frame
 * skipping, scene-cut aware interpolation, black-bar cropping).
 *
 * The decision logic is decoupled from [Bitmap]: [analyzeGray] and
 * [detectBlackBarsGray] operate on plain grayscale [IntArray]s (values
 * 0..255, row-major) so they can be unit-tested on the JVM without Android.
 * [analyze] is the thin Bitmap adapter: it downscales both frames to
 * [SAMPLE_SIZE]x[SAMPLE_SIZE] for the diff metrics and runs black-bar
 * detection on the original-resolution current frame with strided sampling.
 *
 * This is an original implementation written for HDify.
 */
object FrameAnalysis {

    /** Edge length of the square downscale used for diff metrics. */
    const val SAMPLE_SIZE = 64

    /** Histogram resolution: 32 bins of 8 luminance levels each. */
    const val HISTOGRAM_BINS = 32

    /**
     * Near-duplicate thresholds. Re-encoding noise on an unchanged frame
     * typically moves the 64x64 mean absolute difference by well under 1
     * level and the histogram by a few percent (pixels sitting on bin
     * boundaries flip bins under +-1 noise), while even slow subject motion
     * pushes the mean difference past ~2. 1.5 / 0.05 sits between the two,
     * and requiring *both* keeps a global brightness flicker (histogram
     * shifts, small mean diff) from counting as a duplicate.
     */
    const val DUPLICATE_MEAN_ABS_DIFF = 1.5f
    const val DUPLICATE_HISTOGRAM_DIFF = 0.05f

    /**
     * Scene-cut thresholds. A hard cut replaces most of the luminance
     * distribution, so histogram distance jumps to roughly 0.35+ even when
     * the two shots share a similar palette; a fast pan
     * or zoom keeps a similar distribution (distance stays low) even though
     * per-pixel differences are large. The cut therefore requires a large
     * histogram distance *and* a non-trivial mean difference (guards against
     * a pure exposure change), or an extreme mean difference on its own
     * (e.g. cut to/from a near-black frame, where histograms can coincide).
     */
    const val SCENE_CUT_HISTOGRAM_DIFF = 0.35f
    const val SCENE_CUT_MIN_MEAN_ABS_DIFF = 10f
    const val SCENE_CUT_MEAN_ABS_DIFF = 55f

    /** Luminance at or below this counts as black for bar detection. */
    const val NEAR_BLACK_THRESHOLD = 16

    /**
     * Fraction of sampled pixels in a row/column that must be near-black for
     * the whole row/column to count as bar. 0.99 tolerates compression noise
     * and the odd bright speck without letting real content rows through.
     */
    const val BLACK_LINE_FRACTION = 0.99f

    /**
     * Analyzes [curr] against the previous frame [prev]. The two frames may
     * have different sizes; both are downscaled to [SAMPLE_SIZE] square for
     * the diff metrics. Black bars are measured on [curr] at its original
     * resolution. Neither bitmap is modified or recycled.
     */
    fun analyze(prev: Bitmap, curr: Bitmap): FrameRelation {
        require(!prev.isRecycled && !curr.isRecycled) { "Cannot analyze a recycled bitmap" }
        val prevGray = downscaledGray(prev)
        val currGray = downscaledGray(curr)
        return analyzeGray(
            prevGray = prevGray,
            currGray = currGray,
            width = SAMPLE_SIZE,
            height = SAMPLE_SIZE,
            blackBars = detectBlackBars(curr)
        )
    }

    /**
     * Pure-logic core of [analyze]: computes diff metrics and the
     * duplicate/scene-cut decisions from two same-sized grayscale buffers
     * (values 0..255, row-major, length == width * height). [blackBars] is
     * passed through into the result; compute it with [detectBlackBarsGray]
     * or [detectBlackBars] when needed.
     */
    fun analyzeGray(
        prevGray: IntArray,
        currGray: IntArray,
        width: Int,
        height: Int,
        blackBars: BlackBars = BlackBars()
    ): FrameRelation {
        require(width > 0 && height > 0) { "width/height must be positive" }
        require(prevGray.size == width * height && currGray.size == width * height) {
            "grayscale buffers must have width * height elements"
        }

        val count = width * height
        var diffSum = 0L
        val prevHist = IntArray(HISTOGRAM_BINS)
        val currHist = IntArray(HISTOGRAM_BINS)
        val binShift = 8 - Integer.numberOfTrailingZeros(HISTOGRAM_BINS) // 256/32 = 8 levels per bin
        for (i in 0 until count) {
            val p = prevGray[i].coerceIn(0, 255)
            val c = currGray[i].coerceIn(0, 255)
            diffSum += abs(p - c)
            prevHist[p shr binShift]++
            currHist[c shr binShift]++
        }
        val meanAbsDiff = diffSum.toFloat() / count

        // Normalized L1 histogram distance: sum|a-b| / (2*count) is in 0..1.
        var histDiffSum = 0L
        for (bin in 0 until HISTOGRAM_BINS) {
            histDiffSum += abs(prevHist[bin] - currHist[bin])
        }
        val histogramDiff = histDiffSum.toFloat() / (2f * count)

        val isDuplicate = meanAbsDiff <= DUPLICATE_MEAN_ABS_DIFF &&
            histogramDiff <= DUPLICATE_HISTOGRAM_DIFF
        val isSceneCut = !isDuplicate && (
            (histogramDiff >= SCENE_CUT_HISTOGRAM_DIFF &&
                meanAbsDiff >= SCENE_CUT_MIN_MEAN_ABS_DIFF) ||
                meanAbsDiff >= SCENE_CUT_MEAN_ABS_DIFF
            )

        return FrameRelation(
            meanAbsDiff = meanAbsDiff,
            histogramDiff = histogramDiff,
            isDuplicate = isDuplicate,
            isSceneCut = isSceneCut,
            blackBars = blackBars
        )
    }

    /**
     * Detects letterbox/pillarbox bars on [bitmap] at original resolution.
     *
     * Rows are scanned from the top and bottom, then columns from the left
     * and right within the remaining content rows (so a letterbox bar cannot
     * make content columns look black). Sampling is strided — at most ~256
     * samples per line — and each scan stops at the first non-black line, so
     * the common no-bar case costs only a few line reads. Each side is capped
     * at half the frame dimension, so an all-black frame reports half-height
     * top/bottom bars (and no side bars, as no content rows remain) instead
     * of consuming the whole frame twice.
     */
    fun detectBlackBars(bitmap: Bitmap): BlackBars {
        require(!bitmap.isRecycled) { "Cannot analyze a recycled bitmap" }
        val width = bitmap.width
        val height = bitmap.height
        val stepX = maxOf(1, width / 256)
        val stepY = maxOf(1, height / 256)
        // One reusable line buffer, sized for the longer dimension.
        val line = IntArray(maxOf(width, height))

        fun rowIsBlack(y: Int): Boolean {
            bitmap.getPixels(line, 0, width, 0, y, width, 1)
            var sampled = 0
            var black = 0
            var x = 0
            while (x < width) {
                sampled++
                if (luminanceOf(line[x]) <= NEAR_BLACK_THRESHOLD) black++
                x += stepX
            }
            return sampled > 0 && black.toFloat() / sampled >= BLACK_LINE_FRACTION
        }

        fun columnIsBlack(x: Int, top: Int, bottomExclusive: Int): Boolean {
            val contentHeight = bottomExclusive - top
            if (contentHeight <= 0) return false
            bitmap.getPixels(line, 0, 1, x, top, 1, contentHeight)
            var sampled = 0
            var black = 0
            var i = 0
            while (i < contentHeight) {
                sampled++
                if (luminanceOf(line[i]) <= NEAR_BLACK_THRESHOLD) black++
                i += stepY
            }
            return sampled > 0 && black.toFloat() / sampled >= BLACK_LINE_FRACTION
        }

        var top = 0
        while (top < height / 2 && rowIsBlack(top)) top++
        var bottom = 0
        while (bottom < height / 2 && rowIsBlack(height - 1 - bottom)) bottom++

        val contentBottom = height - bottom
        var left = 0
        while (left < width / 2 && columnIsBlack(left, top, contentBottom)) left++
        var right = 0
        while (right < width / 2 && columnIsBlack(width - 1 - right, top, contentBottom)) right++

        return BlackBars(top = top, bottom = bottom, left = left, right = right)
    }

    /**
     * Pure-logic black-bar detection on a grayscale buffer (values 0..255,
     * row-major), with the same rules as [detectBlackBars]: strided sampling,
     * [NEAR_BLACK_THRESHOLD], [BLACK_LINE_FRACTION], half-dimension caps, and
     * columns judged only within the content rows.
     */
    fun detectBlackBarsGray(gray: IntArray, width: Int, height: Int): BlackBars {
        require(width > 0 && height > 0) { "width/height must be positive" }
        require(gray.size == width * height) { "grayscale buffer must have width * height elements" }
        val stepX = maxOf(1, width / 256)
        val stepY = maxOf(1, height / 256)

        fun rowIsBlack(y: Int): Boolean {
            var sampled = 0
            var black = 0
            var x = 0
            val base = y * width
            while (x < width) {
                sampled++
                if (gray[base + x] <= NEAR_BLACK_THRESHOLD) black++
                x += stepX
            }
            return sampled > 0 && black.toFloat() / sampled >= BLACK_LINE_FRACTION
        }

        fun columnIsBlack(x: Int, top: Int, bottomExclusive: Int): Boolean {
            var sampled = 0
            var black = 0
            var y = top
            while (y < bottomExclusive) {
                sampled++
                if (gray[y * width + x] <= NEAR_BLACK_THRESHOLD) black++
                y += stepY
            }
            return sampled > 0 && black.toFloat() / sampled >= BLACK_LINE_FRACTION
        }

        var top = 0
        while (top < height / 2 && rowIsBlack(top)) top++
        var bottom = 0
        while (bottom < height / 2 && rowIsBlack(height - 1 - bottom)) bottom++

        val contentBottom = height - bottom
        var left = 0
        while (left < width / 2 && columnIsBlack(left, top, contentBottom)) left++
        var right = 0
        while (right < width / 2 && columnIsBlack(width - 1 - right, top, contentBottom)) right++

        return BlackBars(top = top, bottom = bottom, left = left, right = right)
    }

    /** Downscales [bitmap] to [SAMPLE_SIZE] square and returns grayscale values. */
    private fun downscaledGray(bitmap: Bitmap): IntArray {
        val scaled = if (bitmap.width == SAMPLE_SIZE && bitmap.height == SAMPLE_SIZE) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, SAMPLE_SIZE, SAMPLE_SIZE, true)
        }
        try {
            val pixels = IntArray(SAMPLE_SIZE * SAMPLE_SIZE)
            scaled.getPixels(pixels, 0, SAMPLE_SIZE, 0, 0, SAMPLE_SIZE, SAMPLE_SIZE)
            for (i in pixels.indices) {
                pixels[i] = luminanceOf(pixels[i])
            }
            return pixels
        } finally {
            if (scaled !== bitmap) scaled.recycle()
        }
    }

    /** Rec. 601 luminance of a packed ARGB pixel, 0..255 (alpha ignored). */
    private fun luminanceOf(pixel: Int): Int {
        val r = (pixel shr 16) and 0xFF
        val g = (pixel shr 8) and 0xFF
        val b = pixel and 0xFF
        return (299 * r + 587 * g + 114 * b + 500) / 1000
    }
}
