package dev.supirvast.vastir.tools;

import dev.supirvast.vulkan.DeviceClocks;
import sibarum.probe.Lane;
import sibarum.probe.Probe;

import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * How long each dispatch of a recorded run took on the GPU, told to the probe: a {@link Probe#span} on its GPU lane
 * for every pass, {@code pass <kernel>}, with {@code queue=compute submit=<serial> step=<i>/<n>}. A context has one
 * where the probe's GPU lane is on and its queue family writes timestamps, and a run is timed only while it is asked
 * for ({@link Probe#passesTimed}: {@code -Dprobe.passes=true} at launch, or {@link Probe#timePasses} since), asked at
 * each submission; otherwise nothing is recorded and nothing costs. A run untimed submits the command buffer it
 * always did, so turning timing off leaves a run as it was before it was ever on.
 *
 * <h2>How</h2>
 *
 * A run profiled has a timestamp written before its first dispatch and after each one, at the bottom of the pipe: the
 * resident barrier between dispatches already holds each until the one before has finished, so the difference between
 * two neighbours is that dispatch's own time, its wait on the barrier included. A run in flight needs queries of its
 * own, so while profiling a {@link GpuContext.RecordedSequence} keeps a command buffer, and a query pool, for each run
 * in flight at once, as it does where runs may not overlap. The times are read once the run's fence is seen, never
 * waited for.
 *
 * <h2>When, on the rows' clock</h2>
 *
 * A span's length is the device's own, exact to a tick. Where it began is the device's tick put on {@link
 * System#nanoTime()}'s clock by a calibration: a timestamp alone in a submission, made while the queue is idle, between
 * two readings of the host's clock, taken at their middle. It is redone every {@link #RECALIBRATE_NANOS} while the
 * queue is idle and kept only when its round trip is under {@link #WORST_ROUND_TRIP_NANOS}, so a start is right to
 * about half a round trip, a few tens of microseconds on a desktop, and drifts no further between calibrations than
 * the two clocks drift apart.
 */
final class PassTimes {

    /** How often to calibrate again, while the queue is idle. */
    static final long RECALIBRATE_NANOS = 5_000_000_000L;

    /** The longest round trip a calibration is kept for. */
    static final long WORST_ROUND_TRIP_NANOS = 1_000_000L;

    private final VkCompute vk;
    private final double tickNanos;
    private final long mask;
    private final long calibrationPool;
    /** Host nanoseconds at device tick zero, and when it was found; {@code found} zero before the first. */
    private double offset;
    private long found;
    /** The runs in flight that were timed: their pool and their kernels, by serial. */
    private final Map<Long, Timed> inFlight = new HashMap<>();

    private record Timed(long pool, List<String> kernels) {}

    private PassTimes(VkCompute vk, double tickNanos, long mask) {
        this.vk = vk;
        this.tickNanos = tickNanos;
        this.mask = mask;
        this.calibrationPool = vk.createTimestampPool(1);
    }

    /**
     * Pass times for a context whose queue family writes timestamps, or null when the probe could never take them:
     * off, or without its GPU lane.
     */
    static PassTimes forContext(VkCompute vk, int timestampBits, double tickNanos) {
        if (timestampBits == 0 || !Probe.ON || !Lane.GPU.on()) {
            return null;
        }
        return new PassTimes(vk, tickNanos, timestampBits >= 64 ? -1L : (1L << timestampBits) - 1);
    }

    /** Whether a run submitted now is to be timed: asked again at each submission. */
    static boolean asked() {
        return Probe.passesTimed();
    }

    /** A query pool for one command buffer's run of {@code steps} dispatches. */
    long poolFor(int steps) {
        return vk.createTimestampPool(steps + 1);
    }

    /** Opens a run in {@code cmd}: its queries reset, and the first written before the first dispatch. */
    void begin(MemorySegment cmd, long pool, int steps) {
        vk.recordResetQueries(cmd, pool, 0, steps + 1);
        vk.recordTimestamp(cmd, VkCompute.PIPELINE_STAGE_BOTTOM_OF_PIPE, pool, 0);
    }

    /** After dispatch {@code step} (from zero) in {@code cmd}: the query that ends it. */
    void after(MemorySegment cmd, long pool, int step) {
        vk.recordTimestamp(cmd, VkCompute.PIPELINE_STAGE_BOTTOM_OF_PIPE, pool, step + 1);
    }

    /** The run given {@code serial} records into {@code pool}, its dispatches {@code kernels} in order. */
    void submitted(long serial, long pool, List<String> kernels) {
        inFlight.put(serial, new Timed(pool, kernels));
    }

    /**
     * The run given {@code serial} has finished: its passes told, if it was timed. Called once its fence is seen,
     * before anything may record into its pool again.
     */
    void finished(long serial) {
        Timed run = inFlight.remove(serial);
        if (run == null || found == 0) {
            return;
        }
        int n = run.kernels().size();
        long[] ticks = vk.timestamps(run.pool(), 0, n + 1);
        if (ticks == null) {
            return;
        }
        for (int i = 0; i < n; i++) {
            long nanos = Math.round(((ticks[i + 1] - ticks[i]) & mask) * tickNanos);
            long start = Math.round(offset + (ticks[i] & mask) * tickNanos);
            Probe.span(Lane.GPU, "pass " + run.kernels().get(i), start, nanos,
                    "queue=compute submit=" + serial + " step=" + (i + 1) + "/" + n);
        }
    }

    /**
     * Whether a calibration is due: none yet, or the last older than {@link #RECALIBRATE_NANOS}. Asked only when the
     * queue is idle, so the timestamp is written as soon as it is submitted.
     */
    boolean due() {
        return found == 0 || System.nanoTime() - found > RECALIBRATE_NANOS;
    }

    /** The command buffer a calibration submits: one timestamp. */
    void recordCalibration(MemorySegment cmd) {
        vk.recordResetQueries(cmd, calibrationPool, 0, 1);
        vk.recordTimestamp(cmd, VkCompute.PIPELINE_STAGE_BOTTOM_OF_PIPE, calibrationPool, 0);
    }

    /** The calibration submitted between host clock readings {@code before} and {@code after} has finished. */
    void calibrated(long before, long after) {
        long[] tick = vk.timestamps(calibrationPool, 0, 1);
        if (tick == null || (found != 0 && after - before > WORST_ROUND_TRIP_NANOS)) {
            if (found != 0) {
                found = System.nanoTime();                       // try again next time, keep the one we have
            }
            return;
        }
        offset = (before + after) / 2.0 - (tick[0] & mask) * tickNanos;
        found = after;
        DeviceClocks.calibrated(vk.deviceAddress(), offset, tickNanos, mask);
    }

    /** Frees a pool {@link #poolFor} made. */
    void free(long pool) {
        vk.destroyQueryPool(pool);
    }

    void close() {
        vk.destroyQueryPool(calibrationPool);
    }
}
