package dev.supirvast.vulkan;

import java.util.Map;
import java.util.OptionalLong;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Each device's timestamps put on {@link System#nanoTime()}'s clock, as the last calibration of a profiled context on
 * it found (vastir-tools' {@code PassTimes}). Every queue of one device writes timestamps in the same domain, so a
 * graphics queue whose submissions are somebody else's, and that cannot be calibrated alone, places its timestamps by
 * a compute context's calibration on the same device. Filled only while the probe's GPU lane is on. Devices are known
 * by their {@code VkDevice} handle's address.
 */
public final class DeviceClocks {

    /** Host nanoseconds at tick zero, nanoseconds a tick, and the bits a timestamp keeps, by {@code VkDevice}. */
    private record Clock(double offset, double tickNanos, long mask) {}

    private static final Map<Long, Clock> CLOCKS = new ConcurrentHashMap<>();

    private DeviceClocks() {
    }

    /**
     * Whether the GPU's passes and draws are to be timed, one by one, and told to the probe: asked for with
     * {@code -Dprobe.passes=true} (or {@code PROBE_PASSES=true}), on top of the probe's GPU lane. Never on by itself,
     * since a run the Inspector can attach to has every lane on, and a row for every dispatch is tens of thousands
     * a second in a simulation.
     */
    public static boolean timingAsked() {
        String v = System.getProperty("probe.passes", System.getenv("PROBE_PASSES"));
        return v != null && (v.equalsIgnoreCase("true") || v.equals("1") || v.equalsIgnoreCase("on"));
    }

    /** A calibration of {@code device}: host nanoseconds at its tick zero. */
    public static void calibrated(long device, double offset, double tickNanos, long mask) {
        CLOCKS.put(device, new Clock(offset, tickNanos, mask));
    }

    /** {@code device}'s clock is gone with it. */
    public static void forget(long device) {
        CLOCKS.remove(device);
    }

    /** Whether {@code device} has been calibrated, so its ticks can be placed and measured. */
    public static boolean known(long device) {
        return CLOCKS.containsKey(device);
    }

    /** When tick {@code tick} of {@code device} was, on {@link System#nanoTime()}'s clock; empty if not calibrated. */
    public static OptionalLong nanosAt(long device, long tick) {
        Clock c = CLOCKS.get(device);
        return c == null ? OptionalLong.empty() : OptionalLong.of(Math.round(c.offset() + (tick & c.mask()) * c.tickNanos()));
    }

    /** Nanoseconds from tick {@code from} to tick {@code to} of {@code device}; -1 if it has not been calibrated. */
    public static long nanosBetween(long device, long from, long to) {
        Clock c = CLOCKS.get(device);
        return c == null ? -1 : Math.round(((to - from) & c.mask()) * c.tickNanos());
    }
}
