package dev.supirvast.vastir.tools;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static dev.supirvast.vastir.build.Body.I32;
import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.load;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A buffer and a timeline made by something else on the same device, as a window's feed makes a slot and the timeline
 * its writer signals: a run here writes the one and signals the other, and closing what was borrowed leaves both to
 * their maker.
 */
class BorrowedBufferTest {

    /** Not a multiple of the workgroup, so the tail is stopped. */
    private static final int N = 1000;
    private static final int WORKGROUP = 64;

    @Test
    void aRunWritesABorrowedBufferAndSignalsABorrowedTimeline() {
        assumeTrue(GpuContext.isAvailable(), "no GPU here");
        try (GpuContext context = GpuContext.open()) {
            // The maker's: a buffer larger than what is used here, and a timeline, as a feed would make them.
            GpuContext.DeviceBuffer made = context.allocateBuffer(N + 24);
            GpuContext.Timeline madeTimeline = context.timeline(0);
            int[] source = new int[N];
            for (int k = 0; k < N; k++) {
                source[k] = 7 * k - 300;
            }
            try (Accelerator accelerator = Accelerator.on(context)) {
                ResidentBuffer from = accelerator.allocate(I32, N);
                from.write(source);
                ResidentBuffer slot = accelerator.borrow(I32, N, made.vkBuffer());
                assertTrue(slot.onDevice());
                assertEquals(made.vkBuffer(), slot.vkBuffer(), "the borrowed buffer is the maker's, not a copy");
                GpuContext.Timeline timeline = accelerator.borrowTimeline(madeTimeline.handle());
                assertTrue(timeline.borrowed());
                KernelHandle plusOne = accelerator.register(new KernelSpec(plusOne(), List.of(
                        KernelColumn.output("from", 0, I32).withLength(N),
                        KernelColumn.output("to", 1, I32).withLength(N))).withWorkgroupSize(WORKGROUP)).orElseThrow();
                try (DispatchSequence write = accelerator.sequence().dispatch(plusOne, List.of(from, slot), N).build()) {
                    assertTrue(write.recorded(), "the sequence fell back to the CPU");
                    write.run(List.of(), List.of(timeline.at(1)));
                    assertTrue(madeTimeline.await(1, 30_000_000_000L), "the maker's timeline was not signalled");
                }
                int[] expected = new int[N];
                for (int k = 0; k < N; k++) {
                    expected[k] = source[k] + 1;
                }
                assertArrayEquals(expected, slot.read(), "read through the borrowed buffer");
                slot.close();
                timeline.close();
                assertThrows(IllegalStateException.class, slot::vkBuffer, "a closed borrowed buffer is forgotten");
            }
            // The accelerator is closed, and closed what it borrowed: the maker's buffer and timeline are still there.
            int[] kept = context.read(made, N);
            assertEquals(source[N - 1] + 1, kept[N - 1], "the maker's buffer outlived the borrower");
            assertEquals(1, madeTimeline.value());
            madeTimeline.signal(2);
            assertEquals(2, madeTimeline.value(), "the maker's timeline outlived the borrower");
            madeTimeline.close();
            made.close();
        }
    }

    @Test
    void aNullHandleIsRefused() {
        assumeTrue(GpuContext.isAvailable(), "no GPU here");
        try (GpuContext context = GpuContext.open(); Accelerator accelerator = Accelerator.on(context)) {
            assertThrows(IllegalArgumentException.class, () -> accelerator.borrow(I32, N, 0));
            assertThrows(IllegalArgumentException.class, () -> accelerator.borrowTimeline(0));
        }
    }

    /** {@code to[k] = from[k] + 1}. */
    private static Function plusOne() {
        Buffer from = new Buffer("from", 0, I32);
        Buffer to = new Buffer("to", 1, I32);
        Body b = new Body();
        LocalVar k = b.let("k", new Expr.InvocationId());
        b.when(lt(v(k), new Expr.InvocationCount()), t -> t.store(to, v(k), add(load(from, v(k)), i(1))));
        return new Function("plusOne", new Type.FunctionType(Type.VOID, List.of()), b.finish());
    }
}
