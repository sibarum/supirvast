package dev.supirvast.vastir.tools;

import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;
import sibarum.probe.Lane;
import sibarum.probe.LiveSink;
import sibarum.probe.Probe;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Each dispatch of a recorded run, timed on the GPU and told to the probe ({@link PassTimes}). Runs in a JVM of its
 * own with the probe's GPU lane on and tracing (see the pom), as a profiled application would.
 */
class PassTimesTest {

    private static final Type.Int I32 = Type.int32();
    private static final int N = 1 << 16;

    /** A row the probe told: its time, kind and detail. */
    private record Told(long mono, String kind, String detail) {}

    @Test
    void everyPassOfEveryRunIsToldWithItsKernelItsLengthAndWhenItBegan() {
        assertTrue(Probe.ON && Lane.GPU.on() && Probe.tracing(Lane.GPU), "this JVM is started profiling the GPU");
        List<Told> told = new CopyOnWriteArrayList<>();
        LiveSink sink = (seq, mono, wall, thread, lane, kind, detail) -> {
            if (lane == Lane.GPU && kind.startsWith("pass ")) {
                told.add(new Told(mono, kind, detail));
            }
        };
        assertTrue(Probe.attach(sink));
        try (Accelerator accelerator = new Accelerator()) {
            assumeTrue(accelerator.capabilities().gpuAvailable() || Boolean.getBoolean("supirvast.requireGpu"),
                    "no Vulkan device");
            KernelHandle triple = accelerator.register(spec("triple", BinaryOp.MUL, 3)).orElseThrow();
            KernelHandle bump = accelerator.register(spec("bump", BinaryOp.ADD, 1)).orElseThrow();
            ResidentBuffer a = accelerator.allocate(I32, N);
            ResidentBuffer b = accelerator.allocate(I32, N);
            a.write(new int[N]);
            long before = System.nanoTime() - Probe.originNanos();
            int runs = 5;
            try (DispatchSequence sequence = accelerator.sequence()
                    .dispatch(triple, List.of(a, b), N)
                    .dispatch(bump, List.of(b, a), N)
                    .build()) {
                for (int r = 0; r < runs; r++) {
                    sequence.run();
                }
                int[] expected = new int[N];
                for (int r = 0; r < runs; r++) {
                    for (int k = 0; k < N; k++) {
                        expected[k] = expected[k] * 3 + 1;
                    }
                }
                assertArrayEquals(expected, a.read(), "timing a run does not change what it computes");
            }
            long after = System.nanoTime() - Probe.originNanos();

            assertEquals(2 * runs, told.size(), "a row for each pass of each run: " + told);
            for (int r = 0; r < runs; r++) {
                Told first = told.get(2 * r);
                Told second = told.get(2 * r + 1);
                assertEquals("pass triple", first.kind(), "named for its kernel's entry point");
                assertEquals("pass bump", second.kind());
                assertTrue(first.detail().contains(" queue=compute ") && first.detail().endsWith(" step=1/2"),
                        first.detail());
                assertTrue(second.detail().endsWith(" step=2/2"), second.detail());
                long start1 = at(first.detail());
                long start2 = at(second.detail());
                assertTrue(start1 >= before && start2 <= after, "began while the test ran: " + first + " " + second);
                assertTrue(start2 >= start1, "the second pass begins once the first has: " + first + " " + second);
                assertTrue(first.mono() >= start1, "told after it began");
            }
        } finally {
            Probe.detach(sink);
        }
    }

    @Test
    void timingTurnedOffAndOnWhileASequenceRunsTimesOnlyTheRunsSubmittedWhileOn() {
        List<String> told = new CopyOnWriteArrayList<>();
        LiveSink sink = (seq, mono, wall, thread, lane, kind, detail) -> {
            if (lane == Lane.GPU && kind.startsWith("pass ")) {
                told.add(kind);
            }
        };
        assertTrue(Probe.attach(sink));
        try (Accelerator accelerator = new Accelerator()) {
            assumeTrue(accelerator.capabilities().gpuAvailable() || Boolean.getBoolean("supirvast.requireGpu"),
                    "no Vulkan device");
            KernelHandle triple = accelerator.register(spec("triple", BinaryOp.MUL, 3)).orElseThrow();
            ResidentBuffer a = accelerator.allocate(I32, N);
            ResidentBuffer b = accelerator.allocate(I32, N);
            a.write(new int[N]);
            try (DispatchSequence sequence = accelerator.sequence().dispatch(triple, List.of(a, b), N).build()) {
                assertTrue(Probe.timePasses(false));
                for (int r = 0; r < 3; r++) {
                    sequence.run().await();
                }
                assertEquals(List.of(), told, "nothing timed while it is off");
                assertTrue(Probe.timePasses(true));
                for (int r = 0; r < 4; r++) {
                    sequence.run().await();
                }
                assertEquals(4, told.size(), "each run submitted once it is on: " + told);
                assertTrue(Probe.timePasses(false));
                for (int r = 0; r < 3; r++) {
                    sequence.run().await();
                }
                assertEquals(4, told.size(), "and none once it is off again: " + told);
            }
        } finally {
            Probe.timePasses(true);
            Probe.detach(sink);
        }
    }

    /** The {@code at=} word of a late span's detail. */
    private static long at(String detail) {
        for (String word : detail.split(" ")) {
            if (word.startsWith("at=")) {
                return Long.parseLong(word.substring(3));
            }
        }
        throw new AssertionError("no start in " + detail);
    }

    /** {@code to[i] = from[i] <op> k}, named {@code name}. */
    private static KernelSpec spec(String name, BinaryOp op, int k) {
        Buffer from = new Buffer("from", 0, I32);
        Buffer to = new Buffer("to", 1, I32);
        List<Statement> body = new ArrayList<>();
        body.add(new Statement.BufferStore(to, new Expr.InvocationId(),
                new Expr.Binary(op, new Expr.BufferLoad(from, new Expr.InvocationId()), new Expr.ConstInt(I32, k))));
        body.add(new Statement.ReturnVoid());
        Function f = new Function(name, new Type.FunctionType(Type.VOID, List.of()), new Region(body));
        return new KernelSpec(f, List.of(KernelColumn.input("from", 0, I32), KernelColumn.output("to", 1, I32)));
    }
}
