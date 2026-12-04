package dev.supirvast.vastir.tools;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.function.IntBinaryOperator;
import java.util.function.LongBinaryOperator;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Signed {@code DIV} and {@code MOD} with negative operands, CPU vs GPU, on every local GPU (discrete and
 * integrated, each that is there).
 *
 * <p>Both are truncated, as Java's {@code /} and {@code %}: the quotient rounds toward zero and the remainder takes
 * the sign of the dividend, {@code -7 % 3 == -1}, {@code 7 % -3 == 1}. Vulkan makes {@code OpSRem} and
 * {@code OpSMod} poison when an operand is negative (unless {@code maintenance8} is enabled), so a signed remainder
 * must not lower to them; lowered to {@code OpSRem}, an RTX gave {@code -1 % 3} as 0 and {@code -2 % 3} as 2.
 *
 * <p>Covered: i32 and i64, scalar and vector, every sign combination of dividend and divisor, and an i64 divisor
 * wider than 32 bits. Not covered, as the backends need not agree there: a zero divisor, and
 * {@code MIN_VALUE / -1}.
 */
class SignedDivisionKernelTest {

    private static final Type.Int I32 = Type.int32();
    private static final Type.Int I64 = Type.int64();
    private static final Type.Vector IVEC4 = new Type.Vector(I32, 4);
    private static final Type.Vector I64VEC2 = new Type.Vector(I64, 2);
    /** Scales an i32 input into a dividend that needs 64 bits. */
    private static final long WIDE = 3_000_000_011L;
    /** Scales an i32 input into a divisor wider than 32 bits. */
    private static final long WIDE_DIVISOR = 5_000_000_029L;

    // Dividends and divisors: every sign combination, exact and inexact quotients, |a| < |b|, and the extremes.
    private static final int[] A = {-1, -2, -3, -4, -7, 7, -7, 7, 0, 5, -5, -100, 100, Integer.MIN_VALUE + 1,
            Integer.MAX_VALUE, Integer.MIN_VALUE, -9, 9};
    private static final int[] B = {3, 3, 3, 3, 3, -3, -3, 3, -5, 7, 7, -7, -7, 3, -2, 7, -9, -1};

    /** One output buffer: the kernel expression that fills it, and what Java says it must hold. */
    private record Output(String name, Expr value, IntBinaryOperator reference) {}

    @Test
    void signedDivisionAndRemainderAgreeOnCpuAndGpu() {
        run(false);
    }

    /** i64 vectors, GPU against Java alone: the CPU backend has no 64-bit vectors yet. */
    @Test
    void signedI64VectorDivisionAndRemainderOnGpu() {
        run(true);
    }

    private static Expr neg(Expr e) {
        return new Expr.Unary(UnaryOp.NEGATE, e);
    }

    private static Expr bin(BinaryOp op, Expr lhs, Expr rhs) {
        return new Expr.Binary(op, lhs, rhs);
    }

    private static Expr i64(long v) {
        return new Expr.ConstInt(I64, v);
    }

    /**
     * The kernel's outputs over inputs {@code a} and {@code b}: with {@code i64Vectors} the i64-vector cases only,
     * otherwise all the others.
     */
    private static List<Output> outputs(Expr a, Expr b, boolean i64Vectors) {
        List<Output> out = new ArrayList<>();
        Expr la = bin(BinaryOp.MUL, new Expr.Convert(a, I64), i64(WIDE));
        Expr lb = new Expr.Convert(b, I64);

        if (i64Vectors) {
            // (la, -la) op (-lb, lb).
            Expr vla = new Expr.VectorConstruct(I64VEC2, List.of(la, neg(la)));
            Expr vlb = new Expr.VectorConstruct(I64VEC2, List.of(neg(lb), lb));
            Expr mod = bin(BinaryOp.MOD, vla, vlb);
            Expr div = bin(BinaryOp.DIV, vla, vlb);
            addWords(out, "i64vec2 mod lane 0", new Expr.VectorExtract(mod, 0), (x, y) -> (x * WIDE) % -y);
            addWords(out, "i64vec2 mod lane 1", new Expr.VectorExtract(mod, 1), (x, y) -> -(x * WIDE) % y);
            addWords(out, "i64vec2 div lane 0", new Expr.VectorExtract(div, 0), (x, y) -> (x * WIDE) / -y);
            addWords(out, "i64vec2 div lane 1", new Expr.VectorExtract(div, 1), (x, y) -> -(x * WIDE) / y);
            return out;
        }

        // i32 scalar.
        out.add(new Output("i32 div", bin(BinaryOp.DIV, a, b), (x, y) -> x / y));
        out.add(new Output("i32 mod", bin(BinaryOp.MOD, a, b), (x, y) -> x % y));

        // i32 vector: (a, -a, a, -a) op (b, b, -b, -b), each lane stored on its own.
        Expr va = new Expr.VectorConstruct(IVEC4, List.of(a, neg(a), a, neg(a)));
        Expr vb = new Expr.VectorConstruct(IVEC4, List.of(b, b, neg(b), neg(b)));
        int[][] signs = {{1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
        for (BinaryOp op : List.of(BinaryOp.DIV, BinaryOp.MOD)) {
            Expr v = bin(op, va, vb);
            for (int lane = 0; lane < 4; lane++) {
                int sa = signs[lane][0];
                int sb = signs[lane][1];
                IntBinaryOperator ref = op == BinaryOp.DIV
                        ? (x, y) -> (sa * x) / (sb * y)
                        : (x, y) -> (sa * x) % (sb * y);
                out.add(new Output("ivec4 " + op + " lane " + lane, new Expr.VectorExtract(v, lane), ref));
            }
        }

        // i64 scalar: a dividend that needs 64 bits, over an i32 divisor and over a divisor wider than 32 bits.
        Expr wideB = bin(BinaryOp.MUL, lb, i64(WIDE_DIVISOR));
        addWords(out, "i64 div", bin(BinaryOp.DIV, la, lb), (x, y) -> (x * WIDE) / y);
        addWords(out, "i64 mod", bin(BinaryOp.MOD, la, lb), (x, y) -> (x * WIDE) % y);
        addWords(out, "i64 div wide", bin(BinaryOp.DIV, la, wideB), (x, y) -> (x * WIDE) / (y * WIDE_DIVISOR));
        addWords(out, "i64 mod wide", bin(BinaryOp.MOD, la, wideB), (x, y) -> (x * WIDE) % (y * WIDE_DIVISOR));
        return out;
    }

    /** An i64 result, stored as its low and its high word. */
    private static void addWords(List<Output> out, String name, Expr value, LongBinaryOperator reference) {
        out.add(new Output(name + " (low)", new Expr.Convert(value, I32),
                (x, y) -> (int) reference.applyAsLong(x, y)));
        out.add(new Output(name + " (high)", new Expr.Convert(bin(BinaryOp.SHIFT_RIGHT, value, i64(32)), I32),
                (x, y) -> (int) (reference.applyAsLong(x, y) >> 32)));
    }

    private static void run(boolean i64Vectors) {
        int n = A.length;
        Expr gid = new Expr.InvocationId();

        // Built twice: once to count the outputs (and so place the inputs after them), once for real.
        int outputCount = outputs(new Expr.ConstInt(I32, 1), new Expr.ConstInt(I32, 1), i64Vectors).size();
        Buffer bufA = new Buffer("a", outputCount);
        Buffer bufB = new Buffer("b", outputCount + 1);
        List<Output> outputs = outputs(new Expr.BufferLoad(bufA, gid), new Expr.BufferLoad(bufB, gid), i64Vectors);

        List<Buffer> buffers = new ArrayList<>();
        List<Statement> body = new ArrayList<>();
        for (int k = 0; k < outputCount; k++) {
            Buffer buffer = new Buffer("out" + k, k);
            buffers.add(buffer);
            body.add(new Statement.BufferStore(buffer, gid, outputs.get(k).value()));
        }
        buffers.add(bufA);
        buffers.add(bufB);
        body.add(new Statement.ReturnVoid());
        Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()),
                Region.of(body.toArray(Statement[]::new)));

        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1)))
                .toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected the kernel:\n" + validation.output());
        }

        int[][] expected = new int[outputCount][n];
        for (int k = 0; k < outputCount; k++) {
            for (int i = 0; i < n; i++) {
                expected[k][i] = outputs.get(k).reference().applyAsInt(A[i], B[i]);
            }
        }

        // CPU, which must give Java's answers; the GPU is then held to those same answers.
        if (!i64Vectors) {
            CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, buffers);
            int[][] cpuBuffers = freshBuffers(outputCount, n);
            for (int i = 0; i < n; i++) {
                cpu.call(i, cpuBuffers);
            }
            for (int k = 0; k < outputCount; k++) {
                assertArrayEquals(expected[k], cpuBuffers[k], "CPU " + outputs.get(k).name());
            }
        }

        // GPU: every local device, discrete and integrated.
        List<String> ran = new ArrayList<>();
        List<String> failures = new ArrayList<>();
        if (GpuContext.isAvailable()) {
            for (String selector : List.of("discrete", "integrated")) {
                GpuContext context;
                try {
                    context = GpuContext.open(selector);
                } catch (IllegalStateException noSuchDevice) {
                    continue;
                }
                int[][] gpu;
                String device;
                try (context; GpuContext.ResidentKernel resident = context.build(spirv, "main", buffers.size())) {
                    device = context.deviceName();
                    gpu = context.dispatch(resident, freshBuffers(outputCount, n), n);
                }
                ran.add(device);
                for (int k = 0; k < outputCount; k++) {
                    for (int i = 0; i < n; i++) {
                        if (gpu[k][i] != expected[k][i]) {
                            failures.add(device + ": " + outputs.get(k).name() + " of " + A[i] + ", " + B[i]
                                    + ": expected " + expected[k][i] + ", GPU " + gpu[k][i]);
                        }
                    }
                }
            }
        }
        if (ran.isEmpty()) {
            if (Boolean.getBoolean("supirvast.requireGpu")) {
                fail("-Dsupirvast.requireGpu=true but no Vulkan device was available");
            }
            assumeTrue(false, "no Vulkan compute device available");
        }
        assertTrue(failures.isEmpty(), () -> failures.size() + " GPU results differ from the CPU's on " + ran
                + ":\n" + String.join("\n", failures));
    }

    private static int[][] freshBuffers(int outputCount, int n) {
        int[][] buffers = new int[outputCount + 2][];
        for (int k = 0; k < outputCount; k++) {
            buffers[k] = new int[n];
        }
        buffers[outputCount] = A.clone();
        buffers[outputCount + 1] = B.clone();
        return buffers;
    }
}
