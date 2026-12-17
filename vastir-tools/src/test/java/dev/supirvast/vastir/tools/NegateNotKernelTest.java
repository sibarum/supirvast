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

import java.util.List;
import java.util.function.IntUnaryOperator;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link UnaryOp#NEGATE} and {@link UnaryOp#NOT} on 8- and 16-bit integers, whose result must wrap to the width, and
 * on vectors: CPU (Truffle) vs GPU (Vulkan) vs Java. A narrow result is shifted right by one before it is widened,
 * since the widening alone would drop the bits that a result left unwrapped has too many of.
 */
class NegateNotKernelTest {

    private static final Type.Int I32 = Type.int32();
    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer A = new Buffer("a", 1);
    private static final List<Buffer> BUFFERS = List.of(OUT, A);
    private static final int[] VALUES = {0, 1, 5, 127, 128, 255, 256, 32767, 32768, 65535, -1, -5, -128, -32768,
            Integer.MIN_VALUE, Integer.MAX_VALUE};

    @Test
    void narrowResultsWrap() {
        for (int width : new int[] {8, 16}) {
            int mask = (1 << width) - 1;
            for (UnaryOp op : List.of(UnaryOp.NEGATE, UnaryOp.NOT)) {
                IntUnaryOperator java = op == UnaryOp.NEGATE ? v -> -v : v -> ~v;
                agree(op + " u" + width, narrow(op, new Type.Int(width, false)),
                        v -> (java.applyAsInt(v) & mask) >>> 1);
                agree(op + " i" + width, narrow(op, new Type.Int(width, true)),
                        v -> ((java.applyAsInt(v) << (32 - width)) >> (32 - width) >> 1) & mask);
            }
        }
    }

    @Test
    void vectorsAreComponentwise() {
        Expr a = a();
        Expr zero = new Expr.ConstInt(I32, 0);
        Expr ints = new Expr.VectorConstruct(new Type.Vector(I32, 2), List.of(zero, a));
        agree("NEGATE ivec2", new Expr.VectorExtract(new Expr.Unary(UnaryOp.NEGATE, ints), 1), v -> -v);
        agree("NOT ivec2", new Expr.VectorExtract(new Expr.Unary(UnaryOp.NOT, ints), 1), v -> ~v);

        Type.Float f32 = Type.float32();
        Expr floats = new Expr.VectorConstruct(new Type.Vector(f32, 2),
                List.of(new Expr.ConstFloat(f32, 0), new Expr.Convert(a, f32)));
        agree("NEGATE vec2", new Expr.Bitcast(new Expr.VectorExtract(new Expr.Unary(UnaryOp.NEGATE, floats), 1), I32),
                v -> Float.floatToRawIntBits(-(float) v));
    }

    private static Expr a() {
        return new Expr.BufferLoad(A, new Expr.InvocationId());
    }

    /** {@code (op (type) a) >> 1}, widened and kept to the type's own bits. */
    private static Expr narrow(UnaryOp op, Type.Int type) {
        Expr result = new Expr.Binary(BinaryOp.SHIFT_RIGHT, new Expr.Unary(op, new Expr.Convert(a(), type)),
                new Expr.ConstInt(type, 1));
        return new Expr.Binary(BinaryOp.BIT_AND, new Expr.Convert(result, I32),
                new Expr.ConstInt(I32, (1 << type.width()) - 1));
    }

    private static void agree(String what, Expr result, IntUnaryOperator reference) {
        int n = VALUES.length;
        int[] expected = new int[n];
        for (int i = 0; i < n; i++) {
            expected[i] = reference.applyAsInt(VALUES[i]);
        }
        Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(
                new Statement.BufferStore(OUT, new Expr.InvocationId(), result), new Statement.ReturnVoid()));
        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1))).toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected " + what + ":\n" + validation.output());
        }

        CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, BUFFERS);
        int[][] cpuBuffers = {new int[n], VALUES.clone()};
        for (int i = 0; i < n; i++) {
            cpu.call(i, cpuBuffers);
        }
        assertArrayEquals(expected, cpuBuffers[0], "CPU " + what);

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[][] gpu = vulkan.executeKernel(spirv, "main", new int[][] {new int[n], VALUES.clone()}, n);
        assertArrayEquals(expected, gpu[0], "GPU " + what);
    }
}
