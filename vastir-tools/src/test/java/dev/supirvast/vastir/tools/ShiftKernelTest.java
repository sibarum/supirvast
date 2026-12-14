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
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Shifts by any amount, including the width and more, and negative amounts: the amount is taken modulo the shifted
 * operand's width, as {@link BinaryOp#SHIFT_LEFT} defines. SPIR-V alone leaves a shift by the width or more
 * undefined, so the lowering masks the amount; the CPU masks it to the declared width, which for i8/i16 is not what
 * Java's {@code int} shift does. Covered: i32 left, arithmetic and logical right; i16 left and right; i64 left; an
 * i32 vector, whose mask is a vector; and constant amounts, which the lowering masks itself. CPU (Truffle) vs GPU
 * (Vulkan) vs a Java reference.
 */
class ShiftKernelTest {

    private static final Type.Int I32 = Type.int32();
    private static final Type.Int U32 = Type.uint32();
    private static final Type.Int I16 = Type.int16();
    private static final Type.Int I64 = Type.int64();
    private static final Type.Vector IVEC2 = new Type.Vector(I32, 2);

    // Buffers ordered so slot index == binding == position in the int[][] passed to both backends.
    private static final Buffer SHL32 = new Buffer("shl32", 0);
    private static final Buffer SAR32 = new Buffer("sar32", 1);
    private static final Buffer SHR32 = new Buffer("shr32", 2);
    private static final Buffer SHL16 = new Buffer("shl16", 3);
    private static final Buffer SAR16 = new Buffer("sar16", 4);
    private static final Buffer SHL64 = new Buffer("shl64", 5);
    private static final Buffer VEC = new Buffer("vec", 6);
    private static final Buffer CONST = new Buffer("const", 7);
    private static final Buffer A = new Buffer("a", 8);
    private static final Buffer S = new Buffer("s", 9);
    private static final List<Buffer> BUFFERS = List.of(SHL32, SAR32, SHR32, SHL16, SAR16, SHL64, VEC, CONST, A, S);
    private static final int OUTPUTS = 8;

    private static Expr bin(BinaryOp op, Expr lhs, Expr rhs) {
        return new Expr.Binary(op, lhs, rhs);
    }

    private static Function shiftKernel() {
        Expr gid = new Expr.InvocationId();
        Expr a = new Expr.BufferLoad(A, gid);
        Expr s = new Expr.BufferLoad(S, gid);
        Expr one = new Expr.ConstInt(I32, 1);

        Expr logical = new Expr.Bitcast(bin(BinaryOp.SHIFT_RIGHT, new Expr.Bitcast(a, U32), new Expr.Bitcast(s, U32)),
                I32);
        Expr a16 = new Expr.Convert(a, I16);
        Expr s16 = new Expr.Convert(s, I16);
        // The high word of (i64)a << (i64)s: a 64-bit shift masks to 6 bits, so 32..63 must reach it.
        Expr shl64High = new Expr.Convert(
                bin(BinaryOp.SHIFT_RIGHT,
                        bin(BinaryOp.SHIFT_LEFT, new Expr.Convert(a, I64), new Expr.Convert(s, I64)),
                        new Expr.ConstInt(I64, 32)),
                I32);
        // ivec2(a, a + 1) << ivec2(s, s + 1), its second component.
        Expr vector = new Expr.VectorExtract(
                bin(BinaryOp.SHIFT_LEFT,
                        new Expr.VectorConstruct(IVEC2, List.of(a, bin(BinaryOp.ADD, a, one))),
                        new Expr.VectorConstruct(IVEC2, List.of(s, bin(BinaryOp.ADD, s, one)))),
                1);
        // (a << 33) ^ (a >> 37): constant amounts, the same as << 1 and >> 5.
        Expr constant = bin(BinaryOp.BIT_XOR,
                bin(BinaryOp.SHIFT_LEFT, a, new Expr.ConstInt(I32, 33)),
                bin(BinaryOp.SHIFT_RIGHT, a, new Expr.ConstInt(I32, 37)));

        Region body = Region.of(
                new Statement.BufferStore(SHL32, gid, bin(BinaryOp.SHIFT_LEFT, a, s)),
                new Statement.BufferStore(SAR32, gid, bin(BinaryOp.SHIFT_RIGHT, a, s)),
                new Statement.BufferStore(SHR32, gid, logical),
                new Statement.BufferStore(SHL16, gid, new Expr.Convert(bin(BinaryOp.SHIFT_LEFT, a16, s16), I32)),
                new Statement.BufferStore(SAR16, gid, new Expr.Convert(bin(BinaryOp.SHIFT_RIGHT, a16, s16), I32)),
                new Statement.BufferStore(SHL64, gid, shl64High),
                new Statement.BufferStore(VEC, gid, vector),
                new Statement.BufferStore(CONST, gid, constant),
                new Statement.ReturnVoid());
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), body);
    }

    @Test
    void shiftsByAnyAmountAgreeOnCpuAndGpu() {
        int[] s = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 100, -1, -32, Integer.MIN_VALUE};
        int n = s.length;
        int[] a = new int[n];
        for (int i = 0; i < n; i++) {
            a[i] = i % 2 == 0 ? 0x8123_4567 + i : 0x1234_5678 + i;
        }

        int[][] expected = new int[OUTPUTS][n];
        for (int i = 0; i < n; i++) {
            expected[0][i] = a[i] << s[i];
            expected[1][i] = a[i] >> s[i];
            expected[2][i] = a[i] >>> s[i];
            expected[3][i] = (short) ((short) a[i] << (s[i] & 15));
            expected[4][i] = (short) a[i] >> (s[i] & 15);
            expected[5][i] = (int) (((long) a[i] << s[i]) >> 32);
            expected[6][i] = (a[i] + 1) << (s[i] + 1);
            expected[7][i] = (a[i] << 1) ^ (a[i] >> 5);
        }

        Function kernel = shiftKernel();
        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1)))
                .toByteArray();

        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected the shift kernel:\n" + validation.output());
        }

        CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, BUFFERS);
        int[][] cpuBuffers = buffers(a, s);
        for (int i = 0; i < n; i++) {
            cpu.call(i, cpuBuffers);
        }
        for (int k = 0; k < OUTPUTS; k++) {
            assertArrayEquals(expected[k], cpuBuffers[k], "CPU " + BUFFERS.get(k).name());
        }

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[][] gpuOut = vulkan.executeKernel(spirv, "main", buffers(a, s), n);
        for (int k = 0; k < OUTPUTS; k++) {
            assertArrayEquals(expected[k], gpuOut[k], "GPU " + BUFFERS.get(k).name());
        }
    }

    private static int[][] buffers(int[] a, int[] s) {
        int[][] out = new int[BUFFERS.size()][];
        for (int k = 0; k < OUTPUTS; k++) {
            out[k] = new int[a.length];
        }
        out[OUTPUTS] = a.clone();
        out[OUTPUTS + 1] = s.clone();
        return out;
    }
}
