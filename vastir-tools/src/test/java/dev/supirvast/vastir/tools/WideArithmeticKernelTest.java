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

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link BinaryOp#MUL_HIGH}, {@link BinaryOp#ADD_CARRY} and {@link BinaryOp#SUB_BORROW}, the words a big integer's
 * limbs pass between them: CPU (Truffle) vs GPU (Vulkan) vs {@link BigInteger}. At 8, 16, 32 and 64 bits, signed and
 * unsigned for the product, on every pair of edge values and on random ones; and on a vector.
 */
class WideArithmeticKernelTest {

    private static final Type.Int I32 = Type.int32();
    private static final Type.Int U32 = Type.uint32();

    // Operands as two words each, low then high, so one kernel shape serves every width.
    private static final Buffer LO = new Buffer("lo", 0);
    private static final Buffer HI = new Buffer("hi", 1);
    private static final Buffer A_LO = new Buffer("aLo", 2);
    private static final Buffer A_HI = new Buffer("aHi", 3);
    private static final Buffer B_LO = new Buffer("bLo", 4);
    private static final Buffer B_HI = new Buffer("bHi", 5);
    private static final List<Buffer> BUFFERS = List.of(LO, HI, A_LO, A_HI, B_LO, B_HI);

    @Test
    void narrowWordsAgree() {
        for (int width : new int[] {8, 16}) {
            agree(BinaryOp.MUL_HIGH, new Type.Int(width, true));
            agree(BinaryOp.MUL_HIGH, new Type.Int(width, false));
            agree(BinaryOp.ADD_CARRY, new Type.Int(width, false));
            agree(BinaryOp.SUB_BORROW, new Type.Int(width, false));
        }
    }

    @Test
    void wordsAgree() {
        agree(BinaryOp.MUL_HIGH, I32);
        agree(BinaryOp.MUL_HIGH, U32);
        agree(BinaryOp.ADD_CARRY, U32);
        agree(BinaryOp.SUB_BORROW, U32);
    }

    @Test
    void longWordsAgree() {
        agree(BinaryOp.MUL_HIGH, Type.int64());
        agree(BinaryOp.MUL_HIGH, Type.uint64());
        agree(BinaryOp.ADD_CARRY, Type.uint64());
        agree(BinaryOp.SUB_BORROW, Type.uint64());
    }

    /** The second component of {@code uvec2(b, a) op uvec2(a, b)}: the pair struct's members are vectors. */
    @Test
    void vectorsAgree() {
        Type.Vector uvec2 = new Type.Vector(U32, 2);
        for (BinaryOp op : List.of(BinaryOp.MUL_HIGH, BinaryOp.ADD_CARRY, BinaryOp.SUB_BORROW)) {
            Expr a = load(A_LO, A_HI, U32);
            Expr b = load(B_LO, B_HI, U32);
            Expr result = new Expr.VectorExtract(new Expr.Binary(op,
                    new Expr.VectorConstruct(uvec2, List.of(b, a)),
                    new Expr.VectorConstruct(uvec2, List.of(a, b))), 1);
            agree(op, U32, result, "vector");
        }
    }

    private static void agree(BinaryOp op, Type.Int type) {
        agree(op, type, new Expr.Binary(op, load(A_LO, A_HI, type), load(B_LO, B_HI, type)), "scalar");
    }

    private static void agree(BinaryOp op, Type.Int type, Expr result, String shape) {
        String what = op + " " + type + " " + shape;
        List<long[]> pairs = pairs(type);
        int n = pairs.size();
        int[][] in = new int[4][n];
        int[][] expected = new int[2][n];
        for (int i = 0; i < n; i++) {
            long a = pairs.get(i)[0];
            long b = pairs.get(i)[1];
            in[0][i] = (int) a;
            in[1][i] = (int) (a >>> 32);
            in[2][i] = (int) b;
            in[3][i] = (int) (b >>> 32);
            long value = reference(op, value(a, type), value(b, type), type.width()).longValue();
            expected[0][i] = (int) value;
            expected[1][i] = type.width() == 64 ? (int) (value >>> 32) : 0;
        }

        Function kernel = kernel(result, type);
        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1))).toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected " + what + ":\n" + validation.output());
        }

        CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, BUFFERS);
        int[][] cpuBuffers = buffers(in, n);
        for (int i = 0; i < n; i++) {
            cpu.call(i, cpuBuffers);
        }
        assertArrayEquals(expected[0], cpuBuffers[0], "CPU low word, " + what);
        assertArrayEquals(expected[1], cpuBuffers[1], "CPU high word, " + what);

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[][] gpu = vulkan.executeKernel(spirv, "main", buffers(in, n), n);
        assertArrayEquals(expected[0], gpu[0], "GPU low word, " + what);
        assertArrayEquals(expected[1], gpu[1], "GPU high word, " + what);
    }

    /** The definition, in exact integers. */
    private static BigInteger reference(BinaryOp op, BigInteger a, BigInteger b, int width) {
        return switch (op) {
            case MUL_HIGH -> a.multiply(b).shiftRight(width);
            case ADD_CARRY -> a.add(b).shiftRight(width);
            case SUB_BORROW -> a.compareTo(b) < 0 ? BigInteger.ONE : BigInteger.ZERO;
            default -> throw new IllegalArgumentException(op.toString());
        };
    }

    /** The low {@code width} bits of {@code bits}, as {@code type} reads them. */
    private static BigInteger value(long bits, Type.Int type) {
        BigInteger unsigned = new BigInteger(Long.toUnsignedString(bits))
                .mod(BigInteger.ONE.shiftLeft(type.width()));
        return type.signed() && unsigned.testBit(type.width() - 1)
                ? unsigned.subtract(BigInteger.ONE.shiftLeft(type.width())) : unsigned;
    }

    private static List<long[]> pairs(Type.Int type) {
        long top = 1L << (type.width() - 1);
        long[] edges = {0, 1, 2, 3, top - 1, top, top + 1, -2, -1};
        List<long[]> pairs = new ArrayList<>();
        for (long a : edges) {
            for (long b : edges) {
                pairs.add(new long[] {a, b});
            }
        }
        Random random = new Random(1);
        for (int i = 0; i < 175; i++) {
            pairs.add(new long[] {random.nextLong(), random.nextLong()});
        }
        return pairs;
    }

    private static Function kernel(Expr result, Type.Int type) {
        Expr gid = new Expr.InvocationId();
        Expr low = type.width() == 32
                ? (type.signed() ? result : new Expr.Bitcast(result, I32))
                : new Expr.Convert(result, I32);
        Expr high = type.width() == 64
                ? new Expr.Convert(new Expr.Binary(BinaryOp.SHIFT_RIGHT, result, new Expr.ConstInt(type, 32)), I32)
                : new Expr.ConstInt(I32, 0);
        // A narrow result is widened by the target's sign, so an unsigned one is masked back to its own bits.
        if (type.width() < 32 && !type.signed()) {
            low = new Expr.Binary(BinaryOp.BIT_AND, low, new Expr.ConstInt(I32, (1L << type.width()) - 1));
        }
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(
                new Statement.BufferStore(LO, gid, low),
                new Statement.BufferStore(HI, gid, high),
                new Statement.ReturnVoid()));
    }

    /** An operand of {@code type} from its two words. */
    private static Expr load(Buffer lo, Buffer hi, Type.Int type) {
        Expr gid = new Expr.InvocationId();
        Expr low = new Expr.BufferLoad(lo, gid);
        if (type.width() == 32) {
            return type.signed() ? low : new Expr.Bitcast(low, type);
        }
        if (type.width() < 32) {
            return new Expr.Convert(low, type);
        }
        Type.Int u64 = Type.uint64();
        Expr joined = new Expr.Binary(BinaryOp.BIT_OR,
                new Expr.Convert(new Expr.Bitcast(low, U32), u64),
                new Expr.Binary(BinaryOp.SHIFT_LEFT,
                        new Expr.Convert(new Expr.Bitcast(new Expr.BufferLoad(hi, gid), U32), u64),
                        new Expr.ConstInt(u64, 32)));
        return type.signed() ? new Expr.Bitcast(joined, type) : joined;
    }

    private static int[][] buffers(int[][] in, int n) {
        return new int[][] {new int[n], new int[n], in[0].clone(), in[1].clone(), in[2].clone(), in[3].clone()};
    }
}
