package dev.supirvast.vastir.tools;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.vast.CoreToTruffle;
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
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link UnaryOp#HIGHEST_BIT}, {@link UnaryOp#LOWEST_BIT} and {@link UnaryOp#BIT_COUNT}: CPU (Truffle) vs GPU (Vulkan)
 * vs a Java loop over the bits. Zero, all ones, every power of two and its neighbours, negative numbers (where GLSL's
 * signed {@code findMSB} would differ) and random words; as i32, as u32 and on a vector.
 */
class BitKernelTest {

    private static final Type.Int I32 = Type.int32();
    private static final Type.Int U32 = Type.uint32();
    private static final List<UnaryOp> OPS = List.of(UnaryOp.HIGHEST_BIT, UnaryOp.LOWEST_BIT, UnaryOp.BIT_COUNT);

    @Test
    void bitsAgreeOnCpuAndGpu() {
        // For each op: of an i32, of a u32, and the second component of ivec2(0, a).
        List<Buffer> buffers = new ArrayList<>();
        List<Statement> body = new ArrayList<>();
        Buffer in = new Buffer("a", OPS.size() * 3);
        Expr gid = new Expr.InvocationId();
        Expr a = new Expr.BufferLoad(in, gid);
        for (UnaryOp op : OPS) {
            List<Expr> forms = List.of(
                    new Expr.Unary(op, a),
                    new Expr.Bitcast(new Expr.Unary(op, new Expr.Bitcast(a, U32)), I32),
                    new Expr.VectorExtract(new Expr.Unary(op, new Expr.VectorConstruct(new Type.Vector(I32, 2),
                            List.of(new Expr.ConstInt(I32, 0), a))), 1));
            for (Expr form : forms) {
                Buffer out = new Buffer("out" + buffers.size(), buffers.size());
                buffers.add(out);
                body.add(new Statement.BufferStore(out, gid, form));
            }
        }
        buffers.add(in);
        body.add(new Statement.ReturnVoid());
        Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()),
                Region.of(body.toArray(Statement[]::new)));

        int[] values = values();
        int n = values.length;
        int[][] expected = new int[OPS.size()][n];
        for (int i = 0; i < n; i++) {
            expected[0][i] = -1;
            expected[1][i] = -1;
            for (int bit = 0; bit < 32; bit++) {
                if ((values[i] >>> bit & 1) != 0) {
                    expected[0][i] = bit;
                    expected[1][i] = expected[1][i] < 0 ? bit : expected[1][i];
                    expected[2][i]++;
                }
            }
        }

        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1))).toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected the bit kernel:\n" + validation.output());
        }

        CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, buffers);
        int[][] cpuBuffers = fresh(values, buffers.size());
        for (int i = 0; i < n; i++) {
            cpu.call(i, cpuBuffers);
        }
        check("CPU", expected, cpuBuffers);

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        check("GPU", expected, vulkan.executeKernel(spirv, "main", fresh(values, buffers.size()), n));
    }

    @Test
    void otherWidthsAreRejected() {
        for (UnaryOp op : OPS) {
            assertThrows(IllegalArgumentException.class, () -> new Expr.Unary(op, new Expr.ConstInt(Type.int64(), 1)));
            assertThrows(IllegalArgumentException.class, () -> new Expr.Unary(op, new Expr.ConstInt(Type.int16(), 1)));
        }
    }

    private static void check(String where, int[][] expected, int[][] actual) {
        String[] forms = {"i32", "u32", "ivec2"};
        for (int k = 0; k < OPS.size() * forms.length; k++) {
            assertArrayEquals(expected[k / forms.length], actual[k],
                    where + " " + OPS.get(k / forms.length) + " " + forms[k % forms.length]);
        }
    }

    private static int[] values() {
        List<Integer> values = new ArrayList<>(List.of(0, -1));
        for (int bit = 0; bit < 32; bit++) {
            int power = 1 << bit;
            values.addAll(List.of(power, power - 1, power + 1, -power, ~power));
        }
        new Random(1).ints(94).forEach(values::add);
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    private static int[][] fresh(int[] values, int count) {
        int[][] buffers = new int[count][values.length];
        buffers[count - 1] = values.clone();
        return buffers;
    }
}
