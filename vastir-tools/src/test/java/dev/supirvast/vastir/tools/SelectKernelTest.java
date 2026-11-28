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
 * {@link Expr.Select} on CPU and GPU, compared: a scalar select on a value read from memory, so the invocations
 * choose differently, and a vector select under a scalar condition (the SPIR-V 1.4 form).
 *
 * <pre>
 *   s = in[i] > 5 ? in[i] * 2 : in[i] + 100
 *   v = i < 4 ? ivec2(i, 1) : ivec2(2, i)
 *   out[i] = s + 1000 * v.x + 10000 * v.y
 * </pre>
 */
class SelectKernelTest {

    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer IN = new Buffer("in", 1);
    private static final int[] INPUT = {3, 9, 0, 6, 5, 12, 7, 1};

    private static Expr i(long v) {
        return new Expr.ConstInt(Type.int32(), v);
    }

    private static Expr bin(BinaryOp op, Expr a, Expr b) {
        return new Expr.Binary(op, a, b);
    }

    private static Function selectKernel() {
        Type.Vector ivec2 = new Type.Vector(Type.int32(), 2);
        Expr gid = new Expr.InvocationId();
        Expr x = new Expr.BufferLoad(IN, gid);
        Expr s = new Expr.Select(bin(BinaryOp.GREATER_THAN, x, i(5)),
                bin(BinaryOp.MUL, x, i(2)), bin(BinaryOp.ADD, x, i(100)));
        Expr v = new Expr.Select(bin(BinaryOp.LESS_THAN, gid, i(4)),
                new Expr.VectorConstruct(ivec2, List.of(gid, i(1))),
                new Expr.VectorConstruct(ivec2, List.of(i(2), gid)));
        Expr out = bin(BinaryOp.ADD, s, bin(BinaryOp.ADD,
                bin(BinaryOp.MUL, i(1000), new Expr.VectorExtract(v, 0)),
                bin(BinaryOp.MUL, i(10000), new Expr.VectorExtract(v, 1))));
        Region body = Region.of(new Statement.BufferStore(OUT, gid, out), new Statement.ReturnVoid());
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), body);
    }

    private static int[] expected() {
        int n = INPUT.length;
        int[] expected = new int[n];
        for (int i = 0; i < n; i++) {
            int x = INPUT[i];
            int s = x > 5 ? x * 2 : x + 100;
            int vx = i < 4 ? i : 2;
            int vy = i < 4 ? 1 : i;
            expected[i] = s + 1000 * vx + 10000 * vy;
        }
        return expected;
    }

    @Test
    void selectAgreesOnCpuAndGpu() {
        int n = INPUT.length;
        Function kernel = selectKernel();
        byte[] spirv = new CoreToSpirv()
                .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1)))
                .toByteArray();

        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected the select kernel:\n" + validation.output());
            String disassembly = tools.disassemble(spirv);
            assertTrue(disassembly.contains("OpSelect"), disassembly);
            assertTrue(!disassembly.contains("OpBranchConditional"), () -> "a select is not a branch:\n" + disassembly);
        }

        CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, List.of(OUT, IN));
        int[] cpuOut = new int[n];
        for (int i = 0; i < n; i++) {
            cpu.call(i, new int[][] {cpuOut, INPUT.clone()});
        }
        assertArrayEquals(expected(), cpuOut, "CPU select kernel");

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[] gpuOut = vulkan.executeKernel(spirv, "main", new int[][] {new int[n], INPUT.clone()}, n)[0];

        assertArrayEquals(expected(), gpuOut, "GPU select kernel");
        assertArrayEquals(cpuOut, gpuOut, "CPU and GPU must agree");
    }
}
