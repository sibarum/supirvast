package dev.supirvast.vastir.tools;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.opt.BranchFusion;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static dev.supirvast.vastir.build.Body.I32;
import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.element;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.mod;
import static dev.supirvast.vastir.build.Body.mul;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Structs and fixed arrays as values: locals of either, written a part at a time along a path whose array steps are
 * computed at run time, copied, passed to and returned from functions. The CPU and GPU agree, and a copy keeps what
 * it had when the variable it came from is written afterwards.
 */
class StructArrayTest {

    private static final Buffer OUT = new Buffer("out", 0);
    private static final int N = 64;

    private static final Type.Array HIST = new Type.Array(I32, 4);
    private static final Type.Struct CELL = new Type.Struct("Cell",
            List.of(new Type.Struct.Member("id", I32), new Type.Struct.Member("hist", HIST)));
    private static final Type.Array TRIO = new Type.Array(I32, 3);
    private static final Type.Array PAIR = new Type.Array(CELL, 2);

    /** What {@link #kernel} stores at {@code out[g]}. */
    private static int expected(int g) {
        int copied = 2 * g + 2;          // copy.hist[2], taken before c.hist[2] = 999
        int written = 999;               // c.hist[2]
        int trio = 1 + 2 + 3 + 10;       // one element of {1, 2, 3} raised by 10
        int id = g;                      // c.id
        int last = 3 * g + 3;            // c.hist[3], by Extract of a whole value
        int pair = g % 2 == 1 ? 1000 * g : 0; // pair[1].id, written only by odd invocations
        return copied + written + trio + id + last + pair;
    }

    private static Function kernel() {
        Body b = new Body();
        LocalVar gid = b.let("gid", new Expr.InvocationId());
        LocalVar c = b.let("c", new Expr.Zero(CELL));
        b.setElement(c, List.of(i(0)), v(gid));
        LocalVar k = b.let("k", i(0));
        b.loop(lt(v(k), i(4)), body -> {
            body.setElement(c, List.of(i(1), v(k)), add(mul(v(gid), v(k)), v(k)));
            body.set(k, add(v(k), i(1)));
        });
        LocalVar copy = b.let("copy", v(c));
        b.setElement(c, List.of(i(1), i(2)), i(999));

        LocalVar trio = b.let("trio", new Expr.Composite(TRIO, List.of(i(1), i(2), i(3))));
        Expr which = mod(v(gid), i(3));
        b.setElement(trio, List.of(which), add(element(trio, which), i(10)));

        LocalVar pair = b.let("pair", new Expr.Zero(PAIR));
        b.when(Body.eq(mod(v(gid), i(2)), i(1)),
                then -> then.setElement(pair, List.of(mod(v(gid), i(2)), i(0)), mul(v(gid), i(1000))));

        Expr sum = add(element(copy, i(1), i(2)), element(c, i(1), i(2)));
        sum = add(sum, add(add(element(trio, i(0)), element(trio, i(1))), element(trio, i(2))));
        sum = add(sum, element(c, i(0)));
        sum = add(sum, new Expr.Extract(new Expr.Extract(v(c), 1), 3));
        sum = add(sum, element(pair, i(1), i(0)));
        b.store(OUT, v(gid), sum);
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
    }

    private static byte[] spirv(Function kernel) {
        return new CoreToSpirv().lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 32, 1, 1)))
                .toByteArray();
    }

    private static int[] cpu(Function kernel) {
        CallTarget target = new CoreToTruffle().lowerKernel(kernel, List.of(OUT));
        int[][] buffers = {new int[N]};
        for (int g = 0; g < N; g++) {
            target.call(g, buffers);
        }
        return buffers[0];
    }

    @Test
    void spirvValidatesAndNamesTheStruct() {
        NativeTools tools = new NativeTools();
        assumeTrue(tools.isAvailable(), "native SPIR-V tools not bundled");
        byte[] spirv = spirv(kernel());
        NativeTools.ValidationResult validation = tools.validate(spirv);
        assertTrue(validation.valid(), () -> "spirv-val rejected structs and arrays:\n" + validation.output());
        String disassembly = tools.disassemble(spirv);
        for (String expected : List.of("OpTypeStruct", "OpTypeArray", "OpName %Cell \"Cell\"",
                "OpMemberName %Cell 1 \"hist\"", "OpConstantNull", "OpAccessChain", "OpCompositeConstruct")) {
            assertTrue(disassembly.contains(expected), () -> "no " + expected + " in\n" + disassembly);
        }
        assertTrue(!tools.crossCompile(spirv, NativeTools.ShaderLanguage.GLSL).isBlank());
    }

    @Test
    void theCpuAndGpuAgree() {
        int[] cpu = cpu(kernel());
        for (int g = 0; g < N; g++) {
            assertEquals(expected(g), cpu[g], "CPU out[" + g + "]");
        }
        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[] gpu = vulkan.executeKernel(spirv(kernel()), "main", new int[][] {new int[N]}, N / 32)[0];
        assertArrayEquals(cpu, gpu, "CPU and GPU");
    }

    @Test
    void branchFusionKeepsWhatItComputes() {
        Function fused = BranchFusion.apply(kernel());
        assertArrayEquals(cpu(kernel()), cpu(fused), "CPU, fused against not");
        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[] gpu = vulkan.executeKernel(spirv(fused), "main", new int[][] {new int[N]}, N / 32)[0];
        assertArrayEquals(cpu(kernel()), gpu, "fused, on the GPU");
    }

    @Test
    void theCpuRefusesAnIndexPastTheEnd() {
        // On the GPU such a read is undefined; the CPU, which is where one debugs, says so instead.
        Body b = new Body();
        LocalVar gid = b.let("gid", new Expr.InvocationId());
        LocalVar trio = b.let("trio", new Expr.Zero(TRIO));
        b.store(OUT, v(gid), element(trio, v(gid)));
        Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
        IndexOutOfBoundsException e = assertThrows(IndexOutOfBoundsException.class, () -> cpu(kernel));
        assertTrue(e.getMessage().contains("index 3"), e.getMessage());
    }

    @Test
    void aStructGoesIntoAndComesOutOfAFunction() {
        // make(x) = Cell{x, {x, x+1, x+2, x+3}}; total(c) = c.id + c.hist[3]; total(make(7)) = 7 + 10
        Expr x = new Expr.Param(0, I32);
        Function make = new Function("make", new Type.FunctionType(CELL, List.of(I32)), Region.of(
                new Statement.Return(new Expr.Composite(CELL, List.of(x,
                        new Expr.Composite(HIST, List.of(x, add(x, i(1)), add(x, i(2)), add(x, i(3)))))))));
        Expr cell = new Expr.Param(0, CELL);
        Function total = new Function("total", new Type.FunctionType(I32, List.of(CELL)), Region.of(
                new Statement.Return(add(new Expr.Extract(cell, 0),
                        new Expr.Extract(new Expr.Extract(cell, 1), 3)))));
        Expr call = new Expr.Call(total, List.of(new Expr.Call(make, List.of(i(7)))));

        Function compute = new Function("compute", new Type.FunctionType(I32, List.of()),
                Region.of(new Statement.Return(call)));
        int cpu = (Integer) new CoreToTruffle().lowerModule(List.of(make, total, compute), compute).call();
        assertEquals(17, cpu, "CPU");

        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()),
                Region.of(new Statement.StoreResult(call), new Statement.ReturnVoid()));
        byte[] spirv = new CoreToSpirv().lower(new CoreModule().addFunction(make).addFunction(total)
                .addEntryPoint(EntryPoint.compute(main, 1, 1, 1))).toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirv);
            assertTrue(validation.valid(), () -> "spirv-val rejected struct calls:\n" + validation.output());
        }
        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        assertEquals(cpu, vulkan.execute(spirv, "main"), "CPU and GPU");
    }
}
