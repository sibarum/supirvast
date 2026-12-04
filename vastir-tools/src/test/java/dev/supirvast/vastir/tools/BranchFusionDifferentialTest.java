package dev.supirvast.vastir.tools;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.core.BinaryOp;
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@link BranchFusion} changes how a kernel runs and never what it computes: each kernel here runs as written and
 * fused, on the CPU and on the GPU, and all four must leave the same buffers behind. The input makes neighbouring
 * invocations disagree about every branch, so a fused kernel's selects choose both ways inside one subgroup.
 */
class BranchFusionDifferentialTest {

    private static final Type.Int I32 = Type.int32();
    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer IN = new Buffer("in", 1);
    private static final List<Buffer> BUFFERS = List.of(OUT, IN);
    private static final Expr GID = new Expr.InvocationId();
    private static final int N = 64;
    private static final int WORKGROUP = 32;

    private static int[] input() {
        int[] in = new int[N];
        for (int i = 0; i < N; i++) {
            in[i] = (i * 37 + 11) % 23 - 4;   // mixed signs, zeros, no pattern a lane-parity guess would follow
        }
        return in;
    }

    private static Expr i(long v) {
        return new Expr.ConstInt(I32, v);
    }

    private static Expr bin(BinaryOp op, Expr a, Expr b) {
        return new Expr.Binary(op, a, b);
    }

    private static Expr read(LocalVar v) {
        return new Expr.Read(v);
    }

    private static Function kernel(Statement... body) {
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(body));
    }

    /** Both sides declare their own variable from different operands, then store through it. */
    private static Function declarationsThatBecomeOne() {
        LocalVar x = new LocalVar("x", I32);
        LocalVar y = new LocalVar("y", I32);
        LocalVar a = new LocalVar("a", I32);
        LocalVar b = new LocalVar("b", I32);
        return kernel(
                new Statement.DeclareVar(x, new Expr.BufferLoad(IN, GID)),
                new Statement.DeclareVar(y, bin(BinaryOp.ADD, GID, i(3))),
                new Statement.If(bin(BinaryOp.GREATER_THAN, read(x), i(5)),
                        Region.of(new Statement.DeclareVar(a, bin(BinaryOp.MUL, read(x), i(2))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.SUB, read(a), new Expr.BufferLoad(IN,
                                        bin(BinaryOp.MOD, bin(BinaryOp.ADD, GID, i(1)), i(N)))))),
                        Region.of(new Statement.DeclareVar(b, bin(BinaryOp.MUL, read(y), i(2))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.SUB, read(b), new Expr.BufferLoad(IN,
                                        bin(BinaryOp.MOD, bin(BinaryOp.ADD, GID, i(5)), i(N))))))),
                new Statement.ReturnVoid());
    }

    /**
     * A division both sides make, at operands each side chose (so it runs only with the divisor its side had),
     * around statements only one side has: a write to the input, an update of a variable declared before.
     *
     * <p>The remainder is taken of {@code t + 100}, never negative: Vulkan leaves {@code OpSRem} undefined for a
     * negative operand, and a GPU may answer as if the bits were unsigned where the CPU answers by sign.
     */
    private static Function divisionsAndStragglers() {
        LocalVar t = new LocalVar("t", I32);
        return kernel(
                new Statement.DeclareVar(t, new Expr.BufferLoad(IN, GID)),
                new Statement.If(bin(BinaryOp.EQUAL, bin(BinaryOp.MOD, bin(BinaryOp.ADD, read(t), i(100)), i(3)),
                        i(0)),
                        Region.of(new Statement.Assign(t, bin(BinaryOp.ADD, read(t), i(7))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.DIV, i(1000),
                                        bin(BinaryOp.ADD, bin(BinaryOp.MUL, read(t), read(t)), i(1))))),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.DIV, i(1000),
                                        bin(BinaryOp.ADD, GID, i(1)))),
                                new Statement.BufferStore(IN, GID, i(0)))),
                new Statement.ReturnVoid());
    }

    /** A divergent branch inside a loop, with a vector on each side and a nested branch on one. */
    private static Function aBranchInALoop() {
        Type.Vector ivec2 = new Type.Vector(I32, 2);
        LocalVar k = new LocalVar("k", I32);
        LocalVar acc = new LocalVar("acc", I32);
        LocalVar v = new LocalVar("v", ivec2);
        LocalVar w = new LocalVar("w", ivec2);
        Expr x = new Expr.BufferLoad(IN, GID);
        return kernel(
                new Statement.DeclareVar(k, i(0)),
                new Statement.DeclareVar(acc, i(0)),
                new Statement.While(bin(BinaryOp.LESS_THAN, read(k), i(4)), Region.of(
                        new Statement.If(bin(BinaryOp.LESS_THAN, bin(BinaryOp.ADD, x, read(k)), i(6)),
                                Region.of(
                                        new Statement.DeclareVar(v, new Expr.VectorConstruct(ivec2,
                                                List.of(read(k), i(1)))),
                                        new Statement.If(bin(BinaryOp.LESS_THAN, x, i(0)),
                                                Region.of(new Statement.Assign(acc,
                                                        bin(BinaryOp.SUB, read(acc), i(100)))),
                                                Region.of()),
                                        new Statement.Assign(acc, bin(BinaryOp.ADD, read(acc), bin(BinaryOp.MUL,
                                                new Expr.VectorExtract(read(v), 0),
                                                new Expr.VectorExtract(read(v), 1))))),
                                Region.of(
                                        new Statement.DeclareVar(w, new Expr.VectorConstruct(ivec2,
                                                List.of(i(2), read(k)))),
                                        new Statement.Assign(acc, bin(BinaryOp.ADD, read(acc), bin(BinaryOp.MUL,
                                                new Expr.VectorExtract(read(w), 0),
                                                new Expr.VectorExtract(read(w), 1)))))),
                        new Statement.Assign(k, bin(BinaryOp.ADD, read(k), i(1))))),
                new Statement.BufferStore(OUT, GID, read(acc)),
                new Statement.ReturnVoid());
    }

    @Test
    void declarationsThatBecomeOneComputeTheSame() {
        agree(declarationsThatBecomeOne());
    }

    @Test
    void divisionsAndStragglersComputeTheSame() {
        agree(divisionsAndStragglers());
    }

    @Test
    void aBranchInALoopComputesTheSame() {
        agree(aBranchInALoop());
    }

    private static void agree(Function original) {
        Function fused = BranchFusion.apply(original);
        assertNotEquals(original, fused, "the kernel should have a branch to fuse");

        int[][] cpuOriginal = cpu(original);
        int[][] cpuFused = cpu(fused);
        assertArrayEquals(cpuOriginal[0], cpuFused[0], "fused on the CPU: out");
        assertArrayEquals(cpuOriginal[1], cpuFused[1], "fused on the CPU: in");

        byte[] spirvOriginal = spirv(original);
        byte[] spirvFused = spirv(fused);
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult validation = tools.validate(spirvFused);
            assertTrue(validation.valid(), () -> "spirv-val rejected the fused kernel:\n" + validation.output());
        }

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int groups = N / WORKGROUP;
        int[][] gpuOriginal = vulkan.executeKernel(spirvOriginal, "main", new int[][] {new int[N], input()}, groups);
        int[][] gpuFused = vulkan.executeKernel(spirvFused, "main", new int[][] {new int[N], input()}, groups);
        for (int b = 0; b < 2; b++) {
            String name = BUFFERS.get(b).name();
            assertArrayEquals(cpuOriginal[b], gpuOriginal[b], "as written, CPU and GPU: " + name);
            assertArrayEquals(cpuOriginal[b], gpuFused[b], "fused on the GPU: " + name);
        }
    }

    private static int[][] cpu(Function kernel) {
        CallTarget target = new CoreToTruffle().lowerKernel(kernel, BUFFERS);
        int[][] buffers = {new int[N], input()};
        for (int i = 0; i < N; i++) {
            target.call(i, buffers);
        }
        return buffers;
    }

    private static byte[] spirv(Function kernel) {
        return new CoreToSpirv().lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, WORKGROUP, 1, 1)))
                .toByteArray();
    }
}
