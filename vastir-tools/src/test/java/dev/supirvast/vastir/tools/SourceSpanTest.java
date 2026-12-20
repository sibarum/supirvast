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
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A kernel whose statements carry spans: its SPIR-V, with the source and a line per statement, is valid, and runs
 * as the same kernel without spans does, on both backends. Spans are where code came from and never change what it
 * computes.
 */
class SourceSpanTest {

    private static final Buffer OUT = new Buffer("out", 0);
    private static final List<Buffer> BUFFERS = List.of(OUT);
    private static final int N = 64;

    private static final String TEXT = """
            gid = invocation_id
            sum = 0
            k = 0
            while k < gid {
                sum = sum + k
                if k < 3 { sum = sum + 100 }
                k = k + 1
            }
            out[gid] = sum
            """;

    /** {@code out[gid] = sum of k for k < gid, plus 100 for each k < 3}; spanned into {@code file} if it is given. */
    private static Function kernel(SourceFile file) {
        Body b = new Body();
        LocalVar gid = b.at(span(file, 1)).let("gid", new Expr.InvocationId());
        LocalVar sum = b.at(span(file, 2)).let("sum", i(0));
        LocalVar k = b.at(span(file, 3)).let("k", i(0));
        b.at(span(file, 4)).loop(lt(v(k), v(gid)), body -> {
            body.at(span(file, 5)).set(sum, add(v(sum), v(k)));
            body.at(span(file, 6)).when(lt(v(k), i(3)), then -> then.set(sum, add(v(sum), i(100))));
            body.at(span(file, 7)).set(k, add(v(k), i(1)));
        });
        b.at(span(file, 9)).store(OUT, v(gid), v(sum));
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
    }

    private static SourceSpan span(SourceFile file, int line) {
        return file == null ? null : file.span(line, 1, line, 2);
    }

    private static byte[] spirv(Function kernel) {
        return new CoreToSpirv().lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 32, 1, 1)))
                .toByteArray();
    }

    private static int[] cpu(Function kernel) {
        CallTarget target = new CoreToTruffle().lowerKernel(kernel, BUFFERS);
        int[][] buffers = {new int[N]};
        for (int i = 0; i < N; i++) {
            target.call(i, buffers);
        }
        return buffers[0];
    }

    @Test
    void spannedSpirvValidatesAndCarriesItsSource() {
        NativeTools tools = new NativeTools();
        assumeTrue(tools.isAvailable(), "native SPIR-V tools not bundled");
        byte[] spirv = spirv(kernel(new SourceFile("sum.vast", TEXT)));

        NativeTools.ValidationResult validation = tools.validate(spirv);
        assertTrue(validation.valid(), () -> "spirv-val rejected a spanned kernel:\n" + validation.output());
        String disassembly = tools.disassemble(spirv);
        assertTrue(disassembly.contains("OpString \"sum.vast\""), disassembly);
        assertTrue(disassembly.contains("OpSource Unknown 0"), disassembly);
        assertTrue(disassembly.contains("while k < gid"), disassembly);
        assertTrue(disassembly.matches("(?s).*OpLine %\\S+ 9 1\\b.*"), disassembly);
        assertFalse(tools.crossCompile(spirv, NativeTools.ShaderLanguage.GLSL).isBlank());
    }

    @Test
    void aSourceInSeveralPiecesValidates() {
        NativeTools tools = new NativeTools();
        assumeTrue(tools.isAvailable(), "native SPIR-V tools not bundled");
        byte[] spirv = spirv(kernel(new SourceFile("long.vast", TEXT + "// " + "é".repeat(250_000) + "\n")));
        NativeTools.ValidationResult validation = tools.validate(spirv);
        assertTrue(validation.valid(), () -> "spirv-val rejected a source in pieces:\n" + validation.output());
        assertTrue(tools.disassemble(spirv).contains("OpSourceContinued"));
    }

    @Test
    void spansChangeNothingThatRuns() {
        Function spanned = kernel(new SourceFile("sum.vast", TEXT));
        Function bare = kernel(null);
        int[] cpu = cpu(bare);
        assertArrayEquals(cpu, cpu(spanned), "CPU, spanned against bare");
        assertTrue(cpu[5] == (0 + 1 + 2 + 3 + 4) + 300, () -> "out[5] = " + cpu[5]);

        VulkanCompute vulkan = new VulkanCompute();
        assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
        int[] gpuBare = vulkan.executeKernel(spirv(bare), "main", new int[][] {new int[N]}, N / 32)[0];
        int[] gpuSpanned = vulkan.executeKernel(spirv(spanned), "main", new int[][] {new int[N]}, N / 32)[0];
        assertArrayEquals(cpu, gpuBare, "CPU and GPU, bare");
        assertArrayEquals(cpu, gpuSpanned, "CPU and GPU, spanned");
    }
}
