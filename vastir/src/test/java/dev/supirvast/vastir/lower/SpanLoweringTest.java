package dev.supirvast.vastir.lower;

import dev.supirvast.vastir.binary.Instruction;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.spirv.Op;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Spans lowered to SPIR-V: the file once in the debug section, and a line before each statement's code. */
class SpanLoweringTest {

    static final Buffer OUT = new Buffer("out", 0, Type.int32());

    /**
     * {@code out[gid] = sum of 0..gid-1}, each statement on its own line of {@code file}, and one statement, the
     * last store, with no span.
     */
    static CoreModule loopKernel(SourceFile file) {
        Body b = new Body();
        LocalVar gid = b.at(file.span(1, 1, 1, 20)).let("gid", new Expr.InvocationId());
        LocalVar sum = b.at(file.span(2, 1, 2, 12)).let("sum", i(0));
        LocalVar k = b.at(file.span(3, 1, 3, 10)).let("k", i(0));
        b.at(file.span(4, 1, 7, 2)).loop(lt(v(k), v(gid)), body -> {
            body.at(file.span(5, 5, 5, 20)).set(sum, add(v(sum), v(k)));
            body.at(file.span(6, 5, 6, 16)).set(k, add(v(k), i(1)));
        });
        b.at(file.span(8, 1, 8, 20)).store(OUT, v(gid), v(sum));
        b.at(null).store(OUT, i(0), v(sum));
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
        return new CoreModule().addEntryPoint(EntryPoint.compute(main, 64, 1, 1));
    }

    static final String TEXT = """
            gid = invocation_id
            sum = 0
            k = 0
            while k < gid {
                sum = sum + k
                k = k + 1
            }
            out[gid] = sum
            """;

    private static List<Instruction> lower(CoreModule module) {
        return new CoreToSpirv().lower(module).instructions();
    }

    private static long count(List<Instruction> instructions, Op op) {
        return instructions.stream().filter(i -> i.op() == op).count();
    }

    private static int first(List<Instruction> instructions, Op op) {
        for (int i = 0; i < instructions.size(); i++) {
            if (instructions.get(i).op() == op) {
                return i;
            }
        }
        return -1;
    }

    @Test
    void eachStatementIsPrecededByItsLineAndTheFileIsDeclaredOnce() {
        List<Instruction> instructions = lower(loopKernel(new SourceFile("sum.vast", TEXT)));

        assertEquals(1, count(instructions, Op.OpString));
        assertEquals(1, count(instructions, Op.OpSource));
        assertEquals(0, count(instructions, Op.OpSourceContinued));
        // Seven spanned statements, plus the loop's line again where its condition is computed.
        assertEquals(8, count(instructions, Op.OpLine));
        // The unspanned store, after a spanned one: its code is on no line.
        assertEquals(1, count(instructions, Op.OpNoLine));
    }

    @Test
    void theDebugSectionSitsBetweenExecutionModesAndAnnotations() {
        List<Instruction> instructions = lower(loopKernel(new SourceFile("sum.vast", TEXT)));
        int mode = first(instructions, Op.OpExecutionMode);
        int string = first(instructions, Op.OpString);
        int source = first(instructions, Op.OpSource);
        int decorate = first(instructions, Op.OpDecorate);
        assertTrue(mode < string && string < source && source < decorate,
                () -> "mode " + mode + ", string " + string + ", source " + source + ", decorate " + decorate);
    }

    @Test
    void aModuleWithoutSpansHasNoLineInformation() {
        Body b = new Body();
        b.store(OUT, i(0), i(1));
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
        List<Instruction> instructions = lower(new CoreModule().addEntryPoint(EntryPoint.compute(main, 1, 1, 1)));
        assertEquals(0, count(instructions, Op.OpString));
        assertEquals(0, count(instructions, Op.OpSource));
        assertEquals(0, count(instructions, Op.OpLine));
        assertEquals(0, count(instructions, Op.OpNoLine));
    }

    /** A text too long for one instruction continues in {@code OpSourceContinued}, each piece under the limit. */
    @Test
    void aLongTextIsCarriedInPieces() {
        String text = TEXT + "// " + "é".repeat(250_000) + "\n";
        List<Instruction> instructions = lower(loopKernel(new SourceFile("long.vast", text)));
        assertEquals(1, count(instructions, Op.OpSource));
        assertEquals(2, count(instructions, Op.OpSourceContinued));
        for (Instruction instruction : instructions) {
            assertTrue(instruction.toWords().length <= 0xFFFF, () -> instruction.op() + " is too long");
        }
    }
}
