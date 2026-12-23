package dev.supirvast.lang.testing;

import dev.supirvast.lang.Lang;
import dev.supirvast.lang.Unit;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** The language's own tests in the language, and that a test there can fail. */
class LanguageTest {

    private static final Type F32 = Type.float32();

    private static final Function HALVED = new Function("halved", new Type.FunctionType(F32, List.of(F32)),
            Region.of(new Statement.Return(Body.mul(new Expr.Param(0, F32), Body.f(0.5)))));

    @TestFactory
    Stream<DynamicTest> theLanguageDoesWhatItSays() {
        return LangTests.of(Lang.load(LanguageTest.class, "language.svl", HALVED));
    }

    private static String failure(String text) {
        Unit unit = Lang.check("failing.svl", text).link();
        return assertThrows(AssertionError.class, () -> LangTests.run(unit.tests().getFirst())).getMessage();
    }

    @Test
    void aFailureSaysWhereAndWithWhat() {
        String said = failure("""
                test "wrong" for x in 0.0..1.0, n in 3..4 {
                    assert x >= 0;
                    assert x * 0 == 2;
                }""");
        assertTrue(said.startsWith("failing.svl:3:5: this does not hold on the CPU: 0.0 against 2.0, in 1000 of 1000 "
                + "samples, one with x = 0."), said);
        assertTrue(said.contains("n = 3\n        assert x * 0 == 2;\n        ^^^^^^^^^^^^^^^^^^"), said);
    }

    /** Sine is worked out in doubles on the CPU, and is not exact on a GPU: asked to agree to the bit, it cannot. */
    @Test
    void aDisagreementIsAFailure() {
        if (!LangTests.GPU) {
            return;
        }
        String said = failure("test \"apart\" for x in 0.0..1000.0 { agree vec2(1, sin(x)) within 0; }");
        assertTrue(said.contains("the CPU and the GPU do not agree within 0.0: .y is"), said);
    }

    @Test
    void theSamplesRepeat() {
        String text = "test \"same\" for x in 0.0..1.0 { assert x > 2; }";
        assertEquals(failure(text), failure(text));
    }
}
