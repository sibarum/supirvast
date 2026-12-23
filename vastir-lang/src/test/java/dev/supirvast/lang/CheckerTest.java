package dev.supirvast.lang;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** What the checker refuses, where it says the mistake is, and that it finds all of them. */
class CheckerTest {

    private static List<LangException.Diagnostic> mistakes(String text) {
        return assertThrows(LangException.class, () -> Lang.check("t.svl", text)).diagnostics();
    }

    /** Each a function's body of one line, with v: vec3, x: f32, n: i32, a: [f32; 4] and a var u: vec3. */
    @ParameterizedTest
    @CsvSource(delimiter = '|', quoteCharacter = '`', value = {
            "return x + n;            | 8  | these are f32 and i32, which do not go together",
            "return x + 1.0 * v;      | 8  | what f returns is f32, and this is vec3",
            "return v.xw.x;           | 8  | vec3 has no .xw",
            "return length(x);        | 8  | length is of vectors, not f32",
            "return lenght(v);        | 8  | there is no function 'lenght'; did you mean 'length'?",
            "return y;                | 8  | there is no 'y' here",
            "return a[4];             | 10 | 4 is outside an array of 4",
            "return a[-1];            | 10 | -1 is outside an array of 4",
            "return a[x];             | 10 | an element is chosen by a whole number, not f32",
            "return max(x, n);        | 15 | an argument of max here is f32, and this is i32: say f32(...)",
            "return n;                | 8  | what f returns is f32, and this is i32: say f32(...) if it is meant",
            "return f32(n / 0);       | 12 | this divides by zero",
            "return f(v, x, n);       | 8  | f takes 4 arguments, not 3",
            "return if x > 0 { 1.0 } else { n }; | 8 | the two sides of an if are f32 and i32",
            "return x < 1 < 2;        | 14 | comparisons do not chain",
            "return Hit(d: 1);        | 8  | Hit also needs n",
            "return Hit(1, 2).d;      | 12 | a struct is made with its members named",
            "return Hit(d: 1, n: 1.5).d; | 21 | Hit's n is i32, and this is f32",
            "return Hit(d: 1, n: 1).e; | 8  | Hit has no member e, only d, n",
            "x = 1; return x;         | 1  | x does not change: only a var can be assigned to",
            "u.xx = v.xy; return x;   | 1  | .xx would assign a lane twice",
            "u = x; return x;         | 5  | what is assigned to is vec3, and this is f32",
            "if n { } return x;       | 4  | an if asks a bool, not i32",
            "break; return x;         | 1  | break is for inside a loop",
            "return x; return x;      | 11 | nothing can reach this",
            "assert x > 0; return x;  | 1  | assert is for tests",
            "let x = 2; return x;     | 1  | there is already a 'x' here",
            "let i: i32 = 3000000000; return x; | 14 | this does not fit an i32",
            "let i: u32 = -1; return x; | 14 | a u32 is not negative",
            "return x $ 2;            | 10 | '$' means nothing here",
            "return x + ;             | 12 | a value is wanted here, not ';'",
            "while x > 0 { return x; } | 0 | f can come to its end without returning f32",
            "if x > 0 { return x; } else if x < 0 { return 1; } | 0 | f can come to its end"})
    void refuses(String line, int column, String message) {
        String text = "struct Hit { d: f32, n: i32 }\n"
                + "fn f(v: vec3, x: f32, n: i32, a: [f32; 4]) -> f32 { var u = v;\n" + line + "\n}";
        LangException.Diagnostic first = mistakes(text).getFirst();
        assertTrue(first.message().contains(message), first::toString);
        if (column > 0) {
            assertEquals("3:" + column, first.at().line() + ":" + first.at().column(), first::toString);
        }
        assertEquals(1, mistakes(text).size(), () -> "one mistake is one message: " + mistakes(text));
    }

    @Test
    void allOfThemAtOnceEachWithItsLine() {
        LangException e = assertThrows(LangException.class, () -> Lang.check("t.svl", """
                fn f(x: f32) -> f32 {
                    let a = x + true;
                    let b = a * 2;
                    return b.z;
                }
                fn g(x: ve3) -> f32 { return 1; }
                """));
        // b is made of a, which is already wrong: said once, not three times.
        assertEquals("""
                t.svl:2:13: these are f32 and bool, which do not go together
                        let a = x + true;
                                ^^^^^^^^
                t.svl:6:9: there is no type 've3'; did you mean 'vec3'?
                    fn g(x: ve3) -> f32 { return 1; }
                            ^^^""", e.getMessage());
    }

    /** Whatever is done later with a name whose declaration was wrong, the declaration is the mistake. */
    @ParameterizedTest
    @ValueSource(strings = {"q = x;", "q += 1;", "q.x = 1;", "q[0] = 1;", "let r = q + 1; let s = r.x;", "if q > 0 { return 1; }",
            "while q { break; }", "for i in 0..q { let y = i + 1; }", "return q;", "let q = 1;", "var y = x; y = q;",
            "let y = [q, x]; let w = y[0];", "let y = sin(q);", "let y: f32 = q;"})
    void oneMistakeIsReportedOnce(String later) {
        for (String broken : List.of("x + true", "nope", "abs(vec3(x)) - true")) {
            List<LangException.Diagnostic> all =
                    mistakes("fn f(x: f32) -> f32 {\nvar q = " + broken + ";\n" + later + "\nreturn x;\n}");
            assertEquals(2, all.getFirst().at().line(), all::toString);
            assertTrue(all.stream().allMatch(d -> d.at().line() == 2 || !d.message().contains("q")
                    || later.startsWith("let q")), all::toString);
        }
        assertEquals(1, mistakes("fn f(x: f32) -> f32 { let q: vec9 = x; return q; }").size());
        assertEquals(2, mistakes("fn f(x: f32) -> f32 { for i in 0..x { let y = z; } return x; }").size());
    }

    @Test
    void whatAFileMayNotDeclare() {
        assertTrue(mistakes("fn a(x: f32) -> f32 { return b(x); } fn b(x: f32) -> f32 { return a(x); }")
                .getFirst().message().contains("a shader cannot recurse"));
        assertTrue(mistakes("struct A { b: B } struct B { a: [A; 2] }").getFirst().message()
                .contains("holds itself"));
        assertTrue(mistakes("const A = B + 1; const B = A + 1;").getFirst().message().contains("is made of itself"));
        assertTrue(mistakes("fn sin(x: f32) -> f32 { return x; }").getFirst().message()
                .contains("is a function the language has"));
        assertTrue(mistakes("const A = 1; fn A(x: f32) -> f32 { return x; }").getFirst().message()
                .contains("is already something here"));
        assertTrue(mistakes("/* never").getFirst().message().contains("never closed"));
    }

    @Test
    void whatIsMissingOrWrongAtTheLinkIsNamed() {
        Program program = Lang.check("t.svl", "extern fn g(x: f32) -> vec3; const MOST = 24;\n"
                + "struct Hit { d: f32 } fn f(x: f32) -> f32 { return g(x).x; }");
        assertEquals("t.svl:1:1: nothing was given for extern g",
                assertThrows(IllegalArgumentException.class, program::link).getMessage());
        var wrong = Lang.check("u.svl", "fn g(x: f32) -> vec2 { return vec2(x); }").link().function("g");
        assertEquals("t.svl:1:1: extern g is (f32) -> vec3, and the one given is (f32) -> vec2",
                assertThrows(IllegalArgumentException.class, () -> program.link(wrong)).getMessage());
        assertEquals(24, program.constant("MOST"));
        assertEquals("d", program.struct("Hit").members().getFirst().name());
    }

    /** What a module has to hold to call one function: that and what it reaches, no more. */
    @Test
    void aFunctionComesWithWhatItCalls() {
        Unit unit = Lang.check("t.svl", """
                fn top(x: f32) -> f32 { return middle(x) + 1; }
                fn middle(x: f32) -> f32 { return low(x) + low(2); }
                fn low(x: f32) -> f32 { return x; }
                fn other(x: f32) -> f32 { return x; }
                """).link();
        assertEquals(List.of("low", "middle", "top"),
                unit.with("top").stream().map(f -> f.name()).toList());
        assertEquals(4, unit.functions().size());
    }

    @Test
    void theBuildFindsAMistakeInAnyFile(@TempDir Path classes) throws IOException {
        Files.createDirectories(classes.resolve("a/b"));
        Files.writeString(classes.resolve("a/b/good.svl"), "fn f(x: f32) -> f32 { return x; }");
        assertEquals(1, LangBuild.check(classes));
        Files.writeString(classes.resolve("a/bad.svl"), "fn f(x: f32) -> f32 { return z; }");
        assertTrue(assertThrows(LangException.class, () -> LangBuild.check(classes)).getMessage()
                .startsWith("a/bad.svl:1:30: there is no 'z' here"));
    }
}
