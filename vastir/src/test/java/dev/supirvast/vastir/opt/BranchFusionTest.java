package dev.supirvast.vastir.opt;

import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The shapes {@link BranchFusion} produces. Whether they compute what the originals did is
 * {@code BranchFusionDifferentialTest}'s question, on both backends.
 */
class BranchFusionTest {

    private static final Type.Int I32 = Type.int32();
    private static final Buffer OUT = new Buffer("out", 0, I32);
    private static final Buffer IN = new Buffer("in", 1, I32);
    private static final Expr GID = new Expr.InvocationId();

    private static Function kernel(Statement... body) {
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(body));
    }

    private static Expr i(long value) {
        return new Expr.ConstInt(I32, value);
    }

    private static Expr bin(BinaryOp op, Expr a, Expr b) {
        return new Expr.Binary(op, a, b);
    }

    private static Expr read(LocalVar v) {
        return new Expr.Read(v);
    }

    private static Expr divergent() {
        return bin(BinaryOp.LESS_THAN, GID, i(8));
    }

    private static List<Statement> body(Function f) {
        return f.body().statements();
    }

    private static long count(List<Statement> statements, Class<? extends Statement> kind) {
        long n = 0;
        for (Statement s : statements) {
            if (kind.isInstance(s)) {
                n++;
            }
            if (s instanceof Statement.If f) {
                n += count(f.thenRegion().statements(), kind) + count(f.elseRegion().statements(), kind);
            }
            if (s instanceof Statement.While w) {
                n += count(w.body().statements(), kind);
            }
        }
        return n;
    }

    /** The example in the class comment: two declarations become one, and nothing is left under the condition. */
    @Test
    void twoSidesThatDifferOnlyInOperandsBecomeOne() {
        LocalVar x = new LocalVar("x", I32);
        LocalVar y = new LocalVar("y", I32);
        LocalVar a = new LocalVar("a", I32);
        LocalVar b = new LocalVar("b", I32);
        Function fused = BranchFusion.apply(kernel(
                new Statement.DeclareVar(x, new Expr.BufferLoad(IN, GID)),
                new Statement.DeclareVar(y, bin(BinaryOp.ADD, GID, i(3))),
                new Statement.If(divergent(),
                        Region.of(new Statement.DeclareVar(a, bin(BinaryOp.MUL, read(x), i(2))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.ADD, read(a), i(1)))),
                        Region.of(new Statement.DeclareVar(b, bin(BinaryOp.MUL, read(y), i(2))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.ADD, read(b), i(1))))),
                new Statement.ReturnVoid()));

        List<Statement> body = body(fused);
        assertEquals(0, count(body, Statement.If.class), () -> "no branch should be left: " + body);
        Statement.DeclareVar condition = assertInstanceOf(Statement.DeclareVar.class, body.get(2));
        assertEquals(divergent(), condition.initializer());
        Statement.DeclareVar merged = assertInstanceOf(Statement.DeclareVar.class, body.get(3));
        assertSame(a, merged.variable());
        Expr select = new Expr.Select(read(condition.variable()), read(x), read(y));
        assertEquals(bin(BinaryOp.MUL, select, i(2)), merged.initializer());
        assertEquals(new Statement.BufferStore(OUT, GID, bin(BinaryOp.ADD, read(a), i(1))), body.get(4));
        assertEquals(new Statement.ReturnVoid(), body.get(5));
    }

    @Test
    void aBranchEveryInvocationTakesAlikeIsLeftAlone() {
        Function original = kernel(
                new Statement.If(bin(BinaryOp.LESS_THAN, new Expr.WorkgroupId(), i(2)),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, GID, i(3)))),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, GID, i(5))))),
                new Statement.ReturnVoid());
        assertSame(original, BranchFusion.apply(original));
    }

    /** What has no partner stays under the condition, in one branch, in its side's order. */
    @Test
    void theUnmatchedStayUnderOneBranch() {
        LocalVar t = new LocalVar("t", I32);
        Statement onlyThen = new Statement.Assign(t, bin(BinaryOp.ADD, read(t), i(7)));
        Statement onlyElse = new Statement.BufferStore(IN, GID, i(0));
        Function fused = BranchFusion.apply(kernel(
                new Statement.DeclareVar(t, i(0)),
                new Statement.If(divergent(),
                        Region.of(onlyThen,
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, read(t), i(3)))),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, GID, i(3))),
                                onlyElse)),
                new Statement.ReturnVoid()));

        List<Statement> body = body(fused);
        // t, the condition, the guard for what precedes the store, the store, the guard for what follows it.
        assertEquals(6, body.size(), body::toString);
        Statement.If before = assertInstanceOf(Statement.If.class, body.get(2));
        assertEquals(List.of(onlyThen), before.thenRegion().statements());
        assertEquals(List.of(), before.elseRegion().statements());
        assertInstanceOf(Statement.BufferStore.class, body.get(3));
        Statement.If after = assertInstanceOf(Statement.If.class, body.get(4));
        assertEquals(List.of(), after.thenRegion().statements());
        assertEquals(List.of(onlyElse), after.elseRegion().statements());
    }

    /** A load whose index is only meant for one side cannot be evaluated by both: no select holds one. */
    @Test
    void aLoadIsNeverPutInASelect() {
        Function original = kernel(
                new Statement.If(divergent(),
                        Region.of(new Statement.BufferStore(OUT, GID, new Expr.BufferLoad(IN, GID))),
                        Region.of(new Statement.BufferStore(OUT, GID, GID))),
                new Statement.ReturnVoid());
        assertSame(original, BranchFusion.apply(original));
    }

    /** But loads both sides make share the load, each invocation at its own index. */
    @Test
    void loadsOnBothSidesShareTheLoad() {
        Function fused = BranchFusion.apply(kernel(
                new Statement.If(divergent(),
                        Region.of(new Statement.BufferStore(OUT, GID, new Expr.BufferLoad(IN, GID))),
                        Region.of(new Statement.BufferStore(OUT, GID,
                                new Expr.BufferLoad(IN, bin(BinaryOp.ADD, GID, i(1)))))),
                new Statement.ReturnVoid()));
        List<Statement> body = body(fused);
        assertEquals(0, count(body, Statement.If.class), body::toString);
        Statement.BufferStore store = assertInstanceOf(Statement.BufferStore.class, body.get(1));
        Expr.BufferLoad load = assertInstanceOf(Expr.BufferLoad.class, store.value());
        assertInstanceOf(Expr.Select.class, load.index());
    }

    /** An integer division may only run where its side ran: as a whole operand it is not selected. */
    @Test
    void anIntegerDivisionIsNeverPutInASelect() {
        Function original = kernel(
                new Statement.If(divergent(),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.DIV, i(100), GID))),
                        Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.SUB, i(100), GID)))),
                new Statement.ReturnVoid());
        assertSame(original, BranchFusion.apply(original));
    }

    /** A variable only one side declares has no value in the other side's invocations: it cannot be selected. */
    @Test
    void aVariableTheOtherSideNeverSetIsNeverSelected() {
        LocalVar a = new LocalVar("a", I32);
        Function original = kernel(
                new Statement.If(divergent(),
                        Region.of(new Statement.DeclareVar(a, bin(BinaryOp.MUL, GID, i(4))),
                                new Statement.BufferStore(OUT, GID, read(a))),
                        Region.of(new Statement.BufferStore(OUT, GID, GID))),
                new Statement.ReturnVoid());
        Function fused = BranchFusion.apply(original);
        for (Statement s : body(fused)) {
            if (s instanceof Statement.BufferStore store) {
                assertTrue(!(store.value() instanceof Expr.Select), () -> "selected an unset variable: " + store);
            }
        }
    }

    @Test
    void aSideThatReturnsIsLeftAlone() {
        Function original = kernel(
                new Statement.If(divergent(),
                        Region.of(new Statement.BufferStore(OUT, GID, i(1)), new Statement.ReturnVoid()),
                        Region.of(new Statement.BufferStore(OUT, GID, i(2)))),
                new Statement.ReturnVoid());
        assertSame(original, BranchFusion.apply(original));
    }

    private static final SourceFile FILE = new SourceFile("k.vast", "\n".repeat(20));

    /** {@code statements}, written on consecutive lines from {@code line}. */
    private static Region lines(int line, Statement... statements) {
        List<SourceSpan> spans = new ArrayList<>();
        for (int i = 0; i < statements.length; i++) {
            spans.add(FILE.span(line + i, 1, line + i, 1));
        }
        return new Region(List.of(statements), spans);
    }

    private static void assertEverySpanned(Region region) {
        for (int i = 0; i < region.statements().size(); i++) {
            Statement s = region.statements().get(i);
            assertNotNull(region.span(i), () -> "no span on " + s);
            if (s instanceof Statement.If f) {
                assertEverySpanned(f.thenRegion());
                assertEverySpanned(f.elseRegion());
            } else if (s instanceof Statement.While w) {
                assertEverySpanned(w.body());
            }
        }
    }

    /**
     * A fused statement is written where the then side's was; the branch's condition, now a declaration, where the
     * branch was; what is not touched keeps its own.
     */
    @Test
    void fusedStatementsKeepTheSpansTheyCameFrom() {
        LocalVar x = new LocalVar("x", I32);
        LocalVar a = new LocalVar("a", I32);
        LocalVar b = new LocalVar("b", I32);
        Function fused = BranchFusion.apply(new Function("main", new Type.FunctionType(Type.VOID, List.of()), lines(1,
                new Statement.DeclareVar(x, new Expr.BufferLoad(IN, GID)),
                new Statement.If(divergent(),
                        lines(3, new Statement.DeclareVar(a, bin(BinaryOp.MUL, read(x), i(2))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.ADD, read(a), i(1)))),
                        lines(5, new Statement.DeclareVar(b, bin(BinaryOp.MUL, read(x), i(3))),
                                new Statement.BufferStore(OUT, GID, bin(BinaryOp.ADD, read(b), i(1))))),
                new Statement.ReturnVoid())));

        assertEquals(0, count(body(fused), Statement.If.class), () -> body(fused).toString());
        assertEverySpanned(fused.body());
        List<Integer> lines = fused.body().spans().stream().map(SourceSpan::line).toList();
        assertEquals(List.of(1, 2, 3, 4, 3), lines);
    }

    /** A branch left in place, a loop rebuilt around a fused branch, and what was renamed keep their spans. */
    @Test
    void rebuiltRegionsKeepTheirSpans() {
        LocalVar k = new LocalVar("k", I32);
        Statement inner = new Statement.If(bin(BinaryOp.LESS_THAN, read(k), GID),
                lines(4, new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, read(k), i(3)))),
                lines(6, new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, GID, i(3)))));
        Function fused = BranchFusion.apply(new Function("main", new Type.FunctionType(Type.VOID, List.of()), lines(1,
                new Statement.DeclareVar(k, i(0)),
                new Statement.While(bin(BinaryOp.LESS_THAN, read(k), i(4)), lines(3,
                        inner,
                        new Statement.Assign(k, bin(BinaryOp.ADD, read(k), i(1))))),
                new Statement.ReturnVoid())));
        assertEverySpanned(fused.body());
        Statement.While loop = (Statement.While) body(fused).get(1);
        assertEquals(2, fused.body().span(1).line());
        assertEquals(List.of(3, 4, 4), loop.body().spans().stream().map(SourceSpan::line).toList());
    }

    /** Branches inside a loop and inside a branch are reached. */
    @Test
    void nestedBranchesAreFusedFromTheInsideOut() {
        LocalVar k = new LocalVar("k", I32);
        Statement inner = new Statement.If(bin(BinaryOp.LESS_THAN, read(k), GID),
                Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, read(k), i(3)))),
                Region.of(new Statement.BufferStore(OUT, GID, bin(BinaryOp.MUL, GID, i(3)))));
        Function fused = BranchFusion.apply(kernel(
                new Statement.DeclareVar(k, i(0)),
                new Statement.While(bin(BinaryOp.LESS_THAN, read(k), i(4)), Region.of(
                        inner,
                        new Statement.Assign(k, bin(BinaryOp.ADD, read(k), i(1))))),
                new Statement.ReturnVoid()));
        assertEquals(0, count(body(fused), Statement.If.class), () -> body(fused).toString());
        assertEquals(1, count(body(fused), Statement.BufferStore.class));
    }
}
