package dev.supirvast.vastir.core;

import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * What a pass that melds divergent branches asks: which branches can split the invocations reaching them, and
 * which statements every invocation reaches together. {@link BarriersTest} covers the same analysis through the
 * barrier check.
 */
class UniformityTest {

    private static final Type.Int I32 = Type.int32();
    private static final Buffer DATA = new Buffer("data", 0, I32);

    private static Function kernel(Statement... body) {
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(body));
    }

    private static Expr i(long value) {
        return new Expr.ConstInt(I32, value);
    }

    private static Expr lessThan(Expr a, Expr b) {
        return new Expr.Binary(BinaryOp.LESS_THAN, a, b);
    }

    private static Statement store(Expr value) {
        return new Statement.BufferStore(DATA, new Expr.InvocationId(), value);
    }

    @Test
    void aBranchOnTheInvocationDiverges() {
        Statement inside = store(i(1));
        Statement.If branch = new Statement.If(lessThan(new Expr.InvocationId(), i(8)),
                Region.of(inside), Region.of());
        Statement after = store(i(2));
        Uniformity u = Uniformity.of(kernel(branch, after));
        assertTrue(u.diverges(branch));
        assertTrue(u.uniformControl(branch));
        assertFalse(u.uniformControl(inside));
        assertTrue(u.uniformControl(after), "the branch rejoins: what follows it is uniform again");
    }

    @Test
    void aBranchOnTheWorkgroupDoesNot() {
        Statement inside = store(i(1));
        Statement.If branch = new Statement.If(lessThan(new Expr.WorkgroupId(), new Expr.InvocationCount()),
                Region.of(inside), Region.of());
        Uniformity u = Uniformity.of(kernel(branch));
        assertFalse(u.diverges(branch));
        assertTrue(u.uniformControl(inside));
    }

    @Test
    void aBranchOnMemoryDiverges() {
        Statement.While loop = new Statement.While(lessThan(new Expr.BufferLoad(DATA, i(0)), i(4)), Region.of());
        assertTrue(Uniformity.of(kernel(loop)).diverges(loop));
    }

    /** A variable assigned under a divergent branch is non-uniform everywhere, which makes the later branch diverge. */
    @Test
    void divergenceFlowsThroughVariables() {
        LocalVar n = new LocalVar("n", I32);
        Statement.If first = new Statement.If(lessThan(new Expr.InvocationId(), i(8)),
                Region.of(new Statement.Assign(n, i(1))), Region.of());
        Statement.If second = new Statement.If(new Expr.Binary(BinaryOp.EQUAL, new Expr.Read(n), i(1)),
                Region.of(store(i(3))), Region.of());
        Uniformity u = Uniformity.of(kernel(new Statement.DeclareVar(n, i(0)), first, second));
        assertFalse(u.uniform(n));
        assertTrue(u.diverges(second));
    }

    /** Only invocations that did not return reach what follows a divergent return. */
    @Test
    void aDivergentReturnMakesTheRestNonUniform() {
        Statement after = store(i(1));
        Uniformity u = Uniformity.of(kernel(
                new Statement.If(lessThan(new Expr.InvocationId(), i(4)),
                        Region.of(new Statement.ReturnVoid()), Region.of()),
                after));
        assertFalse(u.uniformControl(after));
        assertTrue(u.control(after).afterReturn());
    }

    @Test
    void aSelectIsUniformOnlyWhenAllThreeAre() {
        Uniformity u = Uniformity.of(kernel());
        Expr uniformCondition = lessThan(new Expr.WorkgroupId(), i(2));
        Expr perInvocation = new Expr.InvocationId();
        assertTrue(u.uniform(new Expr.Select(uniformCondition, i(1), i(2))));
        assertFalse(u.uniform(new Expr.Select(lessThan(perInvocation, i(2)), i(1), i(2))));
        assertFalse(u.uniform(new Expr.Select(uniformCondition, perInvocation, i(2))));
        assertFalse(u.uniform(new Expr.Select(uniformCondition, i(1), perInvocation)));
    }

    @Test
    void aStatementOfAnotherFunctionIsRefused() {
        Uniformity u = Uniformity.of(kernel(store(i(1))));
        assertThrows(IllegalArgumentException.class, () -> u.uniformControl(store(i(1))));
    }

    @Test
    void aSelectChoosesBetweenValuesOfOneTypeOnABool() {
        assertThrows(IllegalArgumentException.class, () -> new Expr.Select(i(1), i(1), i(2)));
        assertThrows(IllegalArgumentException.class,
                () -> new Expr.Select(new Expr.ConstBool(true), i(1), new Expr.ConstFloat(Type.float32(), 2)));
        assertTrue(new Expr.Select(new Expr.ConstBool(true), i(1), i(2)).type().equals(I32));
    }
}
