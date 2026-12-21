package dev.supirvast.vastir.core;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static dev.supirvast.vastir.build.Body.F32;
import static dev.supirvast.vastir.build.Body.I32;
import static dev.supirvast.vastir.build.Body.element;
import static dev.supirvast.vastir.build.Body.f;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Struct and array types, and the nodes that make, take apart and write them, refuse what is ill-typed. */
class StructArrayTest {

    private static final Type.Array HIST = new Type.Array(I32, 4);
    private static final Type.Struct CELL = new Type.Struct("Cell",
            List.of(new Type.Struct.Member("id", I32), new Type.Struct.Member("weight", F32),
                    new Type.Struct.Member("hist", HIST)));

    @Test
    void typesRefuseWhatIsNotAType() {
        assertThrows(IllegalArgumentException.class, () -> new Type.Struct("Empty", List.of()));
        assertThrows(IllegalArgumentException.class, () -> new Type.Struct("Twice",
                List.of(new Type.Struct.Member("a", I32), new Type.Struct.Member("a", F32))));
        assertThrows(IllegalArgumentException.class, () -> new Type.Array(I32, 0));
        assertThrows(IllegalArgumentException.class, () -> new Type.Array(Type.VOID, 2));
        assertEquals(2, CELL.indexOf("hist"));
        assertEquals(HIST, Type.componentOf(CELL, 2));
        assertEquals(I32, Type.componentOf(HIST, 3));
        assertThrows(IllegalArgumentException.class, () -> Type.componentOf(HIST, 4));
        assertEquals(CELL, new Type.Struct("Cell", CELL.members()), "a struct is a value: equal by its parts");
    }

    @Test
    void nodesCheckTheirParts() {
        Expr cell = new Expr.Composite(CELL, List.of(i(1), f(0.5), new Expr.Zero(HIST)));
        assertEquals(CELL, cell.type());
        assertEquals(F32, new Expr.Extract(cell, 1).type());
        assertThrows(IllegalArgumentException.class, () -> new Expr.Composite(CELL, List.of(i(1), f(0.5))));
        assertThrows(IllegalArgumentException.class,
                () -> new Expr.Composite(CELL, List.of(f(1), f(0.5), new Expr.Zero(HIST))));
        assertThrows(IllegalArgumentException.class, () -> new Expr.Extract(cell, 3));
        assertThrows(IllegalArgumentException.class, () -> new Expr.Zero(Type.VOID));
    }

    @Test
    void pathsCheckEveryStep() {
        LocalVar c = new LocalVar("c", CELL);
        LocalVar k = new LocalVar("k", I32);
        assertEquals(I32, element(c, i(2), v(k)).type(), "a computed array index");
        assertEquals(F32, element(c, i(1)).type());
        assertThrows(IllegalArgumentException.class, () -> element(c), "an empty path");
        assertThrows(IllegalArgumentException.class, () -> element(c, v(k)), "a computed struct member");
        assertThrows(IllegalArgumentException.class, () -> element(c, i(3)), "past the last member");
        assertThrows(IllegalArgumentException.class, () -> element(c, i(2), i(4)), "past a constant array end");
        assertThrows(IllegalArgumentException.class, () -> element(c, i(0), i(0)), "into a scalar");
        assertThrows(IllegalArgumentException.class, () -> element(c, f(1)), "a float step");
        assertThrows(IllegalArgumentException.class,
                () -> new Statement.AssignElement(c, List.of(i(1)), i(1)), "an i32 into an f32 member");
    }

    @Test
    void anElementWrittenAtADivergentIndexMakesTheVariableDivergent() {
        Body b = new Body();
        LocalVar gid = b.let("gid", new Expr.InvocationId());
        LocalVar same = b.let("same", new Expr.Zero(HIST));
        b.setElement(same, List.of(i(1)), i(5));
        LocalVar differs = b.let("differs", new Expr.Zero(HIST));
        b.setElement(differs, List.of(Body.mod(v(gid), i(4))), i(5));
        Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());

        Uniformity uniformity = Uniformity.of(kernel);
        assertTrue(uniformity.uniform(same));
        assertFalse(uniformity.uniform(differs));
        assertTrue(uniformity.uniform(element(same, i(2))));
        assertFalse(uniformity.uniform(element(same, v(gid))), "a uniform array at a divergent index");
    }
}
