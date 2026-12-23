package dev.supirvast.vastir.shader;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.SpirvTarget;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/** The same code has one hash, however it came to be built, and other code has another. */
class ContentHashTest {

    /** {@code b = data[0]; c = <reads>; data[0] = helper(b or c)}, with the two variables named alike. */
    private static CoreModule module(double constant, boolean readsFirst, int line) {
        Function helper = new Function("helper", new Type.FunctionType(Type.float32(), List.of(Type.float32())),
                Region.of(new Statement.Return(Body.mul(new Expr.Param(0, Type.float32()), Body.f(constant)))));
        Buffer data = new Buffer("data", 0, Type.float32());
        Body b = new Body();
        b.at(new SourceFile("file" + line, "text").span(line, 1, line, 2));
        LocalVar first = b.let("same", Body.load(data, Body.i(0)));
        LocalVar second = b.let("same", Body.f(1));
        b.store(data, Body.i(0), new Expr.Call(helper, List.of(Body.v(readsFirst ? first : second))));
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.finish());
        return new CoreModule().addFunction(helper).addEntryPoint(EntryPoint.compute(main, 1, 1, 1));
    }

    @Test
    void itIsOfTheCodeAndNothingElse() {
        String hash = ContentHash.of(module(2, true, 1));
        assertEquals(16, hash.length());
        assertEquals(hash, ContentHash.of(module(2, true, 1)), "built again");
        assertEquals(hash, ContentHash.of(module(2, true, 7)), "written elsewhere");
        assertNotEquals(hash, ContentHash.of(module(2.0000001, true, 1)), "a constant in a function it calls");
        assertNotEquals(hash, ContentHash.of(module(2, false, 1)), "the other variable of the same name");
        assertNotEquals(hash, ContentHash.of(module(2, true, 1), SpirvTarget.restrictedTo(Set.of())), "a target");
    }
}
