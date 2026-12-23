package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vast.Discarded;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.InterfaceVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.ShaderStage;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** {@code Statement.Discard}: the fragment ends there, on the GPU as OpKill, and on the CPU the caller is told. */
class DiscardTest {

    /** {@code kept(x)}: x, or nothing drawn where it is negative. */
    private static final Function KEPT = new Function("kept",
            new Type.FunctionType(Type.float32(), List.of(Type.float32())), Region.of(
            new Statement.If(Body.lt(new Expr.Param(0, Type.float32()), Body.f(0)),
                    Region.of(new Statement.Discard()), Region.of()),
            new Statement.Return(new Expr.Param(0, Type.float32()))));

    @Test
    void aFragmentThatDiscardsInAFunctionItCallsIsValid() {
        NativeTools tools = new NativeTools();
        assumeTrue(tools.isAvailable(), "native SPIR-V toolchain not bundled for this platform");
        InterfaceVar in = InterfaceVar.input("x", 0, Type.float32());
        InterfaceVar out = InterfaceVar.output("colour", 0, new Type.Vector(Type.float32(), 4));
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(
                new Statement.InterfaceWrite(out, Body.vec4(Body.splat3(
                        new Expr.Call(KEPT, List.of(Body.input(in)))), Body.f(1))), new Statement.ReturnVoid()));
        byte[] spirv = new CoreToSpirv().lower(new CoreModule().addFunction(KEPT)
                .addEntryPoint(EntryPoint.of(main, ShaderStage.FRAGMENT))).toByteArray();
        NativeTools.ValidationResult valid = tools.validate(spirv);
        assertTrue(valid.valid(), valid::output);
        assertTrue(tools.crossCompile(spirv, NativeTools.ShaderLanguage.GLSL).contains("discard"));
    }

    @Test
    void onTheCpuTheCallerIsTold() {
        assertEquals(2f, new CoreToTruffle().lower(KEPT).call(2f));
        assertThrows(Discarded.class, () -> new CoreToTruffle().lower(KEPT).call(-2f));
        Function outer = new Function("outer", KEPT.signature(), Region.of(
                new Statement.Return(new Expr.Call(KEPT, List.of(new Expr.Param(0, Type.float32()))))));
        assertThrows(Discarded.class,
                () -> new CoreToTruffle().lowerModule(List.of(KEPT, outer), outer).call(-2f));
    }
}
