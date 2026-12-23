package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel;
import dev.supirvast.kernel.Legalize;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** A checked file. {@link #link} makes it into {@code core} once what it declares {@code extern} is given. */
public final class Program {

    private final SourceFile source;
    private final Map<String, Type> types;
    private final Map<String, Kernel.Expr> constants;
    private final List<Kernel.Extern> externs;
    private final List<Kernel.Fn> functions;
    private final List<Kernel.Test> tests;
    private final Map<Kernel.Callee, Set<Kernel.Callee>> calls;

    Program(SourceFile source, Map<String, Type> types, Map<String, Kernel.Expr> constants,
            List<Kernel.Extern> externs, List<Kernel.Fn> functions, List<Kernel.Test> tests,
            Map<Kernel.Callee, Set<Kernel.Callee>> calls) {
        this.source = source;
        this.types = types;
        this.constants = constants;
        this.externs = externs;
        this.functions = functions;
        this.tests = tests;
        this.calls = calls;
    }

    public SourceFile source() {
        return source;
    }

    /** What the file declares {@code extern}. */
    public List<Kernel.Extern> externs() {
        return externs;
    }

    /** The file's functions, each after those it calls. */
    public List<Kernel.Fn> functions() {
        return functions;
    }

    public List<Kernel.Test> tests() {
        return tests;
    }

    /** The struct {@code name}, for a Java host that makes one or takes one apart. */
    public Type.Struct struct(String name) {
        if (!(types.get(name) instanceof Type.Struct s)) {
            throw new IllegalArgumentException(source + " has no struct " + name);
        }
        return s;
    }

    /** The number {@code const name} is, so that Java need not say it a second time. */
    public double constant(String name) {
        if (!(constants.get(name) instanceof Kernel.Const c && c.value() instanceof Number n)) {
            throw new IllegalArgumentException(source + " has no constant number " + name);
        }
        return n.doubleValue();
    }

    /**
     * The file in {@code core}.
     *
     * @param given a function for each {@code extern}, found by its name, and any others those call. One that is not
     *              asked for is not a mistake
     * @throws IllegalArgumentException if an {@code extern} is missing or is not what it was declared to be
     */
    public Unit link(Function... given) {
        Map<String, Function> byName = new HashMap<>();
        for (Function f : given) {
            Function clash = byName.put(f.name(), f);
            if (clash != null && clash != f) {
                throw new IllegalArgumentException(source + ": two different functions given are called " + f.name());
            }
        }
        Map<Kernel.Callee, Function> known = new IdentityHashMap<>();
        for (Kernel.Extern e : externs) {
            Function f = byName.get(e.name());
            if (f == null) {
                throw new IllegalArgumentException(e.at() + ": nothing was given for extern " + e.name());
            }
            Type.FunctionType wanted = new Type.FunctionType(e.returns(), e.parameters());
            if (!f.signature().equals(wanted)) {
                throw new IllegalArgumentException(e.at() + ": extern " + e.name() + " is " + show(wanted)
                        + ", and the one given is " + show(f.signature()));
            }
            known.put(e, f);
        }
        List<Function> own = new ArrayList<>();
        for (Kernel.Fn fn : functions) {
            Function f = Legalize.function(fn, known);
            known.put(fn, f);
            own.add(f);
        }
        return new Unit(this, List.of(given), known, own, calls);
    }

    private static String show(Type.FunctionType type) {
        return "(" + String.join(", ", type.parameterTypes().stream().map(Checker::show).toList()) + ") -> "
                + Checker.show(type.returnType());
    }
}
