package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel;
import dev.supirvast.kernel.Legalize;
import dev.supirvast.vastir.core.Function;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** A file in {@code core}: its functions are any others, to call from a shader built in Java and to put in its module. */
public final class Unit {

    private final Program program;
    private final List<Function> given;
    private final Map<Kernel.Callee, Function> known;
    private final List<Function> own;
    private final Map<Kernel.Callee, Set<Kernel.Callee>> calls;

    Unit(Program program, List<Function> given, Map<Kernel.Callee, Function> known, List<Function> own,
            Map<Kernel.Callee, Set<Kernel.Callee>> calls) {
        this.program = program;
        this.given = given;
        this.known = known;
        this.own = own;
        this.calls = calls;
    }

    public Program program() {
        return program;
    }

    /** The file's function {@code name}. */
    public Function function(String name) {
        return known.get(fn(name));
    }

    /** Every function here, those given first, each after those it calls. */
    public List<Function> functions() {
        List<Function> all = new ArrayList<>(given);
        all.addAll(own);
        return all;
    }

    /**
     * {@code name} and every function it reaches, each after those it calls: what a module that calls it has to hold.
     * If it reaches an {@code extern}, everything that was given is there too, since only the giver knows what that calls.
     */
    public List<Function> with(String name) {
        Set<Kernel.Callee> reached = new LinkedHashSet<>();
        reach(fn(name), reached);
        List<Function> out = new ArrayList<>();
        if (reached.stream().anyMatch(c -> c instanceof Kernel.Extern)) {
            out.addAll(given);
        }
        for (Kernel.Fn f : program.functions()) {
            if (reached.contains(f)) {
                out.add(known.get(f));
            }
        }
        return out;
    }

    private void reach(Kernel.Callee from, Set<Kernel.Callee> reached) {
        if (reached.add(from)) {
            calls.getOrDefault(from, Set.of()).forEach(c -> reach(c, reached));
        }
    }

    private Kernel.Fn fn(String name) {
        return program.functions().stream().filter(f -> f.name().equals(name)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException(program.source() + " has no function " + name));
    }

    /** The file's tests as functions, for something that can run them on both backends. */
    public List<TestCase> tests() {
        return program.tests().stream().map(t -> new TestCase(t, Legalize.test(t, known), functions())).toList();
    }

    /** A test, its code, and the functions its code may reach. */
    public record TestCase(Kernel.Test test, Legalize.TestCode code, List<Function> functions) {
    }
}
