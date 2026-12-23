package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel;
import dev.supirvast.kernel.Kernel.Op;
import dev.supirvast.kernel.Kernel.UnaryOp;
import dev.supirvast.kernel.Kernel.Var;
import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * {@link Syntax} to {@link Kernel}: names resolved, types known, mistakes found. It goes on after a mistake at the next
 * statement, so one run reports all of them.
 *
 * <p>Nothing converts by itself, with one exception: a whole number written out ({@code 2}, {@code -1}) is of whatever
 * number type the place it stands in wants, and {@code i32} where nothing says. A scalar beside a vector in arithmetic
 * is spread over its lanes.
 */
final class Checker {

    static final Type F32 = Type.float32();
    static final Type I32 = Type.int32();
    static final Type U32 = Type.uint32();

    /** Of a whole number written out, until something says which type it is. It never leaves the checker. */
    static final Type LOOSE = new Type.Int(0, true);

    /** An array longer than this is a mistake or belongs in a buffer. */
    private static final int LONGEST = 4096;
    private static final int MOST_SAMPLES = 65535;
    private static final int SAMPLES = 1000;

    /** Functions of floats that act lane by lane and give what they were given. */
    private static final Map<String, MathFn> LANES = Map.ofEntries(
            Map.entry("abs", MathFn.ABS), Map.entry("sign", MathFn.SIGN), Map.entry("sqrt", MathFn.SQRT),
            Map.entry("inverseSqrt", MathFn.INVERSE_SQRT), Map.entry("floor", MathFn.FLOOR),
            Map.entry("ceil", MathFn.CEIL), Map.entry("trunc", MathFn.TRUNC), Map.entry("round", MathFn.ROUND_EVEN),
            Map.entry("fract", MathFn.FRACT), Map.entry("sin", MathFn.SIN), Map.entry("cos", MathFn.COS),
            Map.entry("tan", MathFn.TAN), Map.entry("asin", MathFn.ASIN), Map.entry("acos", MathFn.ACOS),
            Map.entry("atan", MathFn.ATAN), Map.entry("sinh", MathFn.SINH), Map.entry("cosh", MathFn.COSH),
            Map.entry("tanh", MathFn.TANH), Map.entry("exp", MathFn.EXP), Map.entry("log", MathFn.LOG),
            Map.entry("exp2", MathFn.EXP2), Map.entry("log2", MathFn.LOG2), Map.entry("radians", MathFn.RADIANS),
            Map.entry("degrees", MathFn.DEGREES), Map.entry("min", MathFn.MIN), Map.entry("max", MathFn.MAX),
            Map.entry("pow", MathFn.POW), Map.entry("atan2", MathFn.ATAN2), Map.entry("step", MathFn.STEP),
            Map.entry("clamp", MathFn.CLAMP), Map.entry("mix", MathFn.MIX),
            Map.entry("smoothstep", MathFn.SMOOTHSTEP), Map.entry("fma", MathFn.FMA));
    private static final Map<MathFn, Integer> ARITY = Map.of(MathFn.MIN, 2, MathFn.MAX, 2, MathFn.POW, 2,
            MathFn.ATAN2, 2, MathFn.STEP, 2, MathFn.CLAMP, 3, MathFn.MIX, 3, MathFn.SMOOTHSTEP, 3, MathFn.FMA, 3);
    /** The ones that are of integers too. */
    private static final Set<MathFn> WHOLE = Set.of(MathFn.MIN, MathFn.MAX, MathFn.CLAMP, MathFn.ABS);
    /** Functions of whole vectors. */
    private static final Map<String, MathFn> VECTORS = Map.of("dot", MathFn.DOT, "length", MathFn.LENGTH,
            "distance", MathFn.DISTANCE, "normalize", MathFn.NORMALIZE, "cross", MathFn.CROSS,
            "reflect", MathFn.REFLECT);
    private static final Set<String> OTHERS = Set.of("saturate", "sq", "floatBits", "bitsFloat");

    private final List<LangException.Diagnostic> mistakes = new ArrayList<>();
    private final Map<String, Type> types = new LinkedHashMap<>();
    private final Map<String, Syntax.Constant> constants = new HashMap<>();
    private final Map<String, Kernel.Expr> values = new LinkedHashMap<>();
    private final Set<String> evaluating = new HashSet<>();
    private final Map<String, Kernel.Callee> callees = new LinkedHashMap<>();
    private final Map<Kernel.Callee, Set<Kernel.Callee>> calls = new HashMap<>();

    // The function being checked.
    private final Deque<Map<String, Var>> scopes = new ArrayDeque<>();
    private Kernel.Callee current;
    private Type returns;
    private boolean testing;
    private int loops;

    private Checker() {
        types.put("bool", Type.BOOL);
        types.put("i32", I32);
        types.put("u32", U32);
        types.put("f32", F32);
        for (int n = 2; n <= 4; n++) {
            types.put("vec" + n, new Type.Vector(F32, n));
        }
    }

    static Program check(SourceFile file) {
        return new Checker().file(file, Parser.parse(file));
    }

    private Program file(SourceFile source, Syntax.File file) {
        for (Syntax.Constant c : file.constants()) {
            unique(c.name(), c.at());
            constants.put(c.name(), c);
        }
        List<Syntax.Struct> structs = new ArrayList<>(file.structs());
        structs.forEach(s -> unique(s.name(), s.at()));
        declareStructs(structs);
        file.constants().forEach(c -> attempt(() -> constant(c.name(), c.at())));

        Map<Syntax.Fn, Kernel.Fn> bodies = new LinkedHashMap<>();
        List<Kernel.Extern> externs = new ArrayList<>();
        for (Syntax.Fn f : file.functions()) {
            attempt(() -> {
                unique(f.name(), f.at());
                List<Var> formals = new ArrayList<>();
                for (Syntax.Field p : f.parameters()) {
                    formals.add(new Var(p.name(), type(p.type()), false));
                }
                Type result = type(f.returns());
                if (f.body() == null) {
                    Kernel.Extern e = new Kernel.Extern(f.name(), formals.stream().map(Var::type).toList(), result,
                            f.at());
                    externs.add(e);
                    callees.put(f.name(), e);
                } else {
                    Kernel.Fn fn = new Kernel.Fn(f.name(), formals, result, f.at());
                    bodies.put(f, fn);
                    callees.put(f.name(), fn);
                }
            });
        }
        bodies.forEach((f, fn) -> function(f, fn));
        List<Kernel.Test> tests = new ArrayList<>();
        Set<String> names = new HashSet<>();
        for (Syntax.Test t : file.tests()) {
            if (!names.add(t.name())) {
                mistake(t.at(), "there is already a test \"" + t.name() + "\"");
            }
            attempt(() -> tests.add(test(t)));
        }
        if (!mistakes.isEmpty()) {
            throw failure();
        }
        List<Kernel.Fn> ordered = ordered(bodies.values());
        if (!mistakes.isEmpty()) {
            throw failure();
        }
        return new Program(source, types, values, externs, ordered, tests, calls);
    }

    private LangException failure() {
        mistakes.sort(Comparator.comparingInt((LangException.Diagnostic d) -> d.at().line())
                .thenComparingInt(d -> d.at().column()));
        return new LangException(mistakes.stream().distinct().toList());
    }

    /** What a file declares, and each parameter list: one name, one thing. */
    private void unique(String name, SourceSpan at) {
        if (types.containsKey(name) || callees.containsKey(name) || constants.containsKey(name)) {
            mistake(at, "'" + name + "' is already something here");
        } else if (builtin(name)) {
            mistake(at, "'" + name + "' is a function the language has");
        }
    }

    private static boolean builtin(String name) {
        return LANES.containsKey(name) || VECTORS.containsKey(name) || OTHERS.contains(name);
    }

    /** In whatever order lets each know its members' types. */
    private void declareStructs(List<Syntax.Struct> left) {
        Set<String> waiting = left.stream().map(Syntax.Struct::name).collect(Collectors.toCollection(HashSet::new));
        boolean moved = true;
        while (moved && !left.isEmpty()) {
            moved = false;
            for (Syntax.Struct s : List.copyOf(left)) {
                if (s.fields().stream().anyMatch(f -> waiting.contains(element(f.type())))) {
                    continue;
                }
                left.remove(s);
                waiting.remove(s.name());
                moved = true;
                attempt(() -> {
                    List<Type.Struct.Member> members = new ArrayList<>();
                    Set<String> seen = new HashSet<>();
                    for (Syntax.Field f : s.fields()) {
                        if (!seen.add(f.name())) {
                            throw wrong(f.at(), s.name() + " already has a member " + f.name());
                        }
                        members.add(new Type.Struct.Member(f.name(), type(f.type())));
                    }
                    if (members.isEmpty()) {
                        throw wrong(s.at(), "a struct has at least one member");
                    }
                    types.put(s.name(), new Type.Struct(s.name(), members));
                });
            }
        }
        left.forEach(s -> mistake(s.at(), "struct " + s.name() + " holds itself"));
    }

    private static String element(Syntax.TypeName type) {
        return switch (type) {
            case Syntax.Named n -> n.name();
            case Syntax.ArrayOf a -> element(a.element());
        };
    }

    /** Callees before their callers; a function that reaches itself is refused, since a GPU has no stack. */
    private List<Kernel.Fn> ordered(Iterable<Kernel.Fn> functions) {
        List<Kernel.Fn> out = new ArrayList<>();
        for (Kernel.Fn f : functions) {
            visit(f, out, new ArrayDeque<>());
        }
        return out;
    }

    private void visit(Kernel.Fn f, List<Kernel.Fn> out, Deque<Kernel.Fn> above) {
        if (out.contains(f)) {
            return;
        }
        if (above.contains(f)) {
            mistake(f.at(), f.name() + " calls itself, by way of "
                    + above.stream().map(Kernel.Fn::name).collect(Collectors.joining(", "))
                    + "; a shader cannot recurse");
            return;
        }
        above.push(f);
        for (Kernel.Callee c : calls.getOrDefault(f, Set.of())) {
            if (c instanceof Kernel.Fn g) {
                visit(g, out, above);
            }
        }
        above.pop();
        if (!out.contains(f)) {
            out.add(f);
        }
    }

    private void function(Syntax.Fn f, Kernel.Fn fn) {
        begin(fn, fn.returns(), false);
        for (int k = 0; k < fn.formals().size(); k++) {
            Var formal = fn.formals().get(k);
            Syntax.Field at = f.parameters().get(k);
            attempt(() -> bind(formal, at.at()));
        }
        int before = mistakes.size();
        List<Kernel.Stmt> body = block(f.body());
        fn.body(body);
        if (!Kernel.ends(body) && mistakes.size() == before) {
            mistake(f.at(), f.name() + " can come to its end without returning " + show(fn.returns()));
        }
    }

    private Kernel.Test test(Syntax.Test t) {
        begin(null, null, true);
        List<Kernel.Input> inputs = new ArrayList<>();
        for (Syntax.Input in : t.inputs()) {
            Pair ends = meet(expr(in.low()), expr(in.high()), in.at());
            if (!settled(ends.left()) || !settled(ends.right())) {
                throw wrong(in.at(), "an input runs between constants");
            }
            Type type = ends.left().type();
            if (!numeric(scalar(type))) {
                throw wrong(in.at(), "an input runs between two numbers or two vectors, not " + show(type));
            }
            List<Double> from = lanes(ends.left());
            List<Double> to = lanes(ends.right());
            for (int k = 0; k < from.size(); k++) {
                if (!(from.get(k) < to.get(k))) {
                    throw wrong(in.at(), "an input runs upward, not from " + from.get(k) + " to " + to.get(k));
                }
            }
            Var v = new Var(in.name(), type, false);
            bind(v, in.at());
            inputs.add(new Kernel.Input(v, from, to));
        }
        int samples = inputs.isEmpty() ? 1 : SAMPLES;
        if (t.samples() != null) {
            samples = whole(t.samples(), "how many samples", 1, MOST_SAMPLES);
        }
        return new Kernel.Test(t.name(), inputs, samples, block(t.body()), t.at());
    }

    private void begin(Kernel.Callee owner, Type result, boolean test) {
        scopes.clear();
        scopes.push(new HashMap<>());
        current = owner;
        returns = result;
        testing = test;
        loops = 0;
    }

    // --- constants -----------------------------------------------------------------------------------------------

    private Kernel.Expr constant(String name, SourceSpan at) {
        Kernel.Expr known = values.get(name);
        if (known != null) {
            return known;
        }
        Syntax.Constant c = constants.get(name);
        if (!evaluating.add(name)) {
            throw wrong(at, "constant " + name + " is made of itself");
        }
        try {
            Kernel.Expr value = constantOnly(c.value(), c.type() == null ? null : type(c.type()), "constant " + name);
            values.put(name, value);
            return value;
        } finally {
            evaluating.remove(name);
        }
    }

    /** An expression of constants, checked where no name of a function's can be seen. */
    private Kernel.Expr constantOnly(Syntax.Expr e) {
        return constantOnly(e, null, null);
    }

    private Kernel.Expr constantOnly(Syntax.Expr e, Type wanted, String what) {
        List<Map<String, Var>> kept = new ArrayList<>(scopes);
        scopes.clear();
        try {
            Kernel.Expr value = wanted == null ? settle(expr(e)) : as(expr(e), wanted, what);
            if (!settled(value)) {
                throw wrong(e.at(), "this has to be known when the shader is built");
            }
            return value;
        } finally {
            scopes.clear();
            kept.forEach(scopes::addLast);
        }
    }

    /** Whether nothing is left to work out but the putting together. */
    private static boolean settled(Kernel.Expr e) {
        return switch (e) {
            case Kernel.Const ignored -> true;
            case Kernel.Splat s -> settled(s.scalar());
            case Kernel.Join j -> j.parts().stream().allMatch(Checker::settled);
            case Kernel.Make m -> m.parts().stream().allMatch(Checker::settled);
            case Kernel.Fill f -> settled(f.value());
            case Kernel.Table ignored -> true;
            default -> false;
        };
    }

    private static List<Double> lanes(Kernel.Expr e) {
        return switch (e) {
            case Kernel.Const c -> List.of(((Number) c.value()).doubleValue());
            case Kernel.Splat s -> java.util.Collections.nCopies(((Type.Vector) s.type()).count(),
                    lanes(s.scalar()).getFirst());
            case Kernel.Join j -> j.parts().stream().flatMap(p -> lanes(p).stream()).toList();
            default -> throw new IllegalStateException("not a settled number: " + e);
        };
    }

    private int whole(Syntax.Expr e, String what, int least, int most) {
        Kernel.Expr value = constantOnly(e);
        if (!(value instanceof Kernel.Const c && c.value() instanceof Long n)) {
            throw wrong(e.at(), what + " is a whole number");
        }
        if (n < least || n > most) {
            throw wrong(e.at(), what + " is from " + least + " to " + most + ", not " + n);
        }
        return n.intValue();
    }

    private Type type(Syntax.TypeName name) {
        return switch (name) {
            case Syntax.Named n -> {
                Type type = types.get(n.name());
                if (type == null) {
                    throw wrong(n.at(), "there is no type '" + n.name() + "'"
                            + near(n.name(), types.keySet()));
                }
                yield type;
            }
            case Syntax.ArrayOf a -> new Type.Array(type(a.element()),
                    whole(a.length(), "an array's length", 1, LONGEST));
        };
    }

    // --- statements ----------------------------------------------------------------------------------------------

    private List<Kernel.Stmt> block(List<Syntax.Stmt> statements) {
        scopes.push(new HashMap<>());
        List<Kernel.Stmt> out = new ArrayList<>();
        boolean said = false;
        for (Syntax.Stmt s : statements) {
            if (!said && Kernel.ends(out)) {
                mistake(s.at(), "nothing can reach this");
                said = true;
            }
            attempt(() -> out.add(statement(s)));
        }
        scopes.pop();
        return out;
    }

    private Kernel.Stmt statement(Syntax.Stmt statement) {
        switch (statement) {
            case Syntax.Declare d -> {
                Type wanted = null;
                Kernel.Expr value;
                try {
                    wanted = d.type() == null ? null : type(d.type());
                    value = wanted == null ? settle(expr(d.value())) : as(expr(d.value()), wanted, d.name());
                } catch (Wrong e) {
                    // The name is known all the same, so that every later use of it is not a mistake too.
                    scopes.peek().put(d.name(), new Var(d.name(), wanted, d.mutable()));
                    throw e;
                }
                Var v = new Var(d.name(), value.type(), d.mutable());
                bind(v, d.at());
                return new Kernel.Declare(v, value, d.at());
            }
            case Syntax.Assign a -> {
                Kernel.Place place = place(a.place());
                Kernel.Expr value = expr(a.value());
                if (a.op() == null) {
                    value = as(value, place.type(), "what is assigned to");
                } else {
                    Kernel.Expr now = new Kernel.Local(new Var("place", place.type(), true), a.place().at());
                    Kernel.Expr joined = binary(a.op(), now, value, a.at());
                    if (!joined.type().equals(place.type())) {
                        throw wrong(a.at(), "this makes " + show(joined.type()) + " of " + show(place.type()));
                    }
                    value = ((Kernel.Binary) joined).right();
                }
                return new Kernel.Assign(place, a.op(), value, a.at());
            }
            case Syntax.If f -> {
                Kernel.Expr[] condition = new Kernel.Expr[1];
                attempt(() -> condition[0] = condition(f.condition(), "an if"));
                return new Kernel.If(condition[0], block(f.yes()), block(f.no()), f.at());
            }
            case Syntax.While w -> {
                Kernel.Expr[] condition = new Kernel.Expr[1];
                attempt(() -> condition[0] = condition(w.condition(), "a while"));
                loops++;
                List<Kernel.Stmt> body = block(w.body());
                loops--;
                return new Kernel.While(condition[0], body, w.at());
            }
            case Syntax.For f -> {
                Kernel.Expr[] ends = new Kernel.Expr[2];
                attempt(() -> {
                    Pair both = same(expr(f.from()), expr(f.to()), f.at(), "a for's two ends");
                    if (!whole(both.left().type())) {
                        throw wrong(f.at(), "a for counts in whole numbers, not " + show(both.left().type()));
                    }
                    ends[0] = both.left();
                    ends[1] = both.right();
                });
                Var counter = new Var(f.counter(), ends[0] == null ? null : ends[0].type(), false);
                scopes.push(new HashMap<>());
                bind(counter, f.at());
                loops++;
                List<Kernel.Stmt> body = block(f.body());
                loops--;
                scopes.pop();
                return new Kernel.For(counter, ends[0], ends[1], body, f.at());
            }
            case Syntax.Break b -> {
                inLoop(b.at(), "break");
                return new Kernel.Break(b.at());
            }
            case Syntax.Continue c -> {
                inLoop(c.at(), "continue");
                return new Kernel.Continue(c.at());
            }
            case Syntax.Return r -> {
                if (testing) {
                    throw wrong(r.at(), "a test has nothing to return");
                }
                return new Kernel.Return(as(expr(r.value()), returns, "what " + current.name() + " returns"), r.at());
            }
            case Syntax.Discard d -> {
                if (testing) {
                    throw wrong(d.at(), "a test draws nothing, so has nothing to discard");
                }
                return new Kernel.Discard(d.at());
            }
            case Syntax.Assert a -> {
                onlyInTests(a.at(), "assert");
                return new Kernel.Assert(condition(a.condition(), "an assert"), a.at());
            }
            case Syntax.Agree a -> {
                onlyInTests(a.at(), "agree");
                if (scopes.size() > 2) {
                    throw wrong(a.at(), "agree stands in the test itself, not inside an if or a loop: every sample "
                            + "has a value to compare");
                }
                Kernel.Expr value = settle(expr(a.value()));
                Kernel.Expr within = constantOnly(a.within(), F32, "how near");
                return new Kernel.Agree(value, lanes(within).getFirst(), a.at());
            }
        }
    }

    private void inLoop(SourceSpan at, String what) {
        if (loops == 0) {
            throw wrong(at, what + " is for inside a loop");
        }
    }

    private void onlyInTests(SourceSpan at, String what) {
        if (!testing) {
            throw wrong(at, what + " is for tests");
        }
    }

    private Kernel.Expr condition(Syntax.Expr e, String what) {
        Kernel.Expr c = expr(e);
        if (!c.type().equals(Type.BOOL)) {
            throw wrong(e.at(), what + " asks a bool, not " + show(c.type()));
        }
        return c;
    }

    private Kernel.Place place(Syntax.Expr e) {
        return switch (e) {
            case Syntax.Name n -> {
                Var v = known(n.name());
                if (v == null) {
                    throw constants.containsKey(n.name()) ? wrong(n.at(), n.name() + " is a constant")
                            : unknown(n);
                }
                if (!v.mutable()) {
                    throw wrong(n.at(), n.name() + " does not change: only a var can be assigned to");
                }
                yield new Kernel.Place(v, List.of(), List.of(), v.type());
            }
            case Syntax.Dot d -> {
                Kernel.Place of = place(d.of());
                if (!of.lanes().isEmpty()) {
                    throw wrong(d.at(), "lanes of lanes cannot be assigned to");
                }
                if (of.type() instanceof Type.Vector v) {
                    List<Integer> lanes = lanes(d, v);
                    if (new HashSet<>(lanes).size() < lanes.size()) {
                        throw wrong(d.at(), "." + d.member() + " would assign a lane twice");
                    }
                    yield new Kernel.Place(of.root(), of.path(), lanes, laneType(lanes, v));
                }
                int member = member(of.type(), d);
                yield step(of, new Kernel.Const((long) member, I32, d.at()),
                        Type.componentOf(of.type(), member));
            }
            case Syntax.Index i -> {
                Kernel.Place of = place(i.of());
                if (!(of.type() instanceof Type.Array a) || !of.lanes().isEmpty()) {
                    throw wrong(i.at(), "only an array has elements, not " + show(of.type()));
                }
                yield step(of, index(i.index(), a), a.element());
            }
            default -> throw wrong(e.at(), "this is a value, not a place to assign to");
        };
    }

    private static Kernel.Place step(Kernel.Place of, Kernel.Expr by, Type type) {
        List<Kernel.Step> path = new ArrayList<>(of.path());
        path.add(new Kernel.Step(by));
        return new Kernel.Place(of.root(), path, List.of(), type);
    }

    // --- expressions ---------------------------------------------------------------------------------------------

    private Kernel.Expr expr(Syntax.Expr e) {
        return switch (e) {
            case Syntax.IntegerLiteral n -> {
                if (n.value() > 0xFFFFFFFFL) {
                    throw wrong(n.at(), "this does not fit 32 bits");
                }
                yield new Kernel.Const(n.value(), LOOSE, n.at());
            }
            case Syntax.FloatLiteral n -> new Kernel.Const(n.value(), F32, n.at());
            case Syntax.BoolLiteral b -> new Kernel.Const(b.value(), Type.BOOL, b.at());
            case Syntax.Name n -> {
                Var v = known(n.name());
                if (v != null) {
                    yield new Kernel.Local(v, n.at());
                }
                if (!constants.containsKey(n.name())) {
                    throw unknown(n);
                }
                Kernel.Expr value = constant(n.name(), n.at());
                yield value instanceof Kernel.Const c ? new Kernel.Const(c.value(), c.type(), n.at())
                        : value.type() instanceof Type.Array ? new Kernel.Table(n.name(), value, n.at()) : value;
            }
            case Syntax.Unary u -> unary(u);
            case Syntax.Binary b -> binary(b.op(), expr(b.left()), expr(b.right()), b.at());
            case Syntax.Dot d -> {
                Kernel.Expr of = expr(d.of());
                if (of.type() instanceof Type.Vector v) {
                    List<Integer> lanes = lanes(d, v);
                    yield new Kernel.Swizzle(of, lanes, laneType(lanes, v), d.at());
                }
                yield new Kernel.Member(of, member(of.type(), d), d.at());
            }
            case Syntax.Index i -> {
                Kernel.Expr of = expr(i.of());
                if (!(of.type() instanceof Type.Array a)) {
                    throw wrong(i.at(), "only an array has elements, not " + show(of.type())
                            + (of.type() instanceof Type.Vector ? "; a vector has .x, .y, .z and .w" : ""));
                }
                yield new Kernel.Index(of, index(i.index(), a), i.at());
            }
            case Syntax.ArrayLiteral a -> {
                List<Kernel.Expr> parts = new ArrayList<>();
                a.elements().forEach(x -> parts.add(expr(x)));
                Type element = parts.stream().map(Kernel.Expr::type).filter(t -> !t.equals(LOOSE)).findFirst().orElse(I32);
                parts.replaceAll(p -> as(p, element, "an element"));
                yield new Kernel.Make(parts, new Type.Array(element, parts.size()), a.at());
            }
            case Syntax.ArrayFill f -> {
                Kernel.Expr value = settle(expr(f.value()));
                yield new Kernel.Fill(value, new Type.Array(value.type(),
                        whole(f.length(), "an array's length", 1, LONGEST)), f.at());
            }
            case Syntax.Choose c -> {
                Kernel.Expr condition = condition(c.condition(), "an if");
                Pair sides = same(expr(c.yes()), expr(c.no()), c.at(), "the two sides of an if");
                yield new Kernel.Choose(condition, sides.left(), sides.right(), c.at());
            }
            case Syntax.Call c -> call(c);
        };
    }

    private Kernel.Expr unary(Syntax.Unary u) {
        Kernel.Expr of = expr(u.operand());
        Type type = scalar(of.type());
        if (u.op() == UnaryOp.COMPLEMENT) {
            of = settle(of);
        }
        boolean fits = switch (u.op()) {
            case NEGATE -> type.equals(F32) || type.equals(I32) || type.equals(LOOSE);
            case NOT -> of.type().equals(Type.BOOL);
            case COMPLEMENT -> whole(of.type());
        };
        if (!fits) {
            throw wrong(u.at(), "there is no " + switch (u.op()) {
                case NEGATE -> "minus";
                case NOT -> "!";
                case COMPLEMENT -> "~";
            } + " of " + show(of.type()));
        }
        return Fold.unary(new Kernel.Unary(u.op(), of, u.at()));
    }

    private Kernel.Expr binary(Op op, Kernel.Expr left, Kernel.Expr right, SourceSpan at) {
        if (op == Op.AND || op == Op.OR) {
            if (!left.type().equals(Type.BOOL) || !right.type().equals(Type.BOOL)) {
                throw wrong(at, (op == Op.AND ? "&&" : "||") + " joins two bools, not " + show(left.type()) + " and "
                        + show(right.type()));
            }
            return Fold.binary(new Kernel.Binary(op, left, right, at));
        }
        if (op == Op.SHIFT_LEFT || op == Op.SHIFT_RIGHT) {
            left = settle(left);
            if (!whole(left.type()) || !whole(right.type())) {
                throw wrong(at, "a shift is of a whole number by a whole number, not " + show(left.type()) + " by "
                        + show(right.type()));
            }
            // The amount as i32: core masks it, so the sign does not matter.
            Kernel.Expr by = right.type().equals(left.type()) ? right : loose(right)
                    ? as(right, left.type(), "a shift") : new Kernel.Bits(right, left.type(), right.at());
            return Fold.binary(new Kernel.Binary(op, left, by, at));
        }
        Pair sides = meet(left, right, at);
        Type type = sides.left().type();
        boolean fits = switch (op) {
            case ADD, SUB, MUL, DIV -> numeric(scalar(type));
            case MOD -> numeric(type);
            case BIT_AND, BIT_OR, BIT_XOR -> whole(type);
            case EQUAL, NOT_EQUAL -> numeric(type) || type.equals(Type.BOOL);
            default -> numeric(type);
        };
        if (!fits) {
            throw wrong(at, op.compareTo(Op.LESS) >= 0 ? "two of " + show(type) + " cannot be compared like this"
                    + (type instanceof Type.Vector ? ": say which lanes" : "")
                    : "there is no such arithmetic of " + show(type));
        }
        if ((op == Op.DIV || op == Op.MOD) && whole(type) && sides.right() instanceof Kernel.Const c
                && c.value().equals(0L)) {
            throw wrong(at, "this divides by zero");
        }
        return Fold.binary(new Kernel.Binary(op, sides.left(), sides.right(), at));
    }

    private record Pair(Kernel.Expr left, Kernel.Expr right) {
    }

    /** Two operands as one type: a loose number becomes the other's, a scalar is spread over the other's lanes. */
    private static Pair meet(Kernel.Expr left, Kernel.Expr right, SourceSpan at) {
        if (left.type() instanceof Type.Vector v && !(right.type() instanceof Type.Vector)) {
            return new Pair(left, spread(right, v, at));
        }
        if (right.type() instanceof Type.Vector v && !(left.type() instanceof Type.Vector)) {
            return new Pair(spread(left, v, at), right);
        }
        return same(left, right, at, "these");
    }

    private static Kernel.Expr spread(Kernel.Expr e, Type.Vector over, SourceSpan at) {
        if (loose(e)) {
            e = as(e, over.component(), "a lane");
        }
        if (!e.type().equals(over.component())) {
            throw wrong(at, "these are " + show(over) + " and " + show(e.type()) + ", which do not go together");
        }
        return new Kernel.Splat(e, over, e.at());
    }

    private static Pair same(Kernel.Expr left, Kernel.Expr right, SourceSpan at, String what) {
        if (loose(left) && !loose(right) && numeric(right.type())) {
            left = as(left, right.type(), "this");
        } else if (loose(right) && !loose(left) && numeric(left.type())) {
            right = as(right, left.type(), "this");
        }
        left = settle(left);
        right = settle(right);
        if (!left.type().equals(right.type())) {
            throw wrong(at, what + " are " + show(left.type()) + " and " + show(right.type())
                    + ", which do not go together" + hint(left.type(), right.type()));
        }
        return new Pair(left, right);
    }

    private static String hint(Type a, Type b) {
        return numeric(a) && numeric(b) ? ": say which, as in " + show(a) + "(...)" : "";
    }

   /** A whole number written out, which has not yet been told what type it is. */
    private static boolean loose(Kernel.Expr e) {
        return e.type().equals(LOOSE);
    }

    /** {@code e}, as an {@code i32} if nothing has said otherwise. */
    private static Kernel.Expr settle(Kernel.Expr e) {
        return loose(e) ? as(e, I32, "this") : e;
    }

    /** {@code e} where {@code wanted} is asked for. */
    private static Kernel.Expr as(Kernel.Expr e, Type wanted, String what) {
        if (e.type().equals(wanted)) {
            return e;
        }
        if (loose(e) && numeric(wanted)) {
            long n = (Long) ((Kernel.Const) e).value();
            if (wanted.equals(F32)) {
                return new Kernel.Const((double) n, F32, e.at());
            }
            if (wanted.equals(U32) && n < 0) {
                throw wrong(e.at(), "a u32 is not negative");
            }
            if (wanted.equals(I32) && (n < Integer.MIN_VALUE || n > Integer.MAX_VALUE)) {
                throw wrong(e.at(), "this does not fit an i32");
            }
            return new Kernel.Const(n, wanted, e.at());
        }
        throw wrong(e.at(), what + " is " + show(wanted) + ", and this is " + show(e.type())
                + (numeric(wanted) && numeric(e.type()) ? ": say " + show(wanted) + "(...) if it is meant" : ""));
    }

    private Kernel.Expr index(Syntax.Expr e, Type.Array of) {
        Kernel.Expr index = settle(expr(e));
        if (!whole(index.type())) {
            throw wrong(e.at(), "an element is chosen by a whole number, not " + show(index.type()));
        }
        if (index instanceof Kernel.Const c && ((Long) c.value() < 0 || (Long) c.value() >= of.length())) {
            throw wrong(e.at(), c.value() + " is outside an array of " + of.length());
        }
        return index;
    }

    private int member(Type of, Syntax.Dot d) {
        if (!(of instanceof Type.Struct s)) {
            throw wrong(d.at(), show(of) + " has no ." + d.member());
        }
        List<String> names = s.members().stream().map(Type.Struct.Member::name).toList();
        int index = names.indexOf(d.member());
        if (index < 0) {
            throw wrong(d.at(), s.name() + " has no member " + d.member() + ", only " + String.join(", ", names));
        }
        return index;
    }

    private static List<Integer> lanes(Syntax.Dot d, Type.Vector of) {
        for (String set : List.of("xyzw", "rgba")) {
            List<Integer> lanes = d.member().chars().mapToObj(set::indexOf).toList();
            if (!lanes.contains(-1)) {
                if (lanes.size() > 4 || lanes.stream().anyMatch(k -> k >= of.count())) {
                    throw wrong(d.at(), show(of) + " has no ." + d.member());
                }
                return lanes;
            }
        }
        throw wrong(d.at(), show(of) + " has no ." + d.member() + ": lanes are x, y, z, w or r, g, b, a");
    }

    private static Type laneType(List<Integer> lanes, Type.Vector of) {
        return lanes.size() == 1 ? of.component() : new Type.Vector(of.component(), lanes.size());
    }

    private Kernel.Expr call(Syntax.Call c) {
        Type made = types.get(c.name());
        if (made instanceof Type.Struct s) {
            return struct(c, s);
        }
        SourceSpan at = c.at();
        for (int k = 0; k < c.labels().size(); k++) {
            if (c.labels().get(k) != null) {
                throw wrong(c.arguments().get(k).at(), "only a struct is made with names");
            }
        }
        List<Kernel.Expr> arguments = new ArrayList<>();
        c.arguments().forEach(a -> arguments.add(expr(a)));
        if (made instanceof Type.Vector v) {
            return vector(v, arguments, at);
        }
        if (made != null) {
            count(c, 1);
            return cast(arguments.getFirst(), made, at);
        }
        Kernel.Callee callee = callees.get(c.name());
        if (callee != null) {
            count(c, callee.parameters().size());
            for (int k = 0; k < arguments.size(); k++) {
                String what = callee instanceof Kernel.Fn f ? c.name() + "'s " + f.formals().get(k).name()
                        : "argument " + (k + 1) + " of " + c.name();
                arguments.set(k, as(arguments.get(k), callee.parameters().get(k), what));
            }
            if (current != null) {
                calls.computeIfAbsent(current, x -> new java.util.LinkedHashSet<>()).add(callee);
            }
            return new Kernel.Call(callee, arguments, at);
        }
        if (LANES.containsKey(c.name())) {
            return Fold.math(byLane(c, LANES.get(c.name()), arguments));
        }
        if (VECTORS.containsKey(c.name())) {
            return byVector(c, VECTORS.get(c.name()), arguments);
        }
        if (OTHERS.contains(c.name())) {
            count(c, 1);
            Kernel.Expr of = c.name().equals("saturate") || c.name().equals("floatBits")
                    ? arguments.getFirst() : settle(arguments.getFirst());
            return switch (c.name()) {
                case "saturate" -> {
                    of = loose(of) ? as(of, F32, "saturate") : of;
                    floats(c, of);
                    yield new Kernel.Math(MathFn.CLAMP, List.of(of, level(0, of.type(), at), level(1, of.type(), at)),
                            of.type(), at);
                }
                case "sq" -> {
                    if (!numeric(scalar(of.type()))) {
                        throw wrong(at, "sq is of a number or a vector, not " + show(of.type()));
                    }
                    yield Fold.binary(new Kernel.Binary(Op.MUL, of, of, at));
                }
                case "floatBits" -> new Kernel.Bits(as(of, F32, "floatBits"), U32, at);
                default -> {
                    if (!whole(of.type())) {
                        throw wrong(at, "bitsFloat is of a whole number, not " + show(of.type()));
                    }
                    yield new Kernel.Bits(of, F32, at);
                }
            };
        }
        Set<String> all = new HashSet<>(callees.keySet());
        all.addAll(types.keySet());
        all.addAll(LANES.keySet());
        all.addAll(VECTORS.keySet());
        all.addAll(OTHERS);
        throw wrong(at, "there is no function '" + c.name() + "'" + near(c.name(), all));
    }

    private static Kernel.Expr level(double value, Type type, SourceSpan at) {
        Kernel.Expr one = new Kernel.Const(value, F32, at);
        return type instanceof Type.Vector ? new Kernel.Splat(one, type, at) : one;
    }

    private void count(Syntax.Call c, int wanted) {
        if (c.arguments().size() != wanted) {
            throw wrong(c.at(), c.name() + " takes " + wanted + (wanted == 1 ? " argument" : " arguments") + ", not "
                    + c.arguments().size());
        }
    }

    private static void floats(Syntax.Call c, Kernel.Expr of) {
        if (!scalar(of.type()).equals(F32)) {
            throw wrong(c.at(), c.name() + " is of floats, not " + show(of.type()));
        }
    }

    private Kernel.Math byLane(Syntax.Call c, MathFn fn, List<Kernel.Expr> arguments) {
        count(c, ARITY.getOrDefault(fn, 1));
        Type type = arguments.stream().map(Kernel.Expr::type).filter(t -> t instanceof Type.Vector).findFirst()
                .orElseGet(() -> arguments.stream().filter(a -> !loose(a)).findFirst().map(Kernel.Expr::type)
                        .orElse(WHOLE.contains(fn) ? I32 : F32));
        if (!scalar(type).equals(F32) && !(whole(type) && WHOLE.contains(fn))) {
            throw wrong(c.at(), c.name() + " is of floats" + (WHOLE.contains(fn) ? " or whole numbers" : "")
                    + ", not " + show(type));
        }
        if (fn == MathFn.ABS && type.equals(U32)) {
            throw wrong(c.at(), "a u32 is not negative, so has no abs");
        }
        List<Kernel.Expr> all = new ArrayList<>();
        for (Kernel.Expr a : arguments) {
            all.add(type instanceof Type.Vector v && !(a.type() instanceof Type.Vector) ? spread(a, v, c.at())
                    : as(a, type, "an argument of " + c.name() + " here"));
        }
        return new Kernel.Math(fn, all, type, c.at());
    }

    private Kernel.Expr byVector(Syntax.Call c, MathFn fn, List<Kernel.Expr> arguments) {
        count(c, fn == MathFn.LENGTH || fn == MathFn.NORMALIZE ? 1 : 2);
        Type type = arguments.getFirst().type();
        if (!(type instanceof Type.Vector v) || fn == MathFn.CROSS && v.count() != 3) {
            throw wrong(c.at(), c.name() + " is of " + (fn == MathFn.CROSS ? "vec3" : "vectors") + ", not "
                    + show(type));
        }
        if (arguments.size() == 2) {
            as(arguments.get(1), type, "the second argument of " + c.name());
        }
        boolean one = fn == MathFn.DOT || fn == MathFn.LENGTH || fn == MathFn.DISTANCE;
        return new Kernel.Math(fn, arguments, one ? v.component() : type, c.at());
    }

    private Kernel.Expr struct(Syntax.Call c, Type.Struct s) {
        Kernel.Expr[] parts = new Kernel.Expr[s.members().size()];
        for (int k = 0; k < c.arguments().size(); k++) {
            Syntax.Expr argument = c.arguments().get(k);
            String label = c.labels().get(k);
            if (label == null) {
                throw wrong(argument.at(), "a struct is made with its members named, as in " + s.name() + "("
                        + s.members().getFirst().name() + ": ...)");
            }
            int index = member(s, new Syntax.Dot(argument, label, argument.at()));
            if (parts[index] != null) {
                throw wrong(argument.at(), label + " is given twice");
            }
            parts[index] = as(expr(argument), s.members().get(index).type(), s.name() + "'s " + label);
        }
        List<String> missing = new ArrayList<>();
        for (int k = 0; k < parts.length; k++) {
            if (parts[k] == null) {
                missing.add(s.members().get(k).name());
            }
        }
        if (!missing.isEmpty()) {
            throw wrong(c.at(), s.name() + " also needs " + String.join(", ", missing));
        }
        return new Kernel.Make(List.of(parts), s, c.at());
    }

    private Kernel.Expr vector(Type.Vector v, List<Kernel.Expr> arguments, SourceSpan at) {
        List<Kernel.Expr> parts = new ArrayList<>();
        int lanes = 0;
        for (Kernel.Expr a : arguments) {
            if (a.type() instanceof Type.Vector part) {
                lanes += part.count();
                parts.add(a);
            } else {
                lanes++;
                parts.add(as(a, v.component(), "a lane"));
            }
        }
        if (parts.size() == 1 && lanes == 1) {
            return new Kernel.Splat(parts.getFirst(), v, at);
        }
        if (lanes != v.count()) {
            throw wrong(at, show(v) + " has " + v.count() + " lanes, and this gives " + lanes);
        }
        return parts.size() == 1 ? parts.getFirst() : new Kernel.Join(parts, v, at);
    }

    private Kernel.Expr cast(Kernel.Expr of, Type to, SourceSpan at) {
        if (of.type().equals(to)) {
            return of;
        }
        if (loose(of) && !to.equals(Type.BOOL)) {
            return as(of, to, "this");
        }
        if (to.equals(Type.BOOL) || !numeric(of.type()) && !of.type().equals(Type.BOOL)) {
            throw wrong(at, "there is no making " + show(to) + " of " + show(of.type())
                    + (to.equals(Type.BOOL) ? ": compare it" : ""));
        }
        return Fold.cast(new Kernel.Cast(of, to, at));
    }

    // --- names ---------------------------------------------------------------------------------------------------

    private void bind(Var v, SourceSpan at) {
        if (variable(v.name()) != null) {
            throw wrong(at, "there is already a '" + v.name() + "' here");
        }
        if (constants.containsKey(v.name())) {
            throw wrong(at, "'" + v.name() + "' is a constant's name");
        }
        scopes.peek().put(v.name(), v);
    }

    /** The variable of a name that is used. One whose declaration was wrong is no second mistake: that has been reported. */
    private Var known(String name) {
        Var v = variable(name);
        if (v != null && v.type() == null) {
            throw new Wrong(null, null);
        }
        return v;
    }

    private Var variable(String name) {
        for (Map<String, Var> scope : scopes) {
            Var v = scope.get(name);
            if (v != null) {
                return v;
            }
        }
        return null;
    }

    private Wrong unknown(Syntax.Name n) {
        Set<String> all = new HashSet<>(constants.keySet());
        scopes.forEach(s -> all.addAll(s.keySet()));
        return wrong(n.at(), "there is no '" + n.name() + "' here" + near(n.name(), all));
    }

    /** {@code ; did you mean 'x'?} where something is one or two letters off. */
    private static String near(String name, Set<String> names) {
        String best = null;
        int least = Math.min(3, name.length());
        for (String other : names.stream().sorted().toList()) {
            int d = apart(name, other);
            if (d < least) {
                least = d;
                best = other;
            }
        }
        return best == null ? "" : "; did you mean '" + best + "'?";
    }

    private static int apart(String a, String b) {
        int[] row = new int[b.length() + 1];
        for (int j = 0; j < row.length; j++) {
            row[j] = j;
        }
        for (int i = 1; i <= a.length(); i++) {
            int corner = row[0];
            row[0] = i;
            for (int j = 1; j <= b.length(); j++) {
                int above = row[j];
                row[j] = Math.min(Math.min(row[j], row[j - 1]) + 1,
                        corner + (Character.toLowerCase(a.charAt(i - 1)) == Character.toLowerCase(b.charAt(j - 1))
                                ? 0 : 1));
                corner = above;
            }
        }
        return row[b.length()];
    }

    // --- types ---------------------------------------------------------------------------------------------------

    static Type scalar(Type type) {
        return type instanceof Type.Vector v ? v.component() : type;
    }

    static boolean whole(Type type) {
        return type instanceof Type.Int;
    }

    private static boolean numeric(Type type) {
        return type instanceof Type.Int || type instanceof Type.Float;
    }

    /** A type as it is written. */
    static String show(Type type) {
        return switch (type) {
            case Type.Bool ignored -> "bool";
            case Type.Int i -> i.equals(LOOSE) ? "a whole number" : (i.signed() ? "i" : "u") + i.width();
            case Type.Float f -> "f" + f.width();
            case Type.Vector v -> "vec" + v.count();
            case Type.Array a -> "[" + show(a.element()) + "; " + a.length() + "]";
            case Type.Struct s -> s.name();
            default -> type.toString();
        };
    }

    // --- mistakes ------------------------------------------------------------------------------------------------

    /** A mistake on its way to the statement it is in; with no place, one already reported. */
    private static final class Wrong extends RuntimeException {
        private final transient SourceSpan at;

        Wrong(SourceSpan at, String message) {
            super(message, null, false, false);
            this.at = at;
        }
    }

    private static Wrong wrong(SourceSpan at, String message) {
        return new Wrong(at, message);
    }

    private void mistake(SourceSpan at, String message) {
        mistakes.add(new LangException.Diagnostic(at, message));
    }

    private void attempt(Runnable check) {
        try {
            check.run();
        } catch (Wrong w) {
            if (w.at != null) {
                mistake(w.at, w.getMessage());
            }
        }
    }
}
