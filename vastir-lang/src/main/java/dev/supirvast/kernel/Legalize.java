package dev.supirvast.kernel;

import dev.supirvast.kernel.Kernel.Callee;
import dev.supirvast.kernel.Kernel.Op;
import dev.supirvast.kernel.Kernel.Stmt;
import dev.supirvast.kernel.Kernel.Var;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/**
 * {@link Kernel} said in {@code core}: the one place where what the language has and {@code core} has not is spelled out.
 *
 * <ul>
 *   <li>A value used more than once is worked out once: {@code v.zyx}, a scalar over three lanes, {@code sq(x)}. What
 *       {@code core} would say twice goes into a variable first, since on the CPU twice is twice the time.
 *   <li>What must not be evaluated is not. {@code core}'s {@code &&} and its select evaluate everything; here a side that
 *       could cost something or fail goes under a branch.
 *   <li>A struct in a variable is its members, each in a variable of its own, so changing one leaves the others alone:
 *       a write to a part of a value copies the value on the CPU.
 *   <li>A loop is left by its condition. After an {@code if} that ends in {@code break} or {@code continue}, the rest of
 *       the body becomes its other branch, so most loops need no flag that says to do nothing more.
 * </ul>
 */
public final class Legalize {

    private static final Type.Float F32 = Type.float32();
    private static final Type.Int I32 = Type.int32();

    /** How many operations may be done for nothing rather than branch. */
    private static final int CHEAP = 8;

    /** A test as a function of its inputs: see {@link #test}. */
    public record TestCode(Function function, List<Claim> asserts, List<Agreement> agreements) {
    }

    /** An assert, and whether it reports two sides that were compared. */
    public record Claim(SourceSpan at, boolean sides) {
    }

    /** An agree: where its numbers start in the result, what each is called, and how near they must be. */
    public record Agreement(SourceSpan at, int from, List<String> names, double within) {
    }

    /** Where in a test's result: the assert that failed counted from 1, or 0; its two sides; then what must agree. */
    public static final int FAILED = 0;
    public static final int LEFT = 1;
    public static final int RIGHT = 2;
    public static final int AGREED = 3;

    /** Statements being written, each with the place it came from. */
    private static final class Out {
        final List<Statement> statements = new ArrayList<>();
        final List<SourceSpan> spans = new ArrayList<>();

        void add(Statement s, SourceSpan at) {
            statements.add(s);
            spans.add(at);
        }

        void addAll(Out other) {
            statements.addAll(other.statements);
            spans.addAll(other.spans);
        }

        Region region() {
            return new Region(statements, spans);
        }
    }

    /** Where a variable is: in one of {@code core}'s, or, a struct, member by member. */
    private sealed interface Held {
    }

    private record Whole(LocalVar variable) implements Held {
    }

    private record Members(Type.Struct type, List<Held> members) implements Held {
    }

    /** A loop being written: what ends it, and what ends this turn of it. */
    private static final class Loop {
        final LocalVar going = new LocalVar("going", Type.BOOL);
        final LocalVar skipping = new LocalVar("skipping", Type.BOOL);
        boolean asksSkipping;
    }

    private final Map<? extends Callee, Function> known;
    private final Map<Var, Expr> parameters = new IdentityHashMap<>();
    private final Map<Var, Held> variables = new IdentityHashMap<>();
    private final Map<String, LocalVar> tables = new HashMap<>();
    private final Out entry = new Out();
    private int temporaries;

    // Only in a test.
    private LocalVar result;
    private final List<Claim> claims = new ArrayList<>();
    private final List<Agreement> agreements = new ArrayList<>();
    private int numbers = AGREED;

    private Legalize(Map<? extends Callee, Function> known) {
        this.known = known;
    }

    /** {@code fn} in {@code core}, calling what {@code known} has for each callee it names. */
    public static Function function(Kernel.Fn fn, Map<? extends Callee, Function> known) {
        Legalize l = new Legalize(known);
        l.formals(fn.formals(), fn.at());
        Out body = new Out();
        l.block(fn.body(), null, body);
        return new Function(fn.name(), new Type.FunctionType(fn.returns(), fn.parameters()), l.whole(body));
    }

    /**
     * {@code test} as a function of its inputs that returns an array of floats: {@link #FAILED}, {@link #LEFT},
     * {@link #RIGHT}, and from {@link #AGREED} what the two backends must agree on.
     */
    public static TestCode test(Kernel.Test test, Map<? extends Callee, Function> known) {
        Legalize l = new Legalize(known);
        List<Var> formals = test.inputs().stream().map(Kernel.Input::variable).toList();
        l.formals(formals, test.at());
        int size = AGREED;
        for (Stmt s : test.body()) {
            size += s instanceof Kernel.Agree a ? names("", a.value().type()).size() : 0;
        }
        Type.Array type = new Type.Array(F32, size);
        l.result = new LocalVar("result", type);
        l.entry.add(new Statement.DeclareVar(l.result, new Expr.Zero(type)), test.at());
        Out body = new Out();
        l.block(test.body(), null, body);
        body.add(new Statement.Return(new Expr.Read(l.result)), test.at());
        Function function = new Function("test", new Type.FunctionType(type,
                formals.stream().map(Var::type).toList()), l.whole(body));
        return new TestCode(function, l.claims, l.agreements);
    }

    private void formals(List<Var> formals, SourceSpan at) {
        for (int k = 0; k < formals.size(); k++) {
            Var v = formals.get(k);
            Expr parameter = new Expr.Param(k, v.type());
            if (v.type() instanceof Type.Struct || v.type() instanceof Type.Array) {
                // A part chosen at run time is read from a variable, never from a value.
                variables.put(v, declare(v.name(), parameter, at, entry));
            } else {
                parameters.put(v, parameter);
            }
        }
    }

    private Region whole(Out body) {
        Out all = new Out();
        all.addAll(entry);
        all.addAll(body);
        return all.region();
    }

    // --- statements ----------------------------------------------------------------------------------------------

    /** Writes {@code body}; {@code loop} is the innermost loop about it, or null. */
    private void block(List<Stmt> body, Loop loop, Out out) {
        for (int k = 0; k < body.size(); k++) {
            Stmt s = body.get(k);
            List<Stmt> rest = body.subList(k + 1, body.size());
            if (!(s instanceof Kernel.If f) || rest.isEmpty() || !(leaves(f, true) || leaves(f, false))) {
                statement(s, loop, out);
                continue;
            }
            if (Kernel.ends(f.yes())) {
                branch(f, f.yes(), join(f.no(), rest), loop, out);
                return;
            }
            if (Kernel.ends(f.no())) {
                branch(f, join(f.yes(), rest), f.no(), loop, out);
                return;
            }
            statement(f, loop, out);
            Expr on = null;
            if (leaves(f, true)) {
                on = new Expr.Read(loop.going);
            }
            if (leaves(f, false)) {
                loop.asksSkipping = true;
                Expr not = new Expr.Unary(UnaryOp.LOGICAL_NOT, new Expr.Read(loop.skipping));
                on = on == null ? not : new Expr.Binary(BinaryOp.LOGICAL_AND, on, not);
            }
            Out after = new Out();
            block(rest, loop, after);
            out.add(new Statement.If(on, after.region(), Region.of()), f.at());
            return;
        }
    }

    private static List<Stmt> join(List<Stmt> a, List<Stmt> b) {
        List<Stmt> all = new ArrayList<>(a);
        all.addAll(b);
        return all;
    }

    /** Whether {@code s} may leave the loop about it ({@code broken}), or this turn of it. */
    private static boolean leaves(Stmt s, boolean broken) {
        return switch (s) {
            case Kernel.Break ignored -> broken;
            case Kernel.Continue ignored -> !broken;
            case Kernel.If f -> leaves(f.yes(), broken) || leaves(f.no(), broken);
            default -> false;  // a loop inside keeps its own
        };
    }

    private static boolean leaves(List<Stmt> body, boolean broken) {
        return body.stream().anyMatch(s -> leaves(s, broken));
    }

    private void branch(Kernel.If f, List<Stmt> yes, List<Stmt> no, Loop loop, Out out) {
        Expr condition = value(f.condition(), out);
        Out then = new Out();
        block(yes, loop, then);
        Out otherwise = new Out();
        block(no, loop, otherwise);
        out.add(new Statement.If(condition, then.region(), otherwise.region()), f.at());
    }

    private void statement(Stmt statement, Loop loop, Out out) {
        SourceSpan at = statement.at();
        switch (statement) {
            case Kernel.Declare d -> {
                variables.put(d.variable(), declare(d.variable().name(), value(d.value(), out), at, out));
            }
            case Kernel.Assign a -> assign(a, out);
            case Kernel.If f -> branch(f, f.yes(), f.no(), loop, out);
            case Kernel.While w -> loop(w.condition(), null, w.body(), at, out);
            case Kernel.For f -> {
                LocalVar counter = new LocalVar(f.counter().name(), f.counter().type());
                out.add(new Statement.DeclareVar(counter, value(f.from(), out)), at);
                variables.put(f.counter(), new Whole(counter));
                Expr end = once(value(f.to(), out), at, out);
                loop(null, new Counting(counter, end), f.body(), at, out);
            }
            case Kernel.Break ignored -> out.add(new Statement.Assign(loop.going, new Expr.ConstBool(false)), at);
            case Kernel.Continue ignored ->
                    out.add(new Statement.Assign(loop.skipping, new Expr.ConstBool(true)), at);
            case Kernel.Return r -> out.add(new Statement.Return(value(r.value(), out)), at);
            case Kernel.Discard ignored -> out.add(new Statement.Discard(), at);
            case Kernel.Assert a -> claim(a, out);
            case Kernel.Agree a -> {
                List<String> names = names("", a.value().type());
                agreements.add(new Agreement(at, numbers, names, a.within()));
                List<Expr> leaves = new ArrayList<>();
                leaves(held(declare("t" + ++temporaries, value(a.value(), out), at, out)), leaves);
                for (Expr leaf : leaves) {
                    report(numbers++, leaf, at, out);
                }
            }
        }
    }

    /** A {@code for}'s own part of its loop. */
    private record Counting(LocalVar counter, Expr end) {
    }

    private void loop(Kernel.Expr asked, Counting counting, List<Stmt> statements, SourceSpan at, Out out) {
        Loop loop = new Loop();
        boolean breaks = leaves(statements, true);
        Out before = new Out();
        Expr condition = counting == null ? value(asked, before)
                : new Expr.Binary(BinaryOp.LESS_THAN, new Expr.Read(counting.counter()), counting.end());
        boolean simple = before.statements.isEmpty() && (!breaks || counting != null || cheap(asked));

        Out body = new Out();
        block(statements, loop, body);
        if (counting != null) {
            Expr one = new Expr.ConstInt((Type.Int) counting.counter().type(), 1);
            body.add(new Statement.Assign(counting.counter(),
                    new Expr.Binary(BinaryOp.ADD, new Expr.Read(counting.counter()), one)), at);
        }
        Region turn = without(body.region(), loop.asksSkipping ? null : loop.skipping);
        if (loop.asksSkipping) {
            out.add(new Statement.DeclareVar(loop.skipping, new Expr.ConstBool(false)), at);
            Out fresh = new Out();
            fresh.add(new Statement.Assign(loop.skipping, new Expr.ConstBool(false)), at);
            fresh.statements.addAll(turn.statements());
            fresh.spans.addAll(turn.spans());
            turn = fresh.region();
        }
        if (breaks || !simple) {
            out.add(new Statement.DeclareVar(loop.going, new Expr.ConstBool(true)), at);
        }
        Expr going = new Expr.Read(loop.going);
        if (simple) {
            out.add(new Statement.While(breaks ? new Expr.Binary(BinaryOp.LOGICAL_AND, going, condition) : condition,
                    turn), at);
        } else {
            before.add(new Statement.If(condition, turn,
                    new Region(List.of(new Statement.Assign(loop.going, new Expr.ConstBool(false))), List.of(at))), at);
            out.add(new Statement.While(going, before.region()), at);
        }
    }

    /** {@code region} without what it assigns to {@code variable}, which nobody reads. */
    private static Region without(Region region, LocalVar variable) {
        if (variable == null) {
            return region;
        }
        Out out = new Out();
        for (int k = 0; k < region.statements().size(); k++) {
            Statement s = region.statements().get(k);
            if (s instanceof Statement.Assign a && a.variable() == variable) {
                continue;
            }
            out.add(s instanceof Statement.If f ? new Statement.If(f.condition(), without(f.thenRegion(), variable),
                    without(f.elseRegion(), variable)) : s, region.span(k));
        }
        return out.region();
    }

    private void assign(Kernel.Assign a, Out out) {
        SourceSpan at = a.at();
        Kernel.Place place = a.place();
        List<Expr> path = new ArrayList<>();
        for (Kernel.Step step : place.path()) {
            path.add(once(value(step.index(), out), at, out));
        }
        Expr value = value(a.value(), out);
        Held held = within(variables.get(place.root()), path);
        if (held instanceof Members members) {
            // Every part is worked out before any is changed: the value may be made of what it replaces.
            set(members, held(declare("t" + ++temporaries, value, at, out)), at, out);
            return;
        }
        LocalVar root = ((Whole) held).variable();
        Expr now = path.isEmpty() ? new Expr.Read(root) : new Expr.ReadElement(root, path);
        if (!place.lanes().isEmpty()) {
            Expr old = once(now, at, out);
            Expr lanes = a.op() == null ? value
                    : new Expr.Binary(core(a.op()), swizzle(old, place.lanes(), place.type()), value);
            lanes = once(lanes, at, out);
            List<Expr> all = new ArrayList<>();
            for (int k = 0; k < ((Type.Vector) old.type()).count(); k++) {
                int given = place.lanes().indexOf(k);
                all.add(given < 0 ? new Expr.VectorExtract(old, k)
                        : place.lanes().size() == 1 ? lanes : new Expr.VectorExtract(lanes, given));
            }
            value = new Expr.VectorConstruct((Type.Vector) old.type(), all);
        } else if (a.op() != null) {
            value = new Expr.Binary(core(a.op()), now, value);
        }
        out.add(path.isEmpty() ? new Statement.Assign(root, value) : new Statement.AssignElement(root, path, value), at);
    }

    /** A variable called {@code name}, in as many parts as it has, holding {@code value}. */
    private Held declare(String name, Expr value, SourceSpan at, Out out) {
        if (value.type() instanceof Type.Struct s) {
            Expr from = value instanceof Expr.Composite ? value : once(value, at, out);
            List<Held> members = new ArrayList<>();
            for (int k = 0; k < s.members().size(); k++) {
                members.add(declare(name + "_" + s.members().get(k).name(), take(from, k), at, out));
            }
            return new Members(s, members);
        }
        LocalVar variable = new LocalVar(name, value.type());
        out.add(new Statement.DeclareVar(variable, value), at);
        return new Whole(variable);
    }

    private static void set(Held held, Expr value, SourceSpan at, Out out) {
        switch (held) {
            case Whole w -> out.add(new Statement.Assign(w.variable(), value), at);
            case Members m -> {
                for (int k = 0; k < m.members().size(); k++) {
                    set(m.members().get(k), take(value, k), at, out);
                }
            }
        }
    }

    private static Expr held(Held held) {
        return switch (held) {
            case Whole w -> new Expr.Read(w.variable());
            case Members m -> new Expr.Composite(m.type(), m.members().stream().map(Legalize::held).toList());
        };
    }

    /** What {@code path} leads to in {@code held}; the steps that choose a variable are taken off the path. */
    private static Held within(Held held, List<Expr> path) {
        while (held instanceof Members m && !path.isEmpty()) {
            held = m.members().get((int) ((Expr.ConstInt) path.removeFirst()).value());
        }
        return held;
    }

    /** Part {@code index} of a struct or an array. */
    private static Expr take(Expr composite, int index) {
        return composite instanceof Expr.Composite c ? c.parts().get(index) : new Expr.Extract(composite, index);
    }

    // --- tests ---------------------------------------------------------------------------------------------------

    private void claim(Kernel.Assert a, Out out) {
        SourceSpan at = a.at();
        boolean sides = a.condition() instanceof Kernel.Binary b && b.op().compareTo(Op.LESS) >= 0
                && b.op() != Op.AND && b.op() != Op.OR && !b.left().type().equals(Type.BOOL);
        claims.add(new Claim(at, sides));
        int number = claims.size();
        Expr left = null;
        Expr right = null;
        Expr holds;
        if (sides) {
            Kernel.Binary b = (Kernel.Binary) a.condition();
            left = once(value(b.left(), out), at, out);
            right = once(value(b.right(), out), at, out);
            holds = compare(b.op(), left, right);
        } else {
            holds = value(a.condition(), out);
        }
        Out failed = new Out();
        report(FAILED, new Expr.ConstFloat(F32, number), at, failed);
        if (sides) {
            report(LEFT, number(left), at, failed);
            report(RIGHT, number(right), at, failed);
        }
        failed.add(new Statement.Return(new Expr.Read(result)), at);
        out.add(new Statement.If(new Expr.Unary(UnaryOp.LOGICAL_NOT, holds), failed.region(), Region.of()), at);
    }

    private void report(int slot, Expr number, SourceSpan at, Out out) {
        out.add(new Statement.AssignElement(result, List.of(new Expr.ConstInt(I32, slot)), number), at);
    }

    private static Expr number(Expr e) {
        return e.type() instanceof Type.Int ? new Expr.Convert(e, F32)
                : e.type() instanceof Type.Bool
                ? new Expr.Select(e, new Expr.ConstFloat(F32, 1), new Expr.ConstFloat(F32, 0)) : e;
    }

    /** Every number in a value, in order, as floats. */
    private static void leaves(Expr e, List<Expr> out) {
        switch (e.type()) {
            case Type.Vector v -> {
                for (int k = 0; k < v.count(); k++) {
                    out.add(new Expr.VectorExtract(e, k));
                }
            }
            case Type.Struct s -> {
                for (int k = 0; k < s.members().size(); k++) {
                    leaves(take(e, k), out);
                }
            }
            case Type.Array a -> {
                for (int k = 0; k < a.length(); k++) {
                    leaves(new Expr.Extract(e, k), out);
                }
            }
            default -> out.add(number(e));
        }
    }

    /** What {@link #leaves(Expr, List)}'s numbers are called. */
    private static List<String> names(String prefix, Type type) {
        List<String> out = new ArrayList<>();
        switch (type) {
            case Type.Vector v -> {
                for (int k = 0; k < v.count(); k++) {
                    out.add(prefix + "." + "xyzw".charAt(k));
                }
            }
            case Type.Struct s -> s.members().forEach(m -> out.addAll(names(prefix + "." + m.name(), m.type())));
            case Type.Array a -> {
                for (int k = 0; k < a.length(); k++) {
                    out.addAll(names(prefix + "[" + k + "]", a.element()));
                }
            }
            default -> out.add(prefix);
        }
        return out;
    }

    // --- expressions ---------------------------------------------------------------------------------------------

    /** {@code e} in {@code core}; what has to be done before it can be said goes to {@code out}. */
    private Expr value(Kernel.Expr e, Out out) {
        SourceSpan at = e.at();
        return switch (e) {
            case Kernel.Const c -> constant(c);
            case Kernel.Local l -> {
                Expr parameter = parameters.get(l.variable());
                yield parameter != null ? parameter : held(variables.get(l.variable()));
            }
            case Kernel.Table t -> new Expr.Read(table(t));
            case Kernel.Unary u -> new Expr.Unary(switch (u.op()) {
                case NEGATE -> UnaryOp.NEGATE;
                case NOT -> UnaryOp.LOGICAL_NOT;
                case COMPLEMENT -> UnaryOp.NOT;
            }, value(u.operand(), out));
            case Kernel.Binary b -> binary(b, out);
            case Kernel.Splat s -> {
                Expr scalar = once(value(s.scalar(), out), at, out);
                yield new Expr.VectorConstruct((Type.Vector) s.type(),
                        Collections.nCopies(((Type.Vector) s.type()).count(), scalar));
            }
            case Kernel.Swizzle s -> {
                Expr vector = value(s.vector(), out);
                yield s.lanes().size() == 1 ? lane(vector, s.lanes().getFirst())
                        : swizzle(once(vector, at, out), s.lanes(), s.type());
            }
            case Kernel.Join j -> {
                List<Expr> lanes = new ArrayList<>();
                for (Kernel.Expr part : j.parts()) {
                    Expr p = value(part, out);
                    if (p.type() instanceof Type.Vector v) {
                        p = once(p, at, out);
                        for (int k = 0; k < v.count(); k++) {
                            lanes.add(lane(p, k));
                        }
                    } else {
                        lanes.add(p);
                    }
                }
                yield new Expr.VectorConstruct(j.type(), lanes);
            }
            case Kernel.Member m -> part(m, out);
            case Kernel.Index i -> part(i, out);
            case Kernel.Make m -> {
                List<Expr> parts = new ArrayList<>();
                m.parts().forEach(p -> parts.add(value(p, out)));
                yield new Expr.Composite(m.type(), parts);
            }
            case Kernel.Fill f -> {
                if (f.value() instanceof Kernel.Const c && (c.value().equals(0.0) || c.value().equals(0L)
                        || c.value().equals(false))) {
                    yield new Expr.Zero(f.type());
                }
                yield new Expr.Composite(f.type(), Collections.nCopies(f.type().length(),
                        once(value(f.value(), out), at, out)));
            }
            case Kernel.Cast c -> {
                Expr of = value(c.value(), out);
                if (of.type() instanceof Type.Bool) {
                    yield new Expr.Select(of, one(c.type(), 1), one(c.type(), 0));
                }
                yield of.type() instanceof Type.Int && c.type() instanceof Type.Int
                        ? new Expr.Bitcast(of, c.type()) : new Expr.Convert(of, c.type());
            }
            case Kernel.Bits b -> new Expr.Bitcast(value(b.value(), out), b.type());
            case Kernel.Math m -> math(m, out);
            case Kernel.Call c -> {
                Function callee = known.get(c.callee());
                if (callee == null) {
                    throw new IllegalStateException(at + ": nothing was given for " + c.callee().name());
                }
                List<Expr> arguments = new ArrayList<>();
                c.arguments().forEach(a -> arguments.add(value(a, out)));
                yield new Expr.Call(callee, arguments);
            }
            case Kernel.Choose c -> {
                Expr condition = value(c.condition(), out);
                if (cheap(c.yes()) && cheap(c.no())) {
                    yield new Expr.Select(condition, value(c.yes(), out), value(c.no(), out));
                }
                LocalVar chosen = new LocalVar("t" + ++temporaries, c.type());
                out.add(new Statement.DeclareVar(chosen, new Expr.Zero(c.type())), at);
                Out yes = new Out();
                yes.add(new Statement.Assign(chosen, value(c.yes(), yes)), c.yes().at());
                Out no = new Out();
                no.add(new Statement.Assign(chosen, value(c.no(), no)), c.no().at());
                out.add(new Statement.If(condition, yes.region(), no.region()), at);
                yield new Expr.Read(chosen);
            }
        };
    }

    private static Expr constant(Kernel.Const c) {
        return switch (c.value()) {
            case Double d -> new Expr.ConstFloat((Type.Float) c.type(), d);
            case Long n -> new Expr.ConstInt((Type.Int) c.type(), n);
            case Boolean b -> new Expr.ConstBool(b);
            default -> throw new IllegalStateException("not a constant: " + c.value());
        };
    }

    private static Expr one(Type type, int value) {
        return type instanceof Type.Int i ? new Expr.ConstInt(i, value) : new Expr.ConstFloat((Type.Float) type, value);
    }

    private LocalVar table(Kernel.Table t) {
        LocalVar variable = tables.get(t.name());
        if (variable == null) {
            variable = new LocalVar(t.name(), t.type());
            Expr value = value(t.value(), entry);
            entry.add(new Statement.DeclareVar(variable, value), t.at());
            tables.put(t.name(), variable);
        }
        return variable;
    }

    /** {@code e} as something that can be said more than once for nothing: itself, or a variable holding it. */
    private Expr once(Expr e, SourceSpan at, Out out) {
        if (free(e)) {
            return e;
        }
        LocalVar variable = new LocalVar("t" + ++temporaries, e.type());
        out.add(new Statement.DeclareVar(variable, e), at);
        return new Expr.Read(variable);
    }

    private static boolean free(Expr e) {
        return e instanceof Expr.Read || e instanceof Expr.Param || e instanceof Expr.ConstFloat
                || e instanceof Expr.ConstInt || e instanceof Expr.ConstBool
                || e instanceof Expr.VectorExtract x && free(x.vector());
    }

    private static Expr lane(Expr vector, int lane) {
        return vector instanceof Expr.VectorConstruct c ? c.components().get(lane)
                : new Expr.VectorExtract(vector, lane);
    }

    private static Expr swizzle(Expr vector, List<Integer> lanes, Type type) {
        if (lanes.size() == 1) {
            return lane(vector, lanes.getFirst());
        }
        return new Expr.VectorConstruct((Type.Vector) type, lanes.stream().map(k -> lane(vector, k)).toList());
    }

    /** A part of a part of something, down to the variable it is in, or a variable made to hold it. */
    private Expr part(Kernel.Expr e, Out out) {
        List<Expr> path = new ArrayList<>();
        Kernel.Expr root = e;
        boolean settled = true;
        while (true) {
            if (root instanceof Kernel.Member m) {
                path.addFirst(new Expr.ConstInt(I32, m.index()));
                root = m.struct();
            } else if (root instanceof Kernel.Index i) {
                Expr index = value(i.index(), out);
                settled &= index instanceof Expr.ConstInt;
                path.addFirst(index);
                root = i.array();
            } else {
                break;
            }
        }
        Held held = root instanceof Kernel.Local l ? variables.get(l.variable())
                : root instanceof Kernel.Table t ? new Whole(table(t)) : null;
        if (held == null) {
            Expr whole = value(root, out);
            if (settled) {
                for (Expr step : path) {
                    whole = take(whole, (int) ((Expr.ConstInt) step).value());
                }
                return whole;
            }
            held = declare("t" + ++temporaries, whole, e.at(), out);
        }
        held = within(held, path);
        return path.isEmpty() ? held(held) : new Expr.ReadElement(((Whole) held).variable(), path);
    }

    private Expr binary(Kernel.Binary b, Out out) {
        if (b.op() == Op.AND || b.op() == Op.OR) {
            Expr left = value(b.left(), out);
            BinaryOp op = b.op() == Op.AND ? BinaryOp.LOGICAL_AND : BinaryOp.LOGICAL_OR;
            if (cheap(b.right())) {
                return new Expr.Binary(op, left, value(b.right(), out));
            }
            LocalVar both = new LocalVar("t" + ++temporaries, Type.BOOL);
            out.add(new Statement.DeclareVar(both, left), b.at());
            Expr open = new Expr.Read(both);
            Out on = new Out();
            on.add(new Statement.Assign(both, value(b.right(), on)), b.right().at());
            out.add(new Statement.If(b.op() == Op.AND ? open : new Expr.Unary(UnaryOp.LOGICAL_NOT, open), on.region(),
                    Region.of()), b.at());
            return new Expr.Read(both);
        }
        Expr left = value(b.left(), out);
        boolean itself = b.left() == b.right();
        if (itself) {
            left = once(left, b.at(), out);
        }
        Expr right = itself ? left : value(b.right(), out);
        if (b.op().compareTo(Op.LESS) < 0) {
            return new Expr.Binary(core(b.op()), left, right);
        }
        boolean twice = left.type() instanceof Type.Bool
                || left.type() instanceof Type.Float && (b.op() == Op.LESS_EQUAL || b.op() == Op.GREATER_EQUAL);
        return twice ? compare(b.op(), once(left, b.at(), out), once(right, b.at(), out))
                : compare(b.op(), left, right);
    }

    /**
     * As written, with a NaN on either side only {@code !=} holds, and so it is on the CPU. A GPU driver may take it that
     * there are none, and NVIDIA's does: {@code x != x} is false there. To ask whether something is a number, look at
     * its bits.
     */
    private static Expr compare(Op op, Expr a, Expr b) {
        boolean floats = a.type() instanceof Type.Float;
        return switch (op) {
            case LESS -> new Expr.Binary(BinaryOp.LESS_THAN, a, b);
            case GREATER -> new Expr.Binary(BinaryOp.GREATER_THAN, a, b);
            case LESS_EQUAL -> floats
                    ? new Expr.Binary(BinaryOp.LOGICAL_OR, compare(Op.LESS, a, b), compare(Op.EQUAL, a, b))
                    : not(compare(Op.GREATER, a, b));
            case GREATER_EQUAL -> floats
                    ? new Expr.Binary(BinaryOp.LOGICAL_OR, compare(Op.GREATER, a, b), compare(Op.EQUAL, a, b))
                    : not(compare(Op.LESS, a, b));
            case EQUAL -> a.type() instanceof Type.Bool
                    ? new Expr.Binary(BinaryOp.LOGICAL_OR, new Expr.Binary(BinaryOp.LOGICAL_AND, a, b),
                    new Expr.Binary(BinaryOp.LOGICAL_AND, not(a), not(b)))
                    : new Expr.Binary(BinaryOp.EQUAL, a, b);
            case NOT_EQUAL -> not(compare(Op.EQUAL, a, b));
            default -> throw new IllegalStateException(op + " compares nothing");
        };
    }

    private static Expr not(Expr e) {
        return new Expr.Unary(UnaryOp.LOGICAL_NOT, e);
    }

    private static BinaryOp core(Op op) {
        return switch (op) {
            case ADD -> BinaryOp.ADD;
            case SUB -> BinaryOp.SUB;
            case MUL -> BinaryOp.MUL;
            case DIV -> BinaryOp.DIV;
            case MOD -> BinaryOp.MOD;
            case BIT_AND -> BinaryOp.BIT_AND;
            case BIT_OR -> BinaryOp.BIT_OR;
            case BIT_XOR -> BinaryOp.BIT_XOR;
            case SHIFT_LEFT -> BinaryOp.SHIFT_LEFT;
            case SHIFT_RIGHT -> BinaryOp.SHIFT_RIGHT;
            default -> throw new IllegalStateException(op + " is not arithmetic");
        };
    }

    private Expr math(Kernel.Math m, Out out) {
        List<Expr> arguments = new ArrayList<>();
        m.arguments().forEach(a -> arguments.add(value(a, out)));
        if (!(m.type() instanceof Type.Int)) {
            return new Expr.MathCall(m.fn(), m.type(), arguments);
        }
        // The library core has is of floats; the few that are of integers too are a choice between two values.
        arguments.replaceAll(a -> once(a, m.at(), out));
        Expr x = arguments.getFirst();
        return switch (m.fn()) {
            case MIN -> least(x, arguments.get(1));
            case MAX -> most(x, arguments.get(1));
            case CLAMP -> least(once(most(x, arguments.get(1)), m.at(), out), arguments.get(2));
            case ABS -> new Expr.Select(compare(Op.LESS, x, one(x.type(), 0)), new Expr.Unary(UnaryOp.NEGATE, x), x);
            default -> throw new IllegalStateException(m.fn() + " is not of integers");
        };
    }

    private static Expr least(Expr a, Expr b) {
        return new Expr.Select(compare(Op.LESS, b, a), b, a);
    }

    private static Expr most(Expr a, Expr b) {
        return new Expr.Select(compare(Op.LESS, a, b), b, a);
    }

    // --- what may be evaluated for nothing -----------------------------------------------------------------------

    /** Whether {@code e} cannot fail and costs less than the branch that would avoid it. */
    private static boolean cheap(Kernel.Expr e) {
        return cost(e) <= CHEAP;
    }

    private static int cost(Kernel.Expr e) {
        return switch (e) {
            case Kernel.Const ignored -> 0;
            case Kernel.Local ignored -> 0;
            case Kernel.Table ignored -> CHEAP + 1;
            case Kernel.Unary u -> 1 + cost(u.operand());
            case Kernel.Binary b -> (b.op() == Op.DIV || b.op() == Op.MOD) && b.type() instanceof Type.Int
                    && !(b.right() instanceof Kernel.Const) ? CHEAP + 1  // it may divide by zero
                    : 1 + cost(b.left()) + (b.left() == b.right() ? 0 : cost(b.right()));
            case Kernel.Splat s -> cost(s.scalar());
            case Kernel.Swizzle s -> cost(s.vector());
            case Kernel.Join j -> j.parts().stream().mapToInt(Legalize::cost).sum();
            case Kernel.Member m -> cost(m.struct());
            case Kernel.Index i -> i.index() instanceof Kernel.Const ? cost(i.array()) : CHEAP + 1;
            case Kernel.Make ignored -> CHEAP + 1;
            case Kernel.Fill ignored -> CHEAP + 1;
            case Kernel.Cast c -> 1 + cost(c.value());
            case Kernel.Bits b -> cost(b.value());
            case Kernel.Math m -> switch (m.fn()) {
                case MIN, MAX, CLAMP, ABS, SIGN, FLOOR, CEIL, STEP ->
                        1 + m.arguments().stream().mapToInt(Legalize::cost).sum();
                default -> CHEAP + 1;
            };
            case Kernel.Call ignored -> CHEAP + 1;
            case Kernel.Choose c -> 1 + cost(c.condition()) + cost(c.yes()) + cost(c.no());
        };
    }
}
