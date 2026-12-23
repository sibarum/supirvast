package dev.supirvast.vastir.opt;

import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.Uniformity;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.UnaryOperator;

/**
 * Branch fusion: the two sides of a divergent {@code if} become one sequence, so the invocations that took
 * either side run the work the sides share together instead of one after the other.
 *
 * <p>On a GPU the invocations of a subgroup run in lockstep. When they disagree about a branch, the subgroup runs
 * the {@code then} side with the {@code else} invocations masked off, then the {@code else} side with the others
 * masked off, and pays for both. When the two sides do much the same thing — the same store with a different
 * value, the same arithmetic on different operands — that is paid twice for nothing. This pass lines the two
 * sides up and merges what matches:
 *
 * <pre>
 *   if (c) { a = x * 2;  out[i] = a + 1; }        bool k = c;
 *   else   { b = y * 2;  out[i] = b + 1; }   →    a = (k ? x : y) * 2;
 *                                                 out[i] = a + 1;
 * </pre>
 *
 * <ol>
 *   <li><b>Which branches.</b> An {@code if} whose condition {@link Uniformity} says can differ between
 *       invocations (one that cannot never splits a subgroup), whose sides hold no return, result store, barrier
 *       or subgroup operation at any depth. A side may hold a nested {@code if} or loop; it is never merged with
 *       anything, only kept under its own side's guard. Nested branches are fused first, from the inside out.</li>
 *   <li><b>The condition, once.</b> It is stored in a new local before anything else, because a side may write
 *       memory or a variable the condition reads.</li>
 *   <li><b>Alignment.</b> The two sides' statements are aligned as two sequences are (Needleman–Wunsch), keeping
 *       each side's order. Two statements may pair when they are the same kind with the same target — an
 *       assignment to the same variable, a store to the same buffer or array, an atomic of the same operation on
 *       the same buffer, the same output — or are declarations of two variables each used only inside its own
 *       side, which become one variable.</li>
 *   <li><b>Merging a pair.</b> Its expressions are anti-unified: what the two have in common is kept, and every
 *       place they differ becomes {@code Select(k, then, else)}. Each invocation then computes exactly what its
 *       own side computed.</li>
 *   <li><b>The rest.</b> Statements with no partner stay under the condition: those between two merged
 *       statements become one {@code if (k) { … } else { … }}, so the order within each side is kept, and the
 *       order between sides never mattered because no invocation runs both.</li>
 * </ol>
 *
 * <p><b>What a select may hold.</b> A select evaluates both of its values in every invocation, so each value
 * put into one is evaluated in invocations that would never have evaluated it. Only values that are safe to
 * compute anywhere go there: not a buffer, workgroup-memory or texture read (its index may be out of range on the
 * other side), not a call, not an integer division or remainder (the CPU throws on a zero divisor), and no read of
 * a variable that some invocations may not have set yet — on the CPU that is a {@code null}. A pair that would
 * need any of these in a select stays unmerged. What the two sides share is evaluated by each invocation with its
 * own operands, as before, so none of this limits it.
 *
 * <p><b>Whether it pays.</b> Each merged pair saves the statement's work once over, weighed roughly by what it
 * costs on a GPU (a memory access or a texture sample far more than an add), and costs one select per difference.
 * A pair is merged only when that is not a loss, and a branch is rewritten only when its pairs save something,
 * or when every statement found a partner, so that no branch is left at all.
 *
 * <p>Exact: a select never rounds and the operations are the ones the sides had, so the fused program computes
 * bit for bit what the original did, on both backends.
 */
public final class BranchFusion {

    private static final int SELECT_COST = 1;

    private final Uniformity uniformity;
    private final Map<LocalVar, Integer> references;
    /** Where each statement, given or written here, was written: kept by identity, as statements are values. */
    private final Map<Statement, SourceSpan> spans = new IdentityHashMap<>();

    private BranchFusion(Function function) {
        this.uniformity = Uniformity.of(function);
        this.references = new IdentityHashMap<>();
        countReferences(function.body(), references);
        collectSpans(function.body());
    }

    /** {@code function} with every divergent branch it can fuse fused; the function itself if there is none. */
    public static Function apply(Function function) {
        BranchFusion fusion = new BranchFusion(function);
        Set<LocalVar> definite = Collections.newSetFromMap(new IdentityHashMap<>());
        List<Statement> body = fusion.region(function.body().statements(), definite);
        return body.equals(function.body().statements())
                ? function
                : new Function(function.name(), function.signature(), fusion.spanned(body));
    }

    // --- walking ---------------------------------------------------------------------------------------------

    /**
     * Rewrites a region, inner branches first.
     *
     * @param definite the variables every invocation has set before the region starts; extended in place by its
     *                 declarations as the walk passes them
     */
    private List<Statement> region(List<Statement> statements, Set<LocalVar> definite) {
        List<Statement> out = new ArrayList<>(statements.size());
        for (Statement statement : statements) {
            switch (statement) {
                case Statement.If f -> {
                    List<Statement> thenSide = region(f.thenRegion().statements(), copy(definite));
                    List<Statement> elseSide = region(f.elseRegion().statements(), copy(definite));
                    List<Statement> fused = fuse(f, thenSide, elseSide, definite);
                    if (fused != null) {
                        out.addAll(fused);
                    } else if (thenSide.equals(f.thenRegion().statements())
                            && elseSide.equals(f.elseRegion().statements())) {
                        out.add(f);
                    } else {
                        out.add(from(new Statement.If(f.condition(), spanned(thenSide), spanned(elseSide)), f));
                    }
                }
                case Statement.While w -> {
                    List<Statement> body = region(w.body().statements(), copy(definite));
                    out.add(body.equals(w.body().statements()) ? w
                            : from(new Statement.While(w.condition(), spanned(body)), w));
                }
                case Statement.DeclareVar d -> {
                    out.add(d);
                    definite.add(d.variable());
                }
                default -> out.add(statement);
            }
        }
        return out;
    }

    private static Set<LocalVar> copy(Set<LocalVar> set) {
        Set<LocalVar> copy = Collections.newSetFromMap(new IdentityHashMap<>());
        copy.addAll(set);
        return copy;
    }

    // --- one branch -------------------------------------------------------------------------------------------

    /** The statements that replace {@code f}, or null to keep it a branch. */
    private List<Statement> fuse(Statement.If f, List<Statement> thenSide, List<Statement> elseSide,
            Set<LocalVar> definite) {
        if (!uniformity.diverges(f) || thenSide.isEmpty() || elseSide.isEmpty()
                || !fusible(thenSide) || !fusible(elseSide)) {
            return null;
        }
        Map<LocalVar, Integer> inThen = new IdentityHashMap<>();
        Map<LocalVar, Integer> inElse = new IdentityHashMap<>();
        countReferences(f.thenRegion(), inThen);
        countReferences(f.elseRegion(), inElse);
        Sides sides = new Sides(inThen, inElse);

        LocalVar condition = new LocalVar("branch_condition", Type.BOOL);
        Expr k = new Expr.Read(condition);

        // Align, scoring each pair as if the variables each side declares for itself were already one.
        int n = thenSide.size();
        int m = elseSide.size();
        long[][] best = new long[n + 1][m + 1];
        for (int i = 1; i <= n; i++) {
            for (int j = 1; j <= m; j++) {
                long value = best[i - 1][j - 1];
                Cost cost = new Cost();
                Statement merged = merge(thenSide.get(i - 1), elseSide.get(j - 1), k, sides, definite, cost, true);
                long pair = merged != null && cost.saving() >= 0 ? 2L * cost.saving() + 1 : Long.MIN_VALUE;
                long matched = pair == Long.MIN_VALUE ? Long.MIN_VALUE : value + pair;
                best[i][j] = Math.max(matched, Math.max(best[i - 1][j], best[i][j - 1]));
            }
        }
        List<int[]> pairs = new ArrayList<>();
        for (int i = n, j = m; i > 0 && j > 0; ) {
            if (best[i][j] == best[i - 1][j]) {
                i--;
            } else if (best[i][j] == best[i][j - 1]) {
                j--;
            } else {
                pairs.add(0, new int[] {i - 1, j - 1});
                i--;
                j--;
            }
        }
        if (pairs.isEmpty()) {
            return null;
        }

        // Build, renaming as declarations merge; a pair that no longer merges joins the unmatched.
        Set<LocalVar> known = copy(definite);
        Map<LocalVar, LocalVar> renamed = new IdentityHashMap<>();
        List<Statement> out = new ArrayList<>();
        out.add(from(new Statement.DeclareVar(condition, f.condition()), f));
        known.add(condition);
        List<Statement> pendingThen = new ArrayList<>();
        List<Statement> pendingElse = new ArrayList<>();
        long saving = 0;
        int merges = 0;
        int ti = 0;
        int ei = 0;
        for (int[] pair : pairs) {
            while (ti < pair[0]) {
                pendingThen.add(thenSide.get(ti++));
            }
            while (ei < pair[1]) {
                pendingElse.add(renamed(elseSide.get(ei++), renamed));
            }
            Statement thenStatement = thenSide.get(ti++);
            Statement elseStatement = renamed(elseSide.get(ei++), renamed);
            Cost cost = new Cost();
            Statement merged = merge(thenStatement, elseStatement, k, sides, known, cost, false);
            if (merged == null || cost.saving() < 0) {
                pendingThen.add(thenStatement);
                pendingElse.add(elseStatement);
                continue;
            }
            flush(out, k, pendingThen, pendingElse, f);
            if (merged instanceof Statement.DeclareVar d) {
                Statement.DeclareVar elseDeclaration = (Statement.DeclareVar) elseStatement;
                if (elseDeclaration.variable() != d.variable()) {
                    renamed.put(elseDeclaration.variable(), d.variable());
                }
                known.add(d.variable());
            }
            out.add(from(merged, thenStatement));
            saving += cost.saving();
            merges++;
        }
        while (ti < n) {
            pendingThen.add(thenSide.get(ti++));
        }
        while (ei < m) {
            pendingElse.add(renamed(elseSide.get(ei++), renamed));
        }
        boolean branchless = pendingThen.isEmpty() && pendingElse.isEmpty() && out.stream()
                .noneMatch(s -> s instanceof Statement.If);
        flush(out, k, pendingThen, pendingElse, f);
        if (merges == 0 || (saving <= 0 && !branchless)) {
            return null;
        }
        return out;
    }

    private void flush(List<Statement> out, Expr k, List<Statement> thenSide, List<Statement> elseSide,
            Statement.If branch) {
        if (!thenSide.isEmpty() || !elseSide.isEmpty()) {
            out.add(from(new Statement.If(k, spanned(thenSide), spanned(elseSide)), branch));
            thenSide.clear();
            elseSide.clear();
        }
    }

    /** Whether a side holds nothing that ends or synchronises invocations, at any depth. */
    private static boolean fusible(List<Statement> statements) {
        for (Statement statement : statements) {
            boolean ok = switch (statement) {
                case Statement.Return ignored -> false;
                case Statement.ReturnVoid ignored -> false;
                case Statement.Discard ignored -> false;
                case Statement.StoreResult ignored -> false;
                case Statement.Barrier ignored -> false;
                case Statement.SubgroupArithmetic ignored -> false;
                case Statement.SubgroupShuffle ignored -> false;
                case Statement.SubgroupVote ignored -> false;
                case Statement.If f -> fusible(f.thenRegion().statements()) && fusible(f.elseRegion().statements());
                case Statement.While w -> fusible(w.body().statements());
                default -> true;
            };
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    // --- pairs ------------------------------------------------------------------------------------------------

    /** Which variables each side of the branch has to itself: declared there, and named nowhere else. */
    private final class Sides {
        private final Map<LocalVar, Integer> inThen;
        private final Map<LocalVar, Integer> inElse;

        Sides(Map<LocalVar, Integer> inThen, Map<LocalVar, Integer> inElse) {
            this.inThen = inThen;
            this.inElse = inElse;
        }

        boolean thenOwns(LocalVar variable) {
            return owns(inThen, variable);
        }

        boolean elseOwns(LocalVar variable) {
            return owns(inElse, variable);
        }

        private boolean owns(Map<LocalVar, Integer> side, LocalVar variable) {
            // A variable the pass made itself (an inner branch's condition) is named only where it was made.
            return side.getOrDefault(variable, 0).equals(references.getOrDefault(variable, side.getOrDefault(variable, 0)));
        }
    }

    /** The work a merge saves and the selects it adds. */
    private static final class Cost {
        long shared;
        long selects;

        long saving() {
            return shared - selects * SELECT_COST;
        }
    }

    /**
     * One statement doing what {@code a} did in the invocations that took the {@code then} side and what {@code b}
     * did in the others, or null if the two cannot be one.
     *
     * @param optimistic while aligning: read two variables the sides each own as one, as they will be if their
     *                   declarations pair; the build checks it for real
     */
    private Statement merge(Statement a, Statement b, Expr k, Sides sides, Set<LocalVar> known, Cost cost,
            boolean optimistic) {
        Unifier u = new Unifier(k, sides, known, cost, optimistic);
        return switch (a) {
            case Statement.Assign x when b instanceof Statement.Assign y && x.variable() == y.variable() -> {
                Expr value = u.unify(x.value(), y.value());
                cost.shared += 1;
                yield value == null ? null : new Statement.Assign(x.variable(), value);
            }
            case Statement.DeclareVar x when b instanceof Statement.DeclareVar y
                    && (x.variable() == y.variable() || (x.variable().type().equals(y.variable().type())
                            && sides.thenOwns(x.variable()) && sides.elseOwns(y.variable()))) -> {
                Expr value = u.unify(x.initializer(), y.initializer());
                cost.shared += 1;
                yield value == null ? null : new Statement.DeclareVar(x.variable(), value);
            }
            case Statement.BufferStore x when b instanceof Statement.BufferStore y && x.buffer().equals(y.buffer()) -> {
                Expr index = u.unify(x.index(), y.index());
                Expr value = index == null ? null : u.unify(x.value(), y.value());
                cost.shared += 4;
                yield value == null ? null : new Statement.BufferStore(x.buffer(), index, value);
            }
            case Statement.SharedStore x when b instanceof Statement.SharedStore y && x.array().equals(y.array()) -> {
                Expr index = u.unify(x.index(), y.index());
                Expr value = index == null ? null : u.unify(x.value(), y.value());
                cost.shared += 4;
                yield value == null ? null : new Statement.SharedStore(x.array(), index, value);
            }
            case Statement.BuiltinWrite x when b instanceof Statement.BuiltinWrite y && x.builtin() == y.builtin() -> {
                Expr value = u.unify(x.value(), y.value());
                cost.shared += 1;
                yield value == null ? null : new Statement.BuiltinWrite(x.builtin(), value);
            }
            case Statement.InterfaceWrite x when b instanceof Statement.InterfaceWrite y
                    && x.variable().equals(y.variable()) -> {
                Expr value = u.unify(x.value(), y.value());
                cost.shared += 1;
                yield value == null ? null : new Statement.InterfaceWrite(x.variable(), value);
            }
            case Statement.AtomicUpdate x when b instanceof Statement.AtomicUpdate y && x.op() == y.op()
                    && x.buffer().equals(y.buffer()) && x.previous() == y.previous() -> {
                Expr index = u.unify(x.index(), y.index());
                Expr value = index == null ? null : u.unify(x.value(), y.value());
                cost.shared += 8;
                yield value == null ? null : new Statement.AtomicUpdate(x.previous(), x.op(), x.buffer(), index, value);
            }
            case Statement.SharedAtomicUpdate x when b instanceof Statement.SharedAtomicUpdate y && x.op() == y.op()
                    && x.array().equals(y.array()) && x.previous() == y.previous() -> {
                Expr index = u.unify(x.index(), y.index());
                Expr value = index == null ? null : u.unify(x.value(), y.value());
                cost.shared += 8;
                yield value == null ? null
                        : new Statement.SharedAtomicUpdate(x.previous(), x.op(), x.array(), index, value);
            }
            default -> null;
        };
    }

    /** Anti-unification of two expressions under the condition {@code k}. */
    private static final class Unifier {
        private final Expr k;
        private final Sides sides;
        private final Set<LocalVar> known;
        private final Cost cost;
        private final boolean optimistic;

        Unifier(Expr k, Sides sides, Set<LocalVar> known, Cost cost, boolean optimistic) {
            this.k = k;
            this.sides = sides;
            this.known = known;
            this.cost = cost;
            this.optimistic = optimistic;
        }

        Expr unify(Expr a, Expr b) {
            if (!a.type().equals(b.type())) {
                return null;
            }
            if (a.equals(b)) {
                cost.shared += weight(a);
                return a;
            }
            if (optimistic && a instanceof Expr.Read x && b instanceof Expr.Read y
                    && sides.thenOwns(x.variable()) && sides.elseOwns(y.variable())) {
                return a;
            }
            long shared = cost.shared;
            long selects = cost.selects;
            Expr common = common(a, b);
            if (common != null) {
                return common;
            }
            cost.shared = shared;
            cost.selects = selects;
            if (safeAnywhere(a) && safeAnywhere(b)) {
                cost.selects++;
                return new Expr.Select(k, a, b);
            }
            return null;
        }

        /** The two as one node over unified operands, if they are the same operation. */
        private Expr common(Expr a, Expr b) {
            Expr result = switch (a) {
                case Expr.Binary x when b instanceof Expr.Binary y && x.op() == y.op() -> {
                    Expr lhs = unify(x.lhs(), y.lhs());
                    Expr rhs = lhs == null ? null : unify(x.rhs(), y.rhs());
                    yield rhs == null ? null : new Expr.Binary(x.op(), lhs, rhs);
                }
                case Expr.Unary x when b instanceof Expr.Unary y && x.op() == y.op() -> {
                    Expr operand = unify(x.operand(), y.operand());
                    yield operand == null ? null : new Expr.Unary(x.op(), operand);
                }
                case Expr.Convert x when b instanceof Expr.Convert y -> {
                    Expr operand = unify(x.operand(), y.operand());
                    yield operand == null ? null : new Expr.Convert(operand, x.type());
                }
                case Expr.Bitcast x when b instanceof Expr.Bitcast y -> {
                    Expr operand = unify(x.operand(), y.operand());
                    yield operand == null ? null : new Expr.Bitcast(operand, x.type());
                }
                case Expr.Select x when b instanceof Expr.Select y -> {
                    Expr condition = unify(x.condition(), y.condition());
                    Expr ifTrue = condition == null ? null : unify(x.ifTrue(), y.ifTrue());
                    Expr ifFalse = ifTrue == null ? null : unify(x.ifFalse(), y.ifFalse());
                    yield ifFalse == null ? null : new Expr.Select(condition, ifTrue, ifFalse);
                }
                case Expr.VectorConstruct x when b instanceof Expr.VectorConstruct y -> {
                    List<Expr> components = unifyAll(x.components(), y.components());
                    yield components == null ? null : new Expr.VectorConstruct(x.type(), components);
                }
                case Expr.VectorExtract x when b instanceof Expr.VectorExtract y && x.index() == y.index() -> {
                    Expr vector = unify(x.vector(), y.vector());
                    yield vector == null ? null : new Expr.VectorExtract(vector, x.index());
                }
                case Expr.MathCall x when b instanceof Expr.MathCall y && x.fn() == y.fn() -> {
                    List<Expr> args = unifyAll(x.args(), y.args());
                    yield args == null ? null : new Expr.MathCall(x.fn(), x.type(), args);
                }
                case Expr.MatrixTimesVector x when b instanceof Expr.MatrixTimesVector y -> {
                    Expr matrix = unify(x.matrix(), y.matrix());
                    Expr vector = matrix == null ? null : unify(x.vector(), y.vector());
                    yield vector == null ? null : new Expr.MatrixTimesVector(matrix, vector);
                }
                // Shared, so each invocation reads at its own side's index: no select holds the read itself.
                case Expr.BufferLoad x when b instanceof Expr.BufferLoad y && x.buffer().equals(y.buffer()) -> {
                    Expr index = unify(x.index(), y.index());
                    yield index == null ? null : new Expr.BufferLoad(x.buffer(), index);
                }
                case Expr.SharedLoad x when b instanceof Expr.SharedLoad y && x.array().equals(y.array()) -> {
                    Expr index = unify(x.index(), y.index());
                    yield index == null ? null : new Expr.SharedLoad(x.array(), index);
                }
                case Expr.SampleTexture x when b instanceof Expr.SampleTexture y && x.texture().equals(y.texture())
                        && (x.lod() == null) == (y.lod() == null) -> {
                    Expr uv = unify(x.uv(), y.uv());
                    if (uv == null) {
                        yield null;
                    }
                    if (x.lod() == null) {
                        yield new Expr.SampleTexture(x.texture(), uv);
                    }
                    Expr lod = unify(x.lod(), y.lod());
                    yield lod == null ? null : new Expr.SampleTexture(x.texture(), uv, lod);
                }
                case Expr.Call x when b instanceof Expr.Call y && x.callee() == y.callee() -> {
                    List<Expr> arguments = unifyAll(x.arguments(), y.arguments());
                    yield arguments == null ? null : new Expr.Call(x.callee(), arguments);
                }
                default -> null;
            };
            if (result != null) {
                cost.shared += ownWeight(a);
            }
            return result;
        }

        private List<Expr> unifyAll(List<Expr> a, List<Expr> b) {
            if (a.size() != b.size()) {
                return null;
            }
            List<Expr> out = new ArrayList<>(a.size());
            for (int i = 0; i < a.size(); i++) {
                Expr e = unify(a.get(i), b.get(i));
                if (e == null) {
                    return null;
                }
                out.add(e);
            }
            return out;
        }

        /** Whether evaluating {@code e} in an invocation that would not have is harmless. */
        private boolean safeAnywhere(Expr e) {
            return switch (e) {
                case Expr.BufferLoad ignored -> false;
                case Expr.SharedLoad ignored -> false;
                case Expr.SampleTexture ignored -> false;
                case Expr.Call ignored -> false;
                case Expr.Read r -> known.contains(r.variable());
                // An index computed at run time may be in range only on the side that read it.
                case Expr.ReadElement r -> known.contains(r.variable())
                        && r.path().stream().allMatch(step -> step instanceof Expr.ConstInt);
                case Expr.Binary b when (b.op() == BinaryOp.DIV || b.op() == BinaryOp.MOD) && isInteger(b.type()) ->
                        false;
                default -> children(e).stream().allMatch(this::safeAnywhere);
            };
        }

        private static boolean isInteger(Type type) {
            return type instanceof Type.Int || (type instanceof Type.Vector v && v.component() instanceof Type.Int);
        }
    }

    // --- costs -----------------------------------------------------------------------------------------------

    /** A rough GPU cost of {@code e}'s own operation, not counting its operands. */
    private static long ownWeight(Expr e) {
        return switch (e) {
            case Expr.SampleTexture ignored -> 16;
            case Expr.Call ignored -> 8;
            case Expr.BufferLoad ignored -> 4;
            case Expr.SharedLoad ignored -> 4;
            case Expr.MathCall ignored -> 4;
            case Expr.MatrixTimesVector ignored -> 4;
            case Expr.Binary ignored -> 1;
            case Expr.Unary ignored -> 1;
            case Expr.Convert ignored -> 1;
            case Expr.Bitcast ignored -> 1;
            case Expr.Select ignored -> 1;
            case Expr.VectorConstruct ignored -> 1;
            case Expr.VectorExtract ignored -> 1;
            case Expr.Composite ignored -> 1;
            case Expr.Extract ignored -> 1;
            case Expr.ReadElement ignored -> 1;
            default -> 0;   // constants, variables, indices, inputs: already in a register
        };
    }

    private static long weight(Expr e) {
        long sum = ownWeight(e);
        for (Expr child : children(e)) {
            sum += weight(child);
        }
        return sum;
    }

    // --- expression and statement plumbing --------------------------------------------------------------------

    private static List<Expr> children(Expr e) {
        return switch (e) {
            case Expr.SharedLoad l -> List.of(l.index());
            case Expr.BufferLoad l -> List.of(l.index());
            case Expr.Binary b -> List.of(b.lhs(), b.rhs());
            case Expr.Bitcast b -> List.of(b.operand());
            case Expr.Convert c -> List.of(c.operand());
            case Expr.Unary u -> List.of(u.operand());
            case Expr.Select s -> List.of(s.condition(), s.ifTrue(), s.ifFalse());
            case Expr.VectorConstruct v -> v.components();
            case Expr.VectorExtract v -> List.of(v.vector());
            case Expr.Call c -> c.arguments();
            case Expr.MatrixTimesVector m -> List.of(m.matrix(), m.vector());
            case Expr.SampleTexture s -> s.operands();
            case Expr.MathCall m -> m.args();
            case Expr.Composite c -> c.parts();
            case Expr.Extract x -> List.of(x.composite());
            case Expr.ReadElement r -> r.path();
            case Expr.Zero ignored -> List.of();
            case Expr.ConstInt ignored -> List.of();
            case Expr.ConstFloat ignored -> List.of();
            case Expr.ConstBool ignored -> List.of();
            case Expr.Read ignored -> List.of();
            case Expr.InvocationId ignored -> List.of();
            case Expr.LocalInvocationId ignored -> List.of();
            case Expr.WorkgroupId ignored -> List.of();
            case Expr.InvocationCount ignored -> List.of();
            case Expr.SubgroupInvocationId ignored -> List.of();
            case Expr.SubgroupSize ignored -> List.of();
            case Expr.BuiltinRead ignored -> List.of();
            case Expr.InterfaceRead ignored -> List.of();
            case Expr.Param ignored -> List.of();
            case Expr.PushConstantRead ignored -> List.of();
        };
    }

    private static Expr mapChildren(Expr e, UnaryOperator<Expr> f) {
        return switch (e) {
            case Expr.SharedLoad l -> new Expr.SharedLoad(l.array(), f.apply(l.index()));
            case Expr.BufferLoad l -> new Expr.BufferLoad(l.buffer(), f.apply(l.index()));
            case Expr.Binary b -> new Expr.Binary(b.op(), f.apply(b.lhs()), f.apply(b.rhs()));
            case Expr.Bitcast b -> new Expr.Bitcast(f.apply(b.operand()), b.type());
            case Expr.Convert c -> new Expr.Convert(f.apply(c.operand()), c.type());
            case Expr.Unary u -> new Expr.Unary(u.op(), f.apply(u.operand()));
            case Expr.Select s -> new Expr.Select(f.apply(s.condition()), f.apply(s.ifTrue()), f.apply(s.ifFalse()));
            case Expr.VectorConstruct v -> new Expr.VectorConstruct(v.type(), v.components().stream().map(f).toList());
            case Expr.VectorExtract v -> new Expr.VectorExtract(f.apply(v.vector()), v.index());
            case Expr.Call c -> new Expr.Call(c.callee(), c.arguments().stream().map(f).toList());
            case Expr.MatrixTimesVector m -> new Expr.MatrixTimesVector(f.apply(m.matrix()), f.apply(m.vector()));
            case Expr.SampleTexture s -> new Expr.SampleTexture(s.texture(), f.apply(s.uv()),
                    s.lod() == null ? null : f.apply(s.lod()));
            case Expr.MathCall m -> new Expr.MathCall(m.fn(), m.type(), m.args().stream().map(f).toList());
            case Expr.Composite c -> new Expr.Composite(c.type(), c.parts().stream().map(f).toList());
            case Expr.Extract x -> new Expr.Extract(f.apply(x.composite()), x.index());
            case Expr.ReadElement r -> new Expr.ReadElement(r.variable(), r.path().stream().map(f).toList());
            default -> e;   // no operands
        };
    }

    private static Expr rename(Expr e, Map<LocalVar, LocalVar> renamed) {
        if (renamed.isEmpty()) {
            return e;
        }
        if (e instanceof Expr.Read r) {
            LocalVar to = renamed.get(r.variable());
            return to == null ? e : new Expr.Read(to);
        }
        if (e instanceof Expr.ReadElement r) {
            return new Expr.ReadElement(rename(r.variable(), renamed),
                    r.path().stream().map(step -> rename(step, renamed)).toList());
        }
        return mapChildren(e, child -> rename(child, renamed));
    }

    private static LocalVar rename(LocalVar variable, Map<LocalVar, LocalVar> renamed) {
        return variable == null ? null : renamed.getOrDefault(variable, variable);
    }

    private static Region rename(Region region, Map<LocalVar, LocalVar> renamed) {
        return new Region(region.statements().stream().map(s -> rename(s, renamed)).toList(), region.spans());
    }

    // --- spans ------------------------------------------------------------------------------------------------

    private void collectSpans(Region region) {
        for (int i = 0; i < region.statements().size(); i++) {
            Statement s = region.statements().get(i);
            if (region.span(i) != null) {
                spans.put(s, region.span(i));
            }
            switch (s) {
                case Statement.If f -> {
                    collectSpans(f.thenRegion());
                    collectSpans(f.elseRegion());
                }
                case Statement.While w -> collectSpans(w.body());
                default -> { }
            }
        }
    }

    /** {@code derived}, written where {@code origin} was: a statement made from another takes its span. */
    private Statement from(Statement derived, Statement origin) {
        SourceSpan span = spans.get(origin);
        if (span != null) {
            spans.putIfAbsent(derived, span);
        }
        return derived;
    }

    /** {@link #rename}, keeping the span. */
    private Statement renamed(Statement s, Map<LocalVar, LocalVar> renamed) {
        return from(rename(s, renamed), s);
    }

    /** A region of {@code statements}, each with the span it was written at. */
    private Region spanned(List<Statement> statements) {
        List<SourceSpan> of = new ArrayList<>(statements.size());
        for (Statement s : statements) {
            of.add(spans.get(s));
        }
        return new Region(statements, of);
    }

    private static Statement rename(Statement s, Map<LocalVar, LocalVar> m) {
        if (m.isEmpty()) {
            return s;
        }
        return switch (s) {
            case Statement.ReturnVoid r -> r;
            case Statement.Discard d -> d;
            case Statement.Barrier b -> b;
            case Statement.Return r -> new Statement.Return(r.value() == null ? null : rename(r.value(), m));
            case Statement.StoreResult r -> new Statement.StoreResult(rename(r.value(), m));
            case Statement.BufferStore b ->
                    new Statement.BufferStore(b.buffer(), rename(b.index(), m), rename(b.value(), m));
            case Statement.SharedStore b ->
                    new Statement.SharedStore(b.array(), rename(b.index(), m), rename(b.value(), m));
            case Statement.BuiltinWrite w -> new Statement.BuiltinWrite(w.builtin(), rename(w.value(), m));
            case Statement.InterfaceWrite w -> new Statement.InterfaceWrite(w.variable(), rename(w.value(), m));
            case Statement.DeclareVar d -> new Statement.DeclareVar(rename(d.variable(), m), rename(d.initializer(), m));
            case Statement.Assign a -> new Statement.Assign(rename(a.variable(), m), rename(a.value(), m));
            case Statement.AssignElement a -> new Statement.AssignElement(rename(a.variable(), m),
                    a.path().stream().map(step -> rename(step, m)).toList(), rename(a.value(), m));
            case Statement.If f -> new Statement.If(rename(f.condition(), m), rename(f.thenRegion(), m),
                    rename(f.elseRegion(), m));
            case Statement.While w -> new Statement.While(rename(w.condition(), m), rename(w.body(), m));
            case Statement.AtomicUpdate a -> new Statement.AtomicUpdate(rename(a.previous(), m), a.op(), a.buffer(),
                    rename(a.index(), m), rename(a.value(), m));
            case Statement.AtomicCompareExchange a -> new Statement.AtomicCompareExchange(rename(a.previous(), m),
                    a.buffer(), rename(a.index(), m), rename(a.expected(), m), rename(a.desired(), m));
            case Statement.SharedAtomicUpdate a -> new Statement.SharedAtomicUpdate(rename(a.previous(), m), a.op(),
                    a.array(), rename(a.index(), m), rename(a.value(), m));
            case Statement.SharedAtomicCompareExchange a -> new Statement.SharedAtomicCompareExchange(
                    rename(a.previous(), m), a.array(), rename(a.index(), m), rename(a.expected(), m),
                    rename(a.desired(), m));
            case Statement.SubgroupArithmetic g -> new Statement.SubgroupArithmetic(rename(g.result(), m), g.op(),
                    g.scan(), rename(g.value(), m));
            case Statement.SubgroupShuffle g -> new Statement.SubgroupShuffle(rename(g.result(), m), g.kind(),
                    rename(g.value(), m), rename(g.lane(), m));
            case Statement.SubgroupVote g -> new Statement.SubgroupVote(rename(g.result(), m), g.kind(),
                    rename(g.value(), m));
        };
    }

    /** Adds to {@code counts} how many times each variable is named in {@code region}, at any depth. */
    private static void countReferences(Region region, Map<LocalVar, Integer> counts) {
        for (Statement s : region.statements()) {
            switch (s) {
                case Statement.Return r -> count(r.value(), counts);
                case Statement.StoreResult r -> count(r.value(), counts);
                case Statement.BufferStore b -> { count(b.index(), counts); count(b.value(), counts); }
                case Statement.SharedStore b -> { count(b.index(), counts); count(b.value(), counts); }
                case Statement.BuiltinWrite w -> count(w.value(), counts);
                case Statement.InterfaceWrite w -> count(w.value(), counts);
                case Statement.DeclareVar d -> { name(d.variable(), counts); count(d.initializer(), counts); }
                case Statement.Assign a -> { name(a.variable(), counts); count(a.value(), counts); }
                case Statement.AssignElement a -> {
                    name(a.variable(), counts);
                    a.path().forEach(step -> count(step, counts));
                    count(a.value(), counts);
                }
                case Statement.If f -> {
                    count(f.condition(), counts);
                    countReferences(f.thenRegion(), counts);
                    countReferences(f.elseRegion(), counts);
                }
                case Statement.While w -> { count(w.condition(), counts); countReferences(w.body(), counts); }
                case Statement.AtomicUpdate a -> {
                    name(a.previous(), counts);
                    count(a.index(), counts);
                    count(a.value(), counts);
                }
                case Statement.AtomicCompareExchange a -> {
                    name(a.previous(), counts);
                    count(a.index(), counts);
                    count(a.expected(), counts);
                    count(a.desired(), counts);
                }
                case Statement.SharedAtomicUpdate a -> {
                    name(a.previous(), counts);
                    count(a.index(), counts);
                    count(a.value(), counts);
                }
                case Statement.SharedAtomicCompareExchange a -> {
                    name(a.previous(), counts);
                    count(a.index(), counts);
                    count(a.expected(), counts);
                    count(a.desired(), counts);
                }
                case Statement.SubgroupArithmetic g -> { name(g.result(), counts); count(g.value(), counts); }
                case Statement.SubgroupShuffle g -> {
                    name(g.result(), counts);
                    count(g.value(), counts);
                    count(g.lane(), counts);
                }
                case Statement.SubgroupVote g -> { name(g.result(), counts); count(g.value(), counts); }
                case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
                case Statement.Barrier ignored -> { }
            }
        }
    }

    private static void count(Expr e, Map<LocalVar, Integer> counts) {
        if (e == null) {
            return;
        }
        if (e instanceof Expr.Read r) {
            name(r.variable(), counts);
        }
        if (e instanceof Expr.ReadElement r) {
            name(r.variable(), counts);
        }
        for (Expr child : children(e)) {
            count(child, counts);
        }
    }

    private static void name(LocalVar variable, Map<LocalVar, Integer> counts) {
        if (variable != null) {
            counts.merge(variable, 1, Integer::sum);
        }
    }
}
