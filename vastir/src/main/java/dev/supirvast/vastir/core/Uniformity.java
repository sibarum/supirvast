package dev.supirvast.vastir.core;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Set;

/**
 * Which values and which control flow in a function are the same for every invocation of a workgroup, decided
 * conservatively from the IR's structure. What {@link Barriers} checks barriers against, and what a pass that
 * melds the two sides of a branch asks before it does: a branch on a uniform condition never splits a subgroup,
 * so there is nothing to meld.
 *
 * <ul>
 *   <li>A value is uniform if it is a constant, the {@link Expr.WorkgroupId}, the {@link Expr.InvocationCount},
 *       the {@link Expr.SubgroupSize}, a push constant, a parameter, a local variable only ever assigned uniform
 *       values in uniform control flow, or an operation on uniform values. Anything read from memory is not —
 *       another invocation may have written it — and neither is any invocation index, nor what a call returns.</li>
 *   <li>Control flow is uniform at the top of the function, inside an {@code if} or {@code while} whose condition
 *       is uniform and which is itself in uniform control flow, and nowhere after a return taken in non-uniform
 *       control flow, since the invocations that took it never reach what follows.</li>
 * </ul>
 *
 * <p>Conservative in the usual direction: what this calls uniform is, and what it does not may still be. Uniform
 * over the workgroup is stronger than over a subgroup, so a condition that is not uniform here may still agree
 * across each subgroup (one computed from the subgroup's index, say); that costs a meld nothing but its benefit.
 *
 * <p>Two places it is optimistic, both safe for the uses it has: a parameter is taken as uniform, because the
 * analysis sees one function and only an entry point, which has none, may hold a barrier; and the variable sets
 * are not flow-sensitive, so a variable is non-uniform everywhere once any assignment to it is. For a callee,
 * then, a condition on a parameter its caller made per invocation reads as uniform, and is not melded.
 */
public final class Uniformity {

    /**
     * How control reaches one statement.
     *
     * @param uniform           whether every invocation of the workgroup reaches it together
     * @param afterReturn       whether it is non-uniform because some invocations may already have returned
     * @param condition         otherwise, the condition that made it non-uniform (null when uniform)
     */
    record Control(boolean uniform, boolean afterReturn, Expr condition) {
    }

    private final Set<LocalVar> nonUniform = Collections.newSetFromMap(new IdentityHashMap<>());
    private final Map<Statement, Control> control = new IdentityHashMap<>();

    private Uniformity() {
    }

    /** Analyses {@code function}. */
    public static Uniformity of(Function function) {
        Uniformity uniformity = new Uniformity();
        // Marking a variable non-uniform can make an earlier condition non-uniform, which can mark further
        // variables; iterate to the fixpoint before recording anything. Terminates: the set only grows.
        int before;
        do {
            before = uniformity.nonUniform.size();
            uniformity.new Walk(false).region(function.body(), true, null);
        } while (uniformity.nonUniform.size() != before);
        uniformity.new Walk(true).region(function.body(), true, null);
        return uniformity;
    }

    /** Whether {@code expr} has the same value in every invocation of the workgroup that evaluates it. */
    public boolean uniform(Expr expr) {
        return switch (expr) {
            case Expr.ConstInt ignored -> true;
            case Expr.ConstFloat ignored -> true;
            case Expr.ConstBool ignored -> true;
            case Expr.WorkgroupId ignored -> true;
            case Expr.InvocationCount ignored -> true;
            case Expr.SubgroupSize ignored -> true;
            case Expr.PushConstantRead ignored -> true;
            case Expr.Param ignored -> true;
            case Expr.Read r -> uniform(r.variable());
            case Expr.Binary b -> uniform(b.lhs()) && uniform(b.rhs());
            case Expr.Unary u -> uniform(u.operand());
            case Expr.Select s -> uniform(s.condition()) && uniform(s.ifTrue()) && uniform(s.ifFalse());
            case Expr.Bitcast b -> uniform(b.operand());
            case Expr.Convert c -> uniform(c.operand());
            case Expr.VectorConstruct v -> v.components().stream().allMatch(this::uniform);
            case Expr.VectorExtract v -> uniform(v.vector());
            case Expr.Composite c -> c.parts().stream().allMatch(this::uniform);
            case Expr.Extract e -> uniform(e.composite());
            case Expr.Zero ignored -> true;
            case Expr.ReadElement r -> uniform(r.variable()) && r.path().stream().allMatch(this::uniform);
            case Expr.MathCall m -> m.args().stream().allMatch(this::uniform);
            case Expr.MatrixTimesVector m -> uniform(m.matrix()) && uniform(m.vector());
            // Per invocation by definition, or read from memory another invocation may have written.
            case Expr.InvocationId ignored -> false;
            case Expr.LocalInvocationId ignored -> false;
            case Expr.SubgroupInvocationId ignored -> false;
            case Expr.BufferLoad ignored -> false;
            case Expr.SharedLoad ignored -> false;
            case Expr.BuiltinRead ignored -> false;
            case Expr.InterfaceRead ignored -> false;
            case Expr.SampleTexture ignored -> false;
            // A callee could read memory; not worth proving otherwise until a kernel needs it.
            case Expr.Call ignored -> false;
        };
    }

    /** Whether {@code variable} holds the same value in every invocation wherever it is read. */
    public boolean uniform(LocalVar variable) {
        return !nonUniform.contains(variable);
    }

    /**
     * Whether every invocation of the workgroup reaches {@code statement} together.
     *
     * @throws IllegalArgumentException if {@code statement} is not in the analysed function
     */
    public boolean uniformControl(Statement statement) {
        return control(statement).uniform();
    }

    /** Whether the invocations reaching {@code branch} may take different sides of it. */
    public boolean diverges(Statement.If branch) {
        return !uniform(branch.condition());
    }

    /** Whether the invocations reaching {@code loop} may run it a different number of times. */
    public boolean diverges(Statement.While loop) {
        return !uniform(loop.condition());
    }

    Control control(Statement statement) {
        Control found = control.get(statement);
        if (found == null) {
            throw new IllegalArgumentException("not a statement of the analysed function: " + statement);
        }
        return found;
    }

    private final class Walk {
        private final boolean record;
        private boolean diverged;   // some invocations may have returned before this point

        Walk(boolean record) {
            this.record = record;
        }

        /**
         * @param uniformControl whether control flow reaching this region is uniform
         * @param why            the condition that made it non-uniform (null if uniform)
         */
        void region(Region region, boolean uniformControl, Expr why) {
            for (Statement statement : region.statements()) {
                boolean uniformHere = uniformControl && !diverged;
                if (record) {
                    note(statement, new Control(uniformHere, !uniformHere && diverged, uniformHere ? null : why));
                }
                switch (statement) {
                    // A subgroup result differs between subgroups, and a shuffle's between lanes: not uniform.
                    case Statement.SubgroupArithmetic s -> markNonUniform(s.result());
                    case Statement.SubgroupShuffle s -> markNonUniform(s.result());
                    case Statement.SubgroupVote s -> markNonUniform(s.result());
                    case Statement.DeclareVar d -> assign(d.variable(), d.initializer(), uniformHere);
                    case Statement.Assign a -> assign(a.variable(), a.value(), uniformHere);
                    // A part written by an index that differs between invocations differs in the whole.
                    case Statement.AssignElement a -> assign(a.variable(), a.value(),
                            uniformHere && a.path().stream().allMatch(Uniformity.this::uniform));
                    case Statement.AtomicUpdate s -> markNonUniform(s.previous());
                    case Statement.AtomicCompareExchange s -> markNonUniform(s.previous());
                    case Statement.SharedAtomicUpdate s -> markNonUniform(s.previous());
                    case Statement.SharedAtomicCompareExchange s -> markNonUniform(s.previous());
                    case Statement.Return ignored -> diverged |= !uniformHere;
                    case Statement.ReturnVoid ignored -> diverged |= !uniformHere;
                    case Statement.Discard ignored -> diverged |= !uniformHere;
                    case Statement.If f -> {
                        boolean inner = uniformHere && uniform(f.condition());
                        Expr reason = inner ? null : (uniformHere ? f.condition() : why);
                        region(f.thenRegion(), inner, reason);
                        region(f.elseRegion(), inner, reason);
                    }
                    case Statement.While w -> {
                        boolean inner = uniformHere && uniform(w.condition());
                        Expr reason = inner ? null : (uniformHere ? w.condition() : why);
                        // Twice: a return late in the body is before the statements early in it, one iteration on.
                        region(w.body(), inner, reason);
                        region(w.body(), inner, reason);
                    }
                    default -> { }
                }
            }
        }

        /** A statement met more than once (a loop body is walked twice) keeps the first non-uniform account. */
        private void note(Statement statement, Control here) {
            Control earlier = control.get(statement);
            if (earlier == null || (earlier.uniform() && !here.uniform())) {
                control.put(statement, here);
            }
        }

        private void assign(LocalVar variable, Expr value, boolean uniformHere) {
            if (!uniformHere || !uniform(value)) {
                nonUniform.add(variable);
            }
        }

        private void markNonUniform(LocalVar variable) {
            if (variable != null) {
                nonUniform.add(variable);
            }
        }
    }
}
