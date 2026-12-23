package dev.supirvast.kernel;

import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.type.Type;

import java.util.List;

/**
 * The {@code kernel} level: a checked program, above {@code core}. Every expression has its type and its place in the
 * source, names are resolved, and what one line of a shader says is still one node: a swizzle, a loop that can be left,
 * an assignment to a part of a thing, a scalar spread over a vector. {@link Legalize} says all of it in {@code core},
 * once, so no backend need know of it.
 *
 * <p>It is as small as the language that makes it (docs/language.md) and is that language's own business until staging
 * expands into it.
 */
public final class Kernel {

    private Kernel() {
    }

    /** A named value: a parameter, a {@code let}, a {@code var} or a loop's counter. Identity is by reference. */
    public static final class Var {
        private final String name;
        private final Type type;
        private final boolean mutable;

        public Var(String name, Type type, boolean mutable) {
            this.name = name;
            this.type = type;
            this.mutable = mutable;
        }

        public String name() {
            return name;
        }

        public Type type() {
            return type;
        }

        public boolean mutable() {
            return mutable;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /** The operators. {@code AND} and {@code OR} do not evaluate their right side when the left has settled it. */
    public enum Op {
        ADD, SUB, MUL, DIV, MOD, BIT_AND, BIT_OR, BIT_XOR, SHIFT_LEFT, SHIFT_RIGHT,
        LESS, LESS_EQUAL, GREATER, GREATER_EQUAL, EQUAL, NOT_EQUAL, AND, OR
    }

    public enum UnaryOp { NEGATE, NOT, COMPLEMENT }

    /** Something that can be called: a function of this program, or one a Java host gives it. */
    public sealed interface Callee {
        String name();

        List<Type> parameters();

        Type returns();
    }

    /** A function given from outside, known here by its signature. */
    public record Extern(String name, List<Type> parameters, Type returns, SourceSpan at) implements Callee {
    }

    /** A function of this program. Its body is set once, after every signature is known. */
    public static final class Fn implements Callee {
        private final String name;
        private final List<Var> formals;
        private final Type returns;
        private final SourceSpan at;
        private List<Stmt> body;

        public Fn(String name, List<Var> formals, Type returns, SourceSpan at) {
            this.name = name;
            this.formals = List.copyOf(formals);
            this.returns = returns;
            this.at = at;
        }

        public void body(List<Stmt> statements) {
            body = List.copyOf(statements);
        }

        public List<Stmt> body() {
            return body;
        }

        public List<Var> formals() {
            return formals;
        }

        public SourceSpan at() {
            return at;
        }

        @Override
        public String name() {
            return name;
        }

        @Override
        public List<Type> parameters() {
            return formals.stream().map(Var::type).toList();
        }

        @Override
        public Type returns() {
            return returns;
        }
    }

    // --- expressions ---------------------------------------------------------------------------------------------

    public sealed interface Expr {
        Type type();

        SourceSpan at();
    }

    /** A number or a bool: a {@code Double} for a float type, a {@code Long} for an integer one, a {@code Boolean}. */
    public record Const(Object value, Type type, SourceSpan at) implements Expr {
    }

    public record Local(Var variable, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return variable.type();
        }
    }

    /** A named constant array: one variable for the function, however often it is indexed. */
    public record Table(String name, Expr value, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return value.type();
        }
    }

    public record Unary(UnaryOp op, Expr operand, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return operand.type();
        }
    }

    /** Both sides of one type, the checker having spread a scalar over a vector where it met one. */
    public record Binary(Op op, Expr left, Expr right, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return op.compareTo(Op.LESS) >= 0 ? Type.BOOL : left.type();
        }
    }

    /** A scalar in every lane of a vector. */
    public record Splat(Expr scalar, Type type, SourceSpan at) implements Expr {
    }

    /** Lanes of a vector: one is a scalar, more are a vector. */
    public record Swizzle(Expr vector, List<Integer> lanes, Type type, SourceSpan at) implements Expr {
    }

    /** A vector from scalars and shorter vectors, in order. */
    public record Join(List<Expr> parts, Type.Vector type, SourceSpan at) implements Expr {
    }

    /** A struct's member. */
    public record Member(Expr struct, int index, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return Type.componentOf(struct.type(), index);
        }
    }

    /** An array's element. */
    public record Index(Expr array, Expr index, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return ((Type.Array) array.type()).element();
        }
    }

    /** A struct from its members, or an array from its elements. */
    public record Make(List<Expr> parts, Type type, SourceSpan at) implements Expr {
    }

    /** An array of one value. */
    public record Fill(Expr value, Type.Array type, SourceSpan at) implements Expr {
    }

    /** A number as another type of number; from a float to an integer, toward zero. */
    public record Cast(Expr value, Type type, SourceSpan at) implements Expr {
    }

    /** The same 32 bits as another type. */
    public record Bits(Expr value, Type type, SourceSpan at) implements Expr {
    }

    public record Math(MathFn fn, List<Expr> arguments, Type type, SourceSpan at) implements Expr {
    }

    public record Call(Callee callee, List<Expr> arguments, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return callee.returns();
        }
    }

    /** One value or the other; only the one chosen is evaluated, so far as anyone can tell. */
    public record Choose(Expr condition, Expr yes, Expr no, SourceSpan at) implements Expr {
        @Override
        public Type type() {
            return yes.type();
        }
    }

    // --- statements ----------------------------------------------------------------------------------------------

    public sealed interface Stmt {
        SourceSpan at();
    }

    public record Declare(Var variable, Expr value, SourceSpan at) implements Stmt {
    }

    /** One step into a struct ({@code index} a constant) or an array. */
    public record Step(Expr index) {
    }

    /**
     * What an assignment writes: a variable, or the part of it at the end of {@code path}, or lanes of the vector
     * there. {@code lanes} is empty for the whole.
     */
    public record Place(Var root, List<Step> path, List<Integer> lanes, Type type) {
    }

    /** {@code place = value}, or {@code place op= value} where {@code op} is not null. */
    public record Assign(Place place, Op op, Expr value, SourceSpan at) implements Stmt {
    }

    public record If(Expr condition, List<Stmt> yes, List<Stmt> no, SourceSpan at) implements Stmt {
    }

    public record While(Expr condition, List<Stmt> body, SourceSpan at) implements Stmt {
    }

    /** {@code counter} from {@code from} up to, not including, {@code to}, both evaluated once. */
    public record For(Var counter, Expr from, Expr to, List<Stmt> body, SourceSpan at) implements Stmt {
    }

    public record Break(SourceSpan at) implements Stmt {
    }

    public record Continue(SourceSpan at) implements Stmt {
    }

    public record Return(Expr value, SourceSpan at) implements Stmt {
    }

    /** Ends the fragment with nothing drawn. */
    public record Discard(SourceSpan at) implements Stmt {
    }

    /** In a test: {@code condition} holds, or the sample has failed here and stops. */
    public record Assert(Expr condition, SourceSpan at) implements Stmt {
    }

    /** In a test: the CPU's {@code value} and the GPU's differ by no more than {@code within}, number by number. */
    public record Agree(Expr value, double within, SourceSpan at) implements Stmt {
    }

    // --- tests ---------------------------------------------------------------------------------------------------

    /** A number, or a vector of them, picked for each sample from {@code low} to {@code high}, not including it. */
    public record Input(Var variable, List<Double> low, List<Double> high) {
    }

    public record Test(String name, List<Input> inputs, int samples, List<Stmt> body, SourceSpan at) {
    }

    /** Whether control never comes out of the end of {@code body}. */
    public static boolean ends(List<Stmt> body) {
        if (body.isEmpty()) {
            return false;
        }
        return switch (body.getLast()) {
            case Return ignored -> true;
            case Discard ignored -> true;
            case Break ignored -> true;
            case Continue ignored -> true;
            case If f -> ends(f.yes()) && ends(f.no());
            default -> false;
        };
    }
}
