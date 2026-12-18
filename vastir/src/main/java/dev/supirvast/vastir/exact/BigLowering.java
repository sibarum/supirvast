package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;

/**
 * Writes big integer work into a kernel as {@code core} statements, holding the numbers in some representation that
 * nothing outside it sees. One lowering serves one kernel, and knows only the variables it made.
 *
 * <p>Each call evaluates its expressions where it stands, so what it gives back is a value as of then: a later
 * {@link #set} does not change it. A loop's condition is evaluated by the loop, so one that compares big integers
 * keeps the comparison in a local and sets it again at the end of each pass.
 */
public interface BigLowering {

    /** Declares a variable as wide as {@code value}; {@link BigExpr#fit} the value to declare a narrower one. */
    BigVar let(Body body, String name, BigExpr value);

    /** Declares a variable of a stated bound, at least {@code value}'s: what a loop accumulates into. */
    BigVar let(Body body, String name, BigType type, BigExpr value);

    /** Assigns a value whose bound is no wider than the variable's. */
    void set(Body body, BigVar variable, BigExpr value);

    /** Writes the words of {@code type}, at least as wide as {@code value}, laid out as {@link BigExpr.Load} has them. */
    void store(Body body, Buffer buffer, Expr first, Expr stride, BigType type, BigExpr value);

    /** {@link BigOp#LESS} or {@link BigOp#EQUAL}, as a {@code core} bool. */
    Expr test(Body body, BigOp op, BigExpr lhs, BigExpr rhs);

    /** What {@link #divide} gives: {@code lhs = quotient * rhs + remainder}. */
    record Division(BigVar quotient, BigVar remainder) {}

    /**
     * Divides, rounding toward zero, so the remainder has {@code lhs}'s sign: as
     * {@link java.math.BigInteger#divideAndRemainder}. Dividing by zero gives undefined results and, as a value that does
     * not fit, makes {@link #fitted} false; no width mends it, so a kernel that may meet a zero tests for it first.
     */
    Division divide(Body body, String name, BigExpr lhs, BigExpr rhs);

    /**
     * {@code lhs / rhs} for an {@code rhs} known to divide it, cheaper than {@link #divide}. If it does not divide it the
     * result is undefined and nothing says so; an {@code rhs} of zero is as for {@link #divide}.
     */
    default BigVar divideExact(Body body, String name, BigExpr lhs, BigExpr rhs) {
        return divideExact(body, name, lhs, rhs, lhs.type());
    }

    /**
     * The same for a quotient known to be within {@code quotient}, narrower than {@code lhs}: the work is then for the
     * quotient's width and not {@code lhs}'s. If it is not within it the result is undefined, and here too nothing
     * says so.
     */
    BigVar divideExact(Body body, String name, BigExpr lhs, BigExpr rhs, BigType quotient);

    /**
     * The greatest common divisor, never negative; of zero and a number, the number's magnitude. How long it takes
     * depends on the numbers, so the invocations of a subgroup all wait for the slowest.
     */
    BigVar gcd(Body body, String name, BigExpr a, BigExpr b);

    /**
     * The sum of every lane's {@code value} over the subgroup, given to each of them: exact, its type wider than
     * {@code value}'s by the bits that {@code lanes} of them can add. Only where a subgroup operation may stand, which is
     * to say at the top level of a kernel, and by every lane: one with nothing to add, past the end of a batch, gives 0.
     *
     * <p>If any lane's numbers have not {@linkplain #fitted fitted}, nor has the sum, so from here on none of the
     * subgroup's have.
     *
     * @param lanes the most lanes the kernel's subgroups have, up to 65536. In a wider one the sum is undefined, and
     *              counts as not fitted
     */
    BigVar sum(Body body, String name, BigExpr value, int lanes);

    /**
     * Starts watching every {@link BigExpr.Fit} evaluated from here on, or starts afresh if it was already. Call it at
     * the top level of the kernel, before any branch or loop that fits a value. A fit costs nothing until then.
     */
    void guard(Body body);

/**
 * Makes {@link #fitted} false where {@code condition} holds: for a result that is wrong, or not known to be right, in
 * a way no fit sees. Nothing, while nothing is watching.
 */
void lose(Body body, Expr condition);

/**
 * Whether every value fitted since {@link #guard} kept its bound, as a {@code core} bool: exactly so, at the bound
     * itself too. While it is true every number is right. Once it is false it stays false, and any number computed
     * since may be anything, so a loop that a comparison of big integers ends must also end on this, or may never.
     */
    Expr fitted(Body body);

    default Expr less(Body body, BigExpr lhs, BigExpr rhs) {
        return test(body, BigOp.LESS, lhs, rhs);
    }

    default Expr equal(Body body, BigExpr lhs, BigExpr rhs) {
        return test(body, BigOp.EQUAL, lhs, rhs);
    }
}
