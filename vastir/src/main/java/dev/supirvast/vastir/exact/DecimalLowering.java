package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Expr;

import java.math.RoundingMode;

import static dev.supirvast.vastir.build.Body.and;
import static dev.supirvast.vastir.build.Body.not;
import static dev.supirvast.vastir.build.Body.or;

/**
 * Rounds decimals in a kernel, over a {@link BigLowering} that holds their unscaled big integers, as {@link
 * java.math.BigDecimal} does: to a scale, by any {@link RoundingMode}. A rounding that {@link RoundingMode#UNNECESSARY}
 * forbids makes the lowering's {@link BigLowering#fitted fitted} false, where {@code BigDecimal} would throw.
 *
 * <p>{@link #roundWithin} is for a value known only to within an error, as one computed at a working scale with
 * roundings on the way is: it rounds it correctly, or says that it cannot, and a {@code TieredKernel} then runs the item
 * again at a wider working scale. That is the guard decimals have, where big integers have a bound: a value is kept to
 * a precision it is expected to keep.
 */
public final class DecimalLowering {

    private final BigLowering big;

    public DecimalLowering(BigLowering big) {
        this.big = big;
    }

    public BigLowering big() {
        return big;
    }

    /** A variable holding {@code value}, at its scale. */
    public DecimalExpr let(Body body, String name, DecimalExpr value) {
        return new DecimalExpr(BigExpr.v(big.let(body, name, value.unscaled())), value.scale());
    }

    public Expr less(Body body, DecimalExpr a, DecimalExpr b) {
        int scale = Math.max(a.scale(), b.scale());
        return big.less(body, a.atScale(scale).unscaled(), b.atScale(scale).unscaled());
    }

    public Expr equal(Body body, DecimalExpr a, DecimalExpr b) {
        int scale = Math.max(a.scale(), b.scale());
        return big.equal(body, a.atScale(scale).unscaled(), b.atScale(scale).unscaled());
    }

    /** {@code value} at {@code scale}, rounded by {@code mode}: as {@link java.math.BigDecimal#setScale(int, RoundingMode)}. */
    public DecimalExpr round(Body body, String name, DecimalExpr value, int scale, RoundingMode mode) {
        if (scale >= value.scale()) {
            return let(body, name, value.atScale(scale));
        }
        BigVar rounded = quotient(body, name, value.unscaled(), DecimalExpr.ten(value.scale() - scale), mode);
        return new DecimalExpr(BigExpr.v(rounded), scale);
    }

    /**
     * {@code lhs / rhs} at {@code scale}, rounded by {@code mode}: as {@link java.math.BigDecimal#divide(java.math.BigDecimal,
     * int, RoundingMode)}. Dividing by zero gives an undefined result and makes {@code fitted} false.
     */
    public DecimalExpr divide(Body body, String name, DecimalExpr lhs, DecimalExpr rhs, int scale, RoundingMode mode) {
        // lhs / rhs * 10^scale, which is the one's unscaled value over the other's times 10^(scale + its scale - lhs's)
        long shift = (long) scale + rhs.scale() - lhs.scale();
        int by = Math.toIntExact(Math.abs(shift));
        BigExpr n = shift > 0 ? BigExpr.mul(lhs.unscaled(), DecimalExpr.ten(by)) : lhs.unscaled();
        BigExpr d = shift < 0 ? BigExpr.mul(rhs.unscaled(), DecimalExpr.ten(by)) : rhs.unscaled();
        return new DecimalExpr(BigExpr.v(quotient(body, name, n, d, mode)), scale);
    }

    /**
     * The value that {@code value} stands for, known to be within {@code error} units of {@code value}'s last place of
     * it, rounded to {@code scale} by {@code mode}. If every number within that error rounds alike, that is the answer,
     * and it is exact. If not, the answer is undefined and {@code fitted} is false, so a {@code TieredKernel} runs the
     * item again, where its author takes a wider working scale and the error shrinks. {@code error} is never negative.
     */
    public DecimalExpr roundWithin(Body body, String name, DecimalExpr value, BigExpr error, int scale, RoundingMode mode) {
        if (scale >= value.scale()) { // nothing to round, so only an exact value is known
            big.lose(body, not(big.equal(body, error, BigExpr.constant(0))));
            return let(body, name, value.atScale(scale));
        }
        BigExpr ten = DecimalExpr.ten(value.scale() - scale);
        BigVar low = quotient(body, name + "_low", BigExpr.sub(value.unscaled(), error), ten, mode);
        BigVar high = quotient(body, name + "_high", BigExpr.add(value.unscaled(), error), ten, mode);
        // Rounding never decreases, so the ends rounding alike is everything between doing so.
        big.lose(body, not(big.equal(body, BigExpr.v(low), BigExpr.v(high))));
        return new DecimalExpr(BigExpr.v(low), scale);
    }

    /** {@code n / d}, rounded by {@code mode}. */
    private BigVar quotient(Body body, String name, BigExpr n, BigExpr d, RoundingMode mode) {
        BigLowering.Division division = big.divide(body, name, n, d);
        BigExpr q = BigExpr.v(division.quotient());
        BigExpr r = BigExpr.v(division.remainder());
        BigExpr zero = BigExpr.constant(0);
        Expr inexact = keep(body, not(big.equal(body, r, zero)));
        // The remainder has the dividend's sign, so the exact quotient is below q where it and the divisor differ.
        Expr negative = keep(body, xor(big.less(body, r, zero), big.less(body, d, zero)));
        Expr away = switch (mode) {
            case UP -> inexact;
            case DOWN, UNNECESSARY -> new Expr.ConstBool(false);
            case CEILING -> and(inexact, not(negative));
            case FLOOR -> and(inexact, negative);
            case HALF_UP, HALF_DOWN, HALF_EVEN -> {
                // Twice the remainder against the divisor, both made non-negative.
                BigExpr twice = BigExpr.shl(r, 1);
                BigVar a = big.let(body, name + "_twice", new BigType(twice.type().bits() + 1), twice);
                body.when(big.less(body, twice, zero), then -> big.set(then, a, BigExpr.neg(twice)));
                BigVar b = big.let(body, name + "_by", new BigType(d.type().bits() + 1), d);
                body.when(big.less(body, d, zero), then -> big.set(then, b, BigExpr.neg(d)));
                Expr above = keep(body, big.less(body, BigExpr.v(b), BigExpr.v(a)));
                Expr tie = keep(body, big.equal(body, BigExpr.v(a), BigExpr.v(b)));
                yield switch (mode) {
                    case HALF_UP -> or(above, tie);
                    case HALF_DOWN -> above;
                    default -> or(above, and(tie, not(big.equal(body, q, BigExpr.shl(BigExpr.shr(q, 1), 1)))));
                };
            }
        };
        if (mode == RoundingMode.UNNECESSARY) {
            big.lose(body, inexact);
        }
        Expr step = keep(body, away);
        BigVar out = big.let(body, name, new BigType(q.type().bits() + 1), q);
        body.when(and(step, negative), then -> big.set(then, out, BigExpr.sub(q, BigExpr.constant(1))));
        body.when(and(step, not(negative)), then -> big.set(then, out, BigExpr.add(q, BigExpr.constant(1))));
        return out;
    }

    private static Expr xor(Expr a, Expr b) {
        return or(and(a, not(b)), and(not(a), b));
    }

    private static Expr keep(Body body, Expr value) {
        return Body.v(body.let("d", value));
    }
}
