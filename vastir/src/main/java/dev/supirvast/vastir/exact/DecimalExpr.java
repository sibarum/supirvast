package dev.supirvast.vastir.exact;

import java.math.BigDecimal;
import java.math.BigInteger;

/**
 * An exact decimal computed in a kernel: {@code unscaled * 10^-scale}, as {@link BigDecimal} has it. The scale is fixed
 * when the kernel is built, as a big integer's bound is, so every item of a batch has the same. Adding, subtracting and
 * multiplying are exact, as for the unscaled big integers: a sum takes the larger scale, a product the two together.
 * Only {@link DecimalLowering} rounds.
 */
public record DecimalExpr(BigExpr unscaled, int scale) {

    /** The decimal of {@code value}'s digits at its own scale. */
    public static DecimalExpr constant(BigDecimal value) {
        return new DecimalExpr(new BigExpr.Const(value.unscaledValue()), value.scale());
    }

    /** The same number at a scale at least its own: the unscaled value times a power of ten. */
    public DecimalExpr atScale(int to) {
        if (to < scale) {
            throw new IllegalArgumentException("a scale of " + scale + " to " + to + " drops digits: round it");
        }
        return to == scale ? this : new DecimalExpr(BigExpr.mul(unscaled, ten(to - scale)), to);
    }

    public static DecimalExpr add(DecimalExpr a, DecimalExpr b) {
        int scale = Math.max(a.scale, b.scale);
        return new DecimalExpr(BigExpr.add(a.atScale(scale).unscaled, b.atScale(scale).unscaled), scale);
    }

    public static DecimalExpr sub(DecimalExpr a, DecimalExpr b) {
        int scale = Math.max(a.scale, b.scale);
        return new DecimalExpr(BigExpr.sub(a.atScale(scale).unscaled, b.atScale(scale).unscaled), scale);
    }

    public static DecimalExpr mul(DecimalExpr a, DecimalExpr b) {
        return new DecimalExpr(BigExpr.mul(a.unscaled, b.unscaled), Math.addExact(a.scale, b.scale));
    }

    public static DecimalExpr neg(DecimalExpr a) {
        return new DecimalExpr(BigExpr.neg(a.unscaled), a.scale);
    }

    /** {@code 10^k}. */
    static BigExpr ten(int k) {
        return new BigExpr.Const(BigInteger.TEN.pow(k));
    }
}
