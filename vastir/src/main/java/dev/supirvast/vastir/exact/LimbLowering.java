package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Statement.SubgroupArithmetic.Scan;
import dev.supirvast.vastir.core.SubgroupOp;
import dev.supirvast.vastir.type.Type;

import java.math.BigInteger;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Map;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.addCarry;
import static dev.supirvast.vastir.build.Body.and;
import static dev.supirvast.vastir.build.Body.div;
import static dev.supirvast.vastir.build.Body.eq;
import static dev.supirvast.vastir.build.Body.gt;
import static dev.supirvast.vastir.build.Body.highestBit;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lowestBit;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.mul;
import static dev.supirvast.vastir.build.Body.mulHigh;
import static dev.supirvast.vastir.build.Body.not;
import static dev.supirvast.vastir.build.Body.sub;
import static dev.supirvast.vastir.build.Body.subBorrow;
import static dev.supirvast.vastir.build.Body.v;

/**
 * Big integers as 32-bit limbs of two's complement, the lowest first, each limb a u32 local: one number to an
 * invocation, every carry chain unrolled. A number of bound {@code b} takes as many limbs as
 * {@link BigType#words()}, so for this representation a load or a store is only a copy.
 *
 * <p>A product of {@code n} by {@code m} limbs unrolls to {@code n * m} steps, so the kernel, and the time to compile
 * it, grows with the square of the width. Division and the GCD are loops over limbs unrolled only along the number, so
 * theirs grows with the width alone.
 */
public final class LimbLowering implements BigLowering {

    private static final Type.Int U32 = Type.uint32();
    private static final Expr ZERO = new Expr.ConstInt(U32, 0);

    private final Map<BigVar, LocalVar[]> variables = new IdentityHashMap<>();
    /** Nonzero once a value has not fitted; null while nothing watches. */
    private LocalVar lost;

    @Override
    public BigVar let(Body body, String name, BigExpr value) {
        return let(body, name, value.type(), value);
    }

    @Override
    public BigVar let(Body body, String name, BigType type, BigExpr value) {
        requireFits(value, type, name);
        Expr[] limbs = extend(body, evaluate(body, value), type.words());
        LocalVar[] held = new LocalVar[limbs.length];
        for (int k = 0; k < limbs.length; k++) {
            held[k] = body.let(name + "_" + k, limbs[k]);
        }
        BigVar variable = new BigVar(name, type);
        variables.put(variable, held);
        return variable;
    }

    @Override
    public void set(Body body, BigVar variable, BigExpr value) {
        requireFits(value, variable.type(), variable.name());
        LocalVar[] held = held(variable);
        Expr[] limbs = extend(body, evaluate(body, value), held.length);
        // All read before any is written: the value may be these same limbs, moved along.
        for (int k = 0; k < limbs.length; k++) {
            limbs[k] = keep(body, limbs[k]);
        }
        for (int k = 0; k < limbs.length; k++) {
            body.set(held[k], limbs[k]);
        }
    }

    @Override
    public void store(Body body, Buffer buffer, Expr first, Expr stride, BigType type, BigExpr value) {
        BigExpr.requireWords(buffer);
        requireFits(value, type, buffer.name());
        Expr[] limbs = extend(body, evaluate(body, value), type.words());
        Expr base = v(body.let("at", first));
        for (int k = 0; k < limbs.length; k++) {
            Expr limb = buffer.element().equals(U32) ? limbs[k] : new Expr.Bitcast(limbs[k], buffer.element());
            body.store(buffer, wordIndex(base, stride, k), limb);
        }
    }

    @Override
    public Expr test(Body body, BigOp op, BigExpr lhs, BigExpr rhs) {
        return switch (op) {
            case LESS -> {
                // The sign of the exact difference, which its type leaves room for.
                Expr[] difference = evaluate(body, BigExpr.sub(lhs, rhs));
                yield v(body.let("less", gt(signBit(difference), ZERO)));
            }
            case EQUAL -> {
                int n = Math.max(lhs.type().words(), rhs.type().words());
                Expr[] a = extend(body, evaluate(body, lhs), n);
                Expr[] b = extend(body, evaluate(body, rhs), n);
                Expr unequal = ZERO;
                for (int k = 0; k < n; k++) {
                    unequal = v(body.let("ne", or(unequal, binary(BinaryOp.BIT_XOR, a[k], b[k]))));
                }
                yield v(body.let("equal", eq(unequal, ZERO)));
            }
            default -> throw new IllegalArgumentException(op + " is not a test");
        };
    }

    @Override
    public Division divide(Body body, String name, BigExpr lhs, BigExpr rhs) {
        BigType aType = lhs.type();
        BigType bType = rhs.type();
        int m = magnitudeWords(aType);
        int n = magnitudeWords(bType);
        Expr[] a = evaluate(body, lhs);
        Expr[] b = evaluate(body, rhs);
        Expr aSign = signFill(body, a);
        Expr bSign = signFill(body, b);
        Expr[] divisor = nonzero(body, magnitude(body, b, bSign, n));

        // Schoolbook, a limb of quotient at a time, on both shifted so that the divisor's top bit is set. Wherever the
        // divisor really ends, its limbs are then in the same places, and the quotient has the dividend's m limbs.
        Expr shift = leadingZeros(body, divisor);
        divisor = shiftLeft(body, divisor, shift, 32 * n - 1);
        Expr[] dividend = shiftLeft(body, pad(magnitude(body, a, aSign, m), m + n), shift, 32 * n - 1);
        Expr inverse = reciprocal(body, divisor[n - 1]);

        // The remainder so far, less than the divisor; and below it the dividend's limbs still to come, which move up
        // into it one by one as the quotient's come in beneath them.
        LocalVar[] rest = locals(body, "rest", Arrays.copyOfRange(dividend, m, m + n));
        LocalVar[] low = locals(body, "low", Arrays.copyOf(dividend, m));
        LocalVar left = body.let("left", i(m));
        Expr[] by = divisor;
        body.loop(gt(v(left), i(0)), pass -> {
            Expr[] u = new Expr[n + 1];
            for (int k = 0; k <= n; k++) {
                u[k] = keep(pass, v(k == 0 ? low[m - 1] : rest[k - 1]));
            }
            LocalVar digit = pass.let("digit", estimate(pass, u, by, inverse));
            Expr q = keep(pass, v(digit));
            Expr carry = ZERO;
            Expr[] next = new Expr[n];
            for (int k = 0; k < n; k++) {
                Expr taken = keep(pass, mul(q, by[k]));
                Expr high = keep(pass, add(mulHigh(q, by[k]), addCarry(taken, carry)));
                taken = keep(pass, add(taken, carry));
                next[k] = keep(pass, sub(u[k], taken));
                carry = keep(pass, add(high, subBorrow(u[k], taken)));
            }
            assign(pass, rest, next);
            // The estimate is right or, for about one random limb in 140, one too many.
            pass.when(lt(u[n], carry), then -> {
                then.set(digit, sub(v(digit), word(1)));
                assign(then, rest, sum(then, false, next, by));
            });
            for (int k = m - 1; k > 0; k--) {
                pass.set(low[k], v(low[k - 1]));
            }
            pass.set(low[0], v(digit));
            pass.set(left, sub(v(left), i(1)));
        });

        Expr[] remainder = shiftRight(body, reads(rest), ZERO, shift, 32 * n - 1);
        return new Division(
                signed(body, name + "_quotient", aType, reads(low), keep(body, binary(BinaryOp.BIT_XOR, aSign, bSign))),
                signed(body, name + "_remainder", new BigType(Math.min(aType.bits(), bType.bits())), remainder, aSign));
    }

    @Override
    public BigVar divideExact(Body body, String name, BigExpr lhs, BigExpr rhs, BigType bound) {
        Expr[] a = evaluate(body, lhs);
        Expr[] b = evaluate(body, rhs);
        BigType type = bound.bits() < lhs.type().bits() ? bound : lhs.type();
        int m = type.words();
        Expr bSign = signFill(body, b);
        int all = magnitudeWords(rhs.type());
        Expr[] whole = nonzero(body, magnitude(body, b, bSign, all));

        // From the lowest limb up, where nothing is estimated: an odd divisor has an inverse modulo 2^32, which gives
        // each limb of the quotient from the lowest left of the dividend. All of it modulo 2^(32 * m), m being the
        // quotient's limbs, so the dividend's sign needs no care and nor do its limbs past those.
        Expr twos = trailingZeros(body, whole);
        Expr[] divisor = shiftRight(body, whole, ZERO, twos, 32 * all - 1);
        Expr[] dividend = shiftRight(body, a, signFill(body, a), twos, 32 * all - 1);
        LocalVar[] rest = locals(body, "rest", Arrays.copyOf(dividend, m));
        LocalVar[] quotient = locals(body, "quotient", pad(new Expr[0], m));
        Expr inverse = keep(body, binary(BinaryOp.BIT_XOR, mul(divisor[0], word(3)), word(2))); // 5 bits of it
        for (int bits = 5; bits < 32; bits *= 2) {
            inverse = keep(body, mul(inverse, sub(word(2), mul(divisor[0], inverse))));
        }
        Expr by = inverse;
        LocalVar left = body.let("left", i(m));
        body.loop(gt(v(left), i(0)), pass -> {
            Expr q = keep(pass, mul(v(rest[0]), by));
            Expr carry = keep(pass, mulHigh(q, divisor[0])); // the lowest limb itself comes to nothing
            Expr[] next = new Expr[m];
            for (int k = 1; k < m; k++) {
                Expr limb = keep(pass, v(rest[k]));
                Expr taken = carry;
                Expr high = ZERO;
                if (k < divisor.length) {
                    Expr part = keep(pass, mul(q, divisor[k]));
                    high = add(mulHigh(q, divisor[k]), addCarry(part, carry));
                    taken = keep(pass, add(part, carry));
                }
                next[k - 1] = keep(pass, sub(limb, taken));
                carry = keep(pass, add(high, subBorrow(limb, taken)));
            }
            next[m - 1] = ZERO;
            assign(pass, rest, next);
            for (int k = 0; k < m - 1; k++) {
                pass.set(quotient[k], v(quotient[k + 1]));
            }
            pass.set(quotient[m - 1], q);
            pass.set(left, sub(v(left), i(1)));
        });
        return signed(body, name, type, reads(quotient), bSign);
    }

    @Override
    public BigVar gcd(Body body, String name, BigExpr lhs, BigExpr rhs) {
        BigType type = new BigType(Math.max(lhs.type().bits(), rhs.type().bits()));
        int n = magnitudeWords(type);
        Expr[] a = evaluate(body, lhs);
        Expr[] b = evaluate(body, rhs);
        a = magnitude(body, extend(body, a, type.words()), signFill(body, a), n);
        b = magnitude(body, extend(body, b, type.words()), signFill(body, b), n);

        // If one is zero let it be the first, and the other is the answer.
        Expr swap = v(body.let("swap", isZero(body, b)));
        b = select(body, swap, a, b);
        a = select(body, swap, pad(new Expr[0], n), a);
        Expr bTwos = trailingZeros(body, b);
        Expr aTwos = trailingZeros(body, a);
        Expr both = keep(body, new Expr.Select(
                Body.or(isZero(body, a), lt(bTwos, aTwos)), bTwos, aTwos));

        // Binary: the twos they share are put back at the end, and after that b is always odd. Two odd numbers differ by
        // an even one, so every pass takes at least a bit off a.
        LocalVar[] x = locals(body, "x", a);
        LocalVar[] y = locals(body, "y", shiftRight(body, b, ZERO, bTwos, 32 * n - 1));
        LocalVar going = body.let("going", not(isZero(body, a)));
        body.loop(v(going), pass -> {
            Expr[] p = kept(pass, reads(x));
            Expr[] q = kept(pass, reads(y));
            Expr odd = v(pass.let("odd", gt(binary(BinaryOp.BIT_AND, p[0], word(1)), ZERO)));
            Expr[] difference = sum(pass, true, pad(p, n + 1), pad(q, n + 1));
            Expr less = difference[n]; // all ones if p < q, else zero
            Expr[] t = select(pass, odd, magnitude(pass, difference, less, n), p);
            assign(pass, y, select(pass, v(pass.let("swap", and(odd, gt(less, ZERO)))), p, q));

            Expr whole = v(pass.let("whole", eq(t[0], ZERO)));
            Expr bits = keep(pass, new Expr.Select(whole, ZERO, lowestBit(t[0])));
            Expr[] next = new Expr[n];
            for (int k = 0; k < n; k++) {
                Expr above = k == n - 1 ? ZERO : t[k + 1];
                next[k] = keep(pass, new Expr.Select(whole, above,
                        or(binary(BinaryOp.SHIFT_RIGHT, t[k], bits), spill(BinaryOp.SHIFT_LEFT, above, bits))));
            }
            assign(pass, x, next);
            pass.set(going, not(isZero(pass, next)));
        });
        return signed(body, name, type, shiftLeft(body, reads(y), both, 32 * n - 1), ZERO);
    }

    @Override
    public BigVar sum(Body body, String name, BigExpr value, int lanes) {
        if (lanes < 1 || lanes > 1 << 16) {
            throw new IllegalArgumentException("a subgroup of up to " + lanes + " lanes is not within 1..65536");
        }
        int spare = 32 - Integer.numberOfLeadingZeros(lanes - 1); // the bits that many can add
        BigType type = new BigType(value.type().bits() == 0 ? 0 : value.type().bits() + spare);
        Expr[] limbs = extend(body, evaluate(body, value), type.words());
        if (lost != null) { // after the value, which may be what does not fit
            Expr wide = new Expr.Select(gt(new Expr.SubgroupSize(), i(lanes)), word(1), ZERO);
            body.set(lost, v(body.subgroup("lost", SubgroupOp.OR, Scan.REDUCE, or(v(lost), wide))));
        }

        // In digits that leave a word room for every lane's, so that each is summed by itself and the carries between
        // them are settled once, after. All modulo 2^(32 * n), so a sign needs no care.
        int n = limbs.length;
        int size = 32 - spare;
        Expr[] out = pad(new Expr[0], n);
        Expr carry = ZERO;
        for (int at = 0; at < 32 * n; at += size) {
            int limb = at / 32;
            int shift = at % 32;
            Expr digit = binary(BinaryOp.SHIFT_RIGHT, limbs[limb], word(shift));
            if (shift + size > 32 && limb + 1 < n) {
                digit = or(digit, binary(BinaryOp.SHIFT_LEFT, limbs[limb + 1], word(32 - shift)));
            }
            Expr total = v(body.subgroup("digit", SubgroupOp.ADD, Scan.REDUCE, low(digit, size)));
            total = keep(body, add(total, carry)); // at most lanes * (2^size - 1) + lanes - 1, so within a word
            carry = spare == 0 ? ZERO : keep(body, binary(BinaryOp.SHIFT_RIGHT, total, word(size)));
            Expr settled = keep(body, low(total, size));
            out[limb] = or(out[limb], binary(BinaryOp.SHIFT_LEFT, settled, word(shift)));
            if (shift + size > 32 && limb + 1 < n) {
                out[limb + 1] = or(out[limb + 1], binary(BinaryOp.SHIFT_RIGHT, settled, word(32 - shift)));
            }
        }
        BigVar variable = new BigVar(name, type);
        variables.put(variable, locals(body, name, out));
        return variable;
    }

    private static Expr low(Expr limb, int bits) {
        return bits == 32 ? limb : binary(BinaryOp.BIT_AND, limb, word((1 << bits) - 1));
    }

    @Override
    public void guard(Body body) {
        if (lost == null) {
            lost = body.let("lost", ZERO);
        } else {
            body.set(lost, ZERO);
        }
    }

@Override
public void lose(Body body, Expr condition) {
    if (lost != null) {
        body.set(lost, or(v(lost), new Expr.Select(condition, word(1), ZERO)));
    }
}

@Override
public Expr fitted(Body body) {
        if (lost == null) {
            throw new IllegalStateException("nothing is watching: call guard first");
        }
        return v(body.let("fitted", eq(v(lost), ZERO)));
    }

    // --- values: limbs, each a constant or the read of a local, so it can be named any number of times -----------

    /** {@code value} in exactly its type's limbs. */
    private Expr[] evaluate(Body body, BigExpr value) {
        int n = value.type().words();
        return switch (value) {
            case BigExpr.Const c -> constant(c.value(), n);
            case BigExpr.Read r -> {
                Expr[] limbs = new Expr[n];
                LocalVar[] held = held(r.variable());
                for (int k = 0; k < n; k++) {
                    limbs[k] = v(held[k]);
                }
                yield limbs;
            }
            case BigExpr.Load load -> {
                Expr base = v(body.let("at", load.first()));
                Expr[] limbs = new Expr[n];
                for (int k = 0; k < n; k++) {
                    Expr word = new Expr.BufferLoad(load.buffer(), wordIndex(base, load.stride(), k));
                    limbs[k] = keep(body, word.type().equals(U32) ? word : new Expr.Bitcast(word, U32));
                }
                yield limbs;
            }
            case BigExpr.Binary b when b.op() == BigOp.MUL ->
                    product(body, evaluate(body, b.lhs()), evaluate(body, b.rhs()), n);
            case BigExpr.Binary b -> sum(body, b.op() == BigOp.SUB,
                    extend(body, evaluate(body, b.lhs()), n), extend(body, evaluate(body, b.rhs()), n));
            case BigExpr.Shift s when s.op() == BigOp.SHIFT_LEFT ->
                    shiftLeft(body, extend(body, evaluate(body, s.value()), n), s.amount(), s.max());
            case BigExpr.Shift s -> {
                Expr[] limbs = evaluate(body, s.value());
                yield extend(body, shiftRight(body, limbs, signFill(body, limbs), s.amount(), s.max()), n);
            }
            case BigExpr.Fit f -> {
                Expr[] limbs = evaluate(body, f.value());
                if (lost != null && f.value().type().bits() > f.type().bits()) {
                    body.set(lost, or(v(lost), outside(body, limbs, f.type().bits())));
                }
                yield extend(body, limbs, n);
            }
        };
    }

    /** Nonzero when the number is {@code 2^bits} or more in magnitude. Its limbs reach past that bit. */
    private static Expr outside(Body body, Expr[] limbs, int bits) {
        Expr sign = signFill(body, limbs);
        int limb = bits / 32;
        // Within -2^bits .. 2^bits - 1, every bit from that one up is the sign.
        Expr high = binary(BinaryOp.SHIFT_RIGHT, binary(BinaryOp.BIT_XOR, limbs[limb], sign), word(bits % 32));
        for (int k = limb + 1; k < limbs.length; k++) {
            high = or(high, binary(BinaryOp.BIT_XOR, limbs[k], sign));
        }
        // That lets -2^bits itself by, a negative number with nothing below the bit. Left in, it would be a bit wider
        // than its type says, and a product of two such could be wrong.
        Expr low = binary(BinaryOp.BIT_AND, limbs[limb], word((1 << bits % 32) - 1));
        for (int k = 0; k < limb; k++) {
            low = or(low, limbs[k]);
        }
        return keep(body, or(high, new Expr.Select(eq(low, ZERO), sign, ZERO)));
    }

    private static Expr[] constant(BigInteger value, int n) {
        Expr[] limbs = new Expr[n];
        for (int k = 0; k < n; k++) {
            limbs[k] = word(value.shiftRight(32 * k).intValue());
        }
        return limbs;
    }

    /** {@code n} limbs: the sign repeated above, or the limbs above dropped. */
    private static Expr[] extend(Body body, Expr[] limbs, int n) {
        Expr[] out = new Expr[n];
        Expr fill = n > limbs.length ? signFill(body, limbs) : null;
        for (int k = 0; k < n; k++) {
            out[k] = k < limbs.length ? limbs[k] : fill;
        }
        return out;
    }

    /** {@code a + b} or {@code a - b}, of equal lengths, the carry out of the top dropped. */
    private static Expr[] sum(Body body, boolean subtract, Expr[] a, Expr[] b) {
        Expr[] out = new Expr[a.length];
        Expr carry = null;
        for (int k = 0; k < a.length; k++) {
            boolean last = k == a.length - 1;
            Expr partial = keep(body, subtract ? sub(a[k], b[k]) : add(a[k], b[k]));
            out[k] = carry == null ? partial : keep(body, subtract ? sub(partial, carry) : add(partial, carry));
            if (!last) {
                Expr out1 = subtract ? subBorrow(a[k], b[k]) : addCarry(a[k], b[k]);
                // At most one of the two carries, so their sum is the carry.
                carry = keep(body, carry == null ? out1
                        : add(out1, subtract ? subBorrow(partial, carry) : addCarry(partial, carry)));
            }
        }
        return out;
    }

    /** The low {@code n} limbs of {@code a * b}, which are the whole of it when {@code n} is the product's width. */
    private static Expr[] product(Body body, Expr[] a, Expr[] b, int n) {
        Expr[] out = new Expr[n]; // null where nothing has been added yet
        for (int i = 0; i < a.length; i++) {
            Expr carry = null;
            for (int j = 0; j < b.length && i + j < n; j++) {
                int column = i + j;
                Expr low = keep(body, mul(a[i], b[j]));
                Expr high = mulHigh(a[i], b[j]);
                for (Expr addend : new Expr[] {out[column], carry}) {
                    if (addend != null) {
                        high = add(high, addCarry(low, addend)); // cannot wrap: the column fits two limbs
                        low = keep(body, add(low, addend));
                    }
                }
                out[column] = low;
                carry = column < n - 1 ? keep(body, high) : null;
            }
            if (i + b.length < n) {
                out[i + b.length] = carry;
            }
        }
        for (int k = 0; k < n; k++) {
            out[k] = out[k] == null ? ZERO : out[k];
        }
        // That multiplied the limbs as unsigned, which reads a negative number as 2^(32 * length) more than it is.
        subtractWhenNegative(body, out, a, b);
        subtractWhenNegative(body, out, b, a);
        return out;
    }

    /** Takes {@code other << (32 * signed.length)} from {@code out} if {@code signed} is negative. */
    private static void subtractWhenNegative(Body body, Expr[] out, Expr[] signed, Expr[] other) {
        int n = out.length - signed.length;
        if (n <= 0) {
            return;
        }
        Expr mask = signFill(body, signed);
        Expr[] high = new Expr[n];
        Expr[] taken = new Expr[n];
        for (int k = 0; k < n; k++) {
            high[k] = out[signed.length + k];
            taken[k] = k < other.length ? keep(body, binary(BinaryOp.BIT_AND, other[k], mask)) : ZERO;
        }
        System.arraycopy(sum(body, true, high, taken), 0, out, signed.length, n);
    }

    private static Expr[] shiftLeft(Body body, Expr[] x, Expr amount, int max) {
        int n = x.length;
        Expr[] moved = moveLimbs(body, x, amount, max, ZERO, -1);
        Expr bits = amountInLimb(body, amount);
        Expr[] out = new Expr[n];
        for (int k = 0; k < n; k++) {
            Expr upper = binary(BinaryOp.SHIFT_LEFT, moved[k], bits);
            out[k] = keep(body, k == 0 ? upper : or(upper, spill(BinaryOp.SHIFT_RIGHT, moved[k - 1], bits)));
        }
        return out;
    }

    /** {@code fill} is what is above the number: its sign, or zero for one taken as unsigned. */
    private static Expr[] shiftRight(Body body, Expr[] x, Expr fill, Expr amount, int max) {
        int n = x.length;
        Expr[] moved = moveLimbs(body, x, amount, max, fill, 1);
        Expr bits = amountInLimb(body, amount);
        Expr[] out = new Expr[n];
        for (int k = 0; k < n; k++) {
            out[k] = keep(body, or(binary(BinaryOp.SHIFT_RIGHT, moved[k], bits),
                    spill(BinaryOp.SHIFT_LEFT, k == n - 1 ? fill : moved[k + 1], bits)));
        }
        return out;
    }

    /**
     * What a limb gives its neighbour: shifted {@code 32 - bits} the other way. In two steps, one and
     * {@code 31 - bits}, since a shift by 32, which {@code bits} of 0 would need, is a shift by nothing.
     */
    private static Expr spill(BinaryOp direction, Expr limb, Expr bits) {
        return binary(direction, binary(direction, limb, word(1)), binary(BinaryOp.BIT_XOR, bits, word(31)));
    }

    /**
     * The whole limbs of a shift: limb {@code k} taken from {@code k + toward * (amount / 32)}, {@code fill} from
     * outside. An amount known only at run time moves by 1, 2, 4... limbs in turn, each or not by its own bit.
     */
    private static Expr[] moveLimbs(Body body, Expr[] x, Expr shift, int max, Expr fill, int toward) {
        if (shift instanceof Expr.ConstInt c) {
            return moved(x, (int) c.value() / 32 * toward, fill);
        }
        Expr amount = keep(body, unsigned(shift));
        Expr[] current = x;
        for (int stage = 0; 1 << stage <= max / 32; stage++) {
            Expr taken = v(body.let("move", gt(binary(BinaryOp.BIT_AND, amount, word(32 << stage)), ZERO)));
            Expr[] far = moved(current, (1 << stage) * toward, fill);
            Expr[] next = new Expr[x.length];
            for (int k = 0; k < x.length; k++) {
                next[k] = keep(body, new Expr.Select(taken, far[k], current[k]));
            }
            current = next;
        }
        return current;
    }

    private static Expr[] moved(Expr[] x, int by, Expr fill) {
        Expr[] out = new Expr[x.length];
        for (int k = 0; k < x.length; k++) {
            int from = k + by;
            out[k] = from >= 0 && from < x.length ? x[from] : fill;
        }
        return out;
    }

    private static Expr amountInLimb(Body body, Expr amount) {
        return amount instanceof Expr.ConstInt c ? word((int) c.value() & 31)
                : keep(body, binary(BinaryOp.BIT_AND, unsigned(amount), word(31)));
    }

    // --- magnitudes: limbs taken as unsigned, with no sign above them ----------------------------------------------

    private static int magnitudeWords(BigType type) {
        return Math.max(1, (type.bits() + 31) / 32);
    }

    /** {@code limbs} negated if {@code sign} is all ones, the first {@code n} of the result. */
    private static Expr[] magnitude(Body body, Expr[] limbs, Expr sign, int n) {
        Expr[] flipped = new Expr[n];
        Expr[] signs = new Expr[n];
        for (int k = 0; k < n; k++) {
            flipped[k] = keep(body, binary(BinaryOp.BIT_XOR, limbs[k], sign));
            signs[k] = k == 0 ? sign : sign;
        }
        return sum(body, true, flipped, signs);
    }

    /** A new variable: {@code magnitude}, negated if {@code sign} is all ones. */
    private BigVar signed(Body body, String name, BigType type, Expr[] magnitude, Expr sign) {
        int n = type.words();
        BigVar variable = new BigVar(name, type);
        variables.put(variable, locals(body, name, magnitude(body, pad(magnitude, n), sign, n)));
        return variable;
    }

    /** A divisor, or one in place of zero, which the guard is told of. */
    private Expr[] nonzero(Body body, Expr[] divisor) {
        Expr zero = keep(body, new Expr.Select(isZero(body, divisor), word(1), ZERO));
        if (lost != null) {
            body.set(lost, or(v(lost), zero));
        }
        Expr[] out = divisor.clone();
        out[0] = keep(body, or(out[0], zero));
        return out;
    }

    /** The zero bits above the highest that is set; 0 for zero. */
    private static Expr leadingZeros(Body body, Expr[] x) {
        Expr count = ZERO;
        for (int k = 0; k < x.length; k++) {
            Expr here = sub(word(32 * (x.length - k) - 1), highestBit(x[k]));
            count = keep(body, new Expr.Select(eq(x[k], ZERO), count, here));
        }
        return count;
    }

    /** The zero bits below the lowest that is set; 0 for zero. */
    private static Expr trailingZeros(Body body, Expr[] x) {
        Expr count = ZERO;
        for (int k = x.length - 1; k >= 0; k--) {
            count = keep(body, new Expr.Select(eq(x[k], ZERO), count, add(word(32 * k), lowestBit(x[k]))));
        }
        return count;
    }

    private static Expr isZero(Body body, Expr[] x) {
        Expr any = x[0];
        for (int k = 1; k < x.length; k++) {
            any = keep(body, or(any, x[k]));
        }
        return eq(any, ZERO);
    }

    /**
     * The next limb of a quotient: {@code u / by}, of {@code n + 1} limbs by {@code n}, or one more than it. The top two
     * limbs by the top one give at most two too many, and the limb after finds one of them (Knuth, 4.3.1).
     */
    private static Expr estimate(Body body, Expr[] u, Expr[] by, Expr inverse) {
        int n = by.length;
        Expr top = by[n - 1];
        // Two limbs by one, with the reciprocal for a division (Moeller and Granlund, algorithm 4).
        Expr low = keep(body, mul(inverse, u[n]));
        Expr sum = keep(body, add(low, u[n - 1]));
        Expr q = keep(body, add(add(mulHigh(inverse, u[n]), u[n]), add(addCarry(low, u[n - 1]), word(1))));
        Expr r = keep(body, sub(u[n - 1], mul(q, top)));
        Expr over = v(body.let("over", gt(r, sum)));
        q = keep(body, new Expr.Select(over, sub(q, word(1)), q));
        r = keep(body, new Expr.Select(over, add(r, top), r));
        Expr under = v(body.let("under", not(lt(r, top))));
        q = keep(body, new Expr.Select(under, add(q, word(1)), q));
        r = keep(body, new Expr.Select(under, sub(r, top), r));
        if (n == 1) {
            return q;
        }
        // That needs u[n] < top. They can be equal, and then the greatest limb there is comes as close.
        Expr equal = v(body.let("equal", eq(u[n], top)));
        q = keep(body, new Expr.Select(equal, word(-1), q));
        r = keep(body, new Expr.Select(equal, add(u[n - 1], top), r));
        Expr oneLimb = not(and(equal, gt(addCarry(u[n - 1], top), ZERO))); // whether r is
        Expr high = keep(body, mulHigh(q, by[n - 2]));
        Expr more = Body.or(gt(high, r), and(eq(high, r), gt(mul(q, by[n - 2]), u[n - 2])));
        return keep(body, new Expr.Select(and(oneLimb, more), sub(q, word(1)), q));
    }

    /** {@code (2^64 - 1) / d - 2^32}, for a {@code d} whose top bit is set: {@code ~d : ~0} by {@code d}, in halves. */
    private static Expr reciprocal(Body body, Expr d) {
        Expr high = keep(body, binary(BinaryOp.SHIFT_RIGHT, d, word(16)));
        Expr low = keep(body, binary(BinaryOp.BIT_AND, d, word(0xFFFF)));
        Expr rest = keep(body, binary(BinaryOp.BIT_XOR, d, word(-1)));
        Expr out = ZERO;
        for (int half = 0; half < 2; half++) {
            Expr q = keep(body, div(rest, high));
            Expr r = keep(body, sub(rest, mul(q, high)));
            for (int round = 0; round < 2; round++) {
                Expr more = Body.or(gt(q, word(0xFFFF)),
                        gt(mul(q, low), or(binary(BinaryOp.SHIFT_LEFT, r, word(16)), word(0xFFFF))));
                Expr many = v(body.let("many", and(lt(r, word(0x10000)), more)));
                q = keep(body, new Expr.Select(many, sub(q, word(1)), q));
                r = keep(body, new Expr.Select(many, add(r, high), r));
            }
            rest = keep(body, sub(or(binary(BinaryOp.SHIFT_LEFT, rest, word(16)), word(0xFFFF)), mul(q, d)));
            out = keep(body, add(binary(BinaryOp.SHIFT_LEFT, out, word(16)), q));
        }
        return out;
    }

    /** {@code n} limbs: zero above, or the limbs above dropped. */
    private static Expr[] pad(Expr[] limbs, int n) {
        Expr[] out = new Expr[n];
        for (int k = 0; k < n; k++) {
            out[k] = k < limbs.length ? limbs[k] : ZERO;
        }
        return out;
    }

    private static Expr[] select(Body body, Expr condition, Expr[] yes, Expr[] no) {
        Expr[] out = new Expr[yes.length];
        for (int k = 0; k < out.length; k++) {
            out[k] = keep(body, new Expr.Select(condition, yes[k], no[k]));
        }
        return out;
    }

    private static LocalVar[] locals(Body body, String name, Expr[] limbs) {
        LocalVar[] out = new LocalVar[limbs.length];
        for (int k = 0; k < out.length; k++) {
            out[k] = body.let(name + "_" + k, limbs[k]);
        }
        return out;
    }

    /** The variables as they are when each is read, so not to be held across an {@link #assign}: {@link #kept} is. */
    private static Expr[] reads(LocalVar[] variables) {
        return Arrays.stream(variables).map(Body::v).toArray(Expr[]::new);
    }

    private static Expr[] kept(Body body, Expr[] limbs) {
        return Arrays.stream(limbs).map(limb -> keep(body, limb)).toArray(Expr[]::new);
    }

    private static void assign(Body body, LocalVar[] variables, Expr[] limbs) {
        for (int k = 0; k < variables.length; k++) {
            body.set(variables[k], limbs[k]);
        }
    }

    // --- single limbs --------------------------------------------------------------------------------------------

    /** A value that can be read more than once and does not change: a constant as it is, else a new local. */
    private static Expr keep(Body body, Expr value) {
        return value instanceof Expr.ConstInt ? value : v(body.let("w", value));
    }

    private static Expr signBit(Expr[] limbs) {
        return binary(BinaryOp.SHIFT_RIGHT, limbs[limbs.length - 1], word(31));
    }

    /** All ones if the number is negative, else zero. */
    private static Expr signFill(Body body, Expr[] limbs) {
        if (limbs[limbs.length - 1] instanceof Expr.ConstInt c) {
            return word((int) c.value() >> 31);
        }
        return keep(body, sub(ZERO, signBit(limbs)));
    }

    private static Expr unsigned(Expr amount) {
        return amount.type().equals(U32) ? amount : new Expr.Bitcast(amount, U32);
    }

    private static Expr word(int bits) {
        return new Expr.ConstInt(U32, Integer.toUnsignedLong(bits));
    }

    private static Expr or(Expr a, Expr b) {
        return binary(BinaryOp.BIT_OR, a, b);
    }

    private static Expr binary(BinaryOp op, Expr a, Expr b) {
        return new Expr.Binary(op, a, b);
    }

    private static Expr wordIndex(Expr base, Expr stride, int k) {
        Type.Int type = (Type.Int) base.type();
        return k == 0 ? base : add(base, stride instanceof Expr.ConstInt c
                ? new Expr.ConstInt(type, c.value() * k) : mul(stride, new Expr.ConstInt(type, k)));
    }

    private LocalVar[] held(BigVar variable) {
        LocalVar[] held = variables.get(variable);
        if (held == null) {
            throw new IllegalArgumentException(variable + " was not made by this lowering");
        }
        return held;
    }

    private static void requireFits(BigExpr value, BigType type, String name) {
        if (value.type().bits() > type.bits()) {
            throw new IllegalArgumentException("a value of up to " + value.type().bits() + " bits into " + name
                    + ", which holds " + type.bits() + ": fit it if it is known to be narrower");
        }
    }
}
