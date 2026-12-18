package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Statement.SubgroupArithmetic.Scan;
import dev.supirvast.vastir.core.Statement.SubgroupShuffle.Kind;
import dev.supirvast.vastir.core.SubgroupOp;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.type.Type;

import java.math.BigInteger;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Map;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.addCarry;
import static dev.supirvast.vastir.build.Body.div;
import static dev.supirvast.vastir.build.Body.eq;
import static dev.supirvast.vastir.build.Body.gt;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.mul;
import static dev.supirvast.vastir.build.Body.mulHigh;
import static dev.supirvast.vastir.build.Body.v;

/**
 * Big integers spread over a subgroup: one number to {@value #LANES} lanes, each lane holding a run of its 32-bit limbs,
 * of two's complement and the lowest first, lane {@code l} limbs {@code l * k} to {@code l * k + k - 1}. Where
 * {@link LimbLowering} gives each lane a number of its own, this gives a number many lanes, which pays for numbers of
 * thousands of bits: a lane holds a few limbs instead of hundreds, and a product unrolls to {@code 32 * k^2} steps per
 * lane, not the square of the whole width.
 *
 * <p>Every number is held at one width, the lowering's {@link #bits}, in {@code k} limbs a lane with {@code k} a power of
 * two; a value whose bound is wider is refused when the kernel is written. A sum is each lane's limbs added and the
 * carries settled by a lookahead scan across the lanes; a product multiplies the magnitudes, a run of limbs from one
 * lane against each lane's own as the other number's runs pass round the subgroup, at the narrowest run that holds
 * them, and settles the columns' carries the same way.
 *
 * <p>It does what is done straight through: sums, differences, products, comparisons, {@link BigExpr.Fit} and its
 * {@link #guard}, loads and stores. Shifts, division, exact division, the GCD and {@link #sum} across lanes are refused.
 * Everything it writes crosses lanes, so it is written at the top level of a kernel, and by all the lanes of a subgroup:
 * the subgroup must be {@value #LANES} lanes, the workgroup a whole number of them, and each subgroup's invocations
 * consecutive, as they are in one dimension. {@link #number} and {@link #lane} say which number and which lane.
 */
public final class SpreadLimbLowering implements BigLowering {

    /** The lanes a number takes: a subgroup. */
    public static final int LANES = 32;

    private static final Type.Int U32 = Type.uint32();
    private static final Expr ZERO = new Expr.ConstInt(U32, 0);
    private static final Expr ONE = new Expr.ConstInt(U32, 1);
    private static final Expr ONES = new Expr.ConstInt(U32, 0xFFFF_FFFFL);

    /** Limbs a lane, a power of two. */
    private final int k;
    private final Map<BigVar, LocalVar[]> variables = new IdentityHashMap<>();
    /** Nonzero once a value has not fitted; null while nothing watches. */
    private LocalVar lost;

    /** Holds numbers of bounds up to at least {@code bits}: see {@link #bits} for how far. */
    public SpreadLimbLowering(int bits) {
        int perLane = (new BigType(bits).words() + LANES - 1) / LANES;
        this.k = Integer.highestOneBit(perLane) == perLane ? perLane : Integer.highestOneBit(perLane) * 2;
    }

    /** The widest bound held: what {@code k} limbs a lane hold with a sign. */
    public int bits() {
        return 32 * LANES * k - 1;
    }

    /** Limbs a lane. */
    public int limbsPerLane() {
        return k;
    }

    /** Which number this invocation works on: its subgroup's place in the dispatch. */
    public static Expr number() {
        return div(new Expr.InvocationId(), i(LANES));
    }

    /** This invocation's lane in its subgroup, which says which of a number's limbs it holds. */
    public static Expr lane() {
        return new Expr.SubgroupInvocationId();
    }

    @Override
    public BigVar let(Body body, String name, BigExpr value) {
        return let(body, name, value.type(), value);
    }

    @Override
    public BigVar let(Body body, String name, BigType type, BigExpr value) {
        requireHeld(type, name);
        requireFits(value, type, name);
        Expr[] limbs = evaluate(body, value);
        LocalVar[] held = new LocalVar[k];
        for (int t = 0; t < k; t++) {
            held[t] = body.let(name + "_" + t, limbs[t]);
        }
        BigVar variable = new BigVar(name, type);
        variables.put(variable, held);
        return variable;
    }

    @Override
    public void set(Body body, BigVar variable, BigExpr value) {
        requireFits(value, variable.type(), variable.name());
        LocalVar[] held = variables.get(variable);
        if (held == null) {
            throw new IllegalArgumentException(variable + " was not made by this lowering");
        }
        Expr[] limbs = evaluate(body, value);
        for (int t = 0; t < k; t++) {
            limbs[t] = keep(body, limbs[t]); // all read before any is written
        }
        for (int t = 0; t < k; t++) {
            body.set(held[t], limbs[t]);
        }
    }

    @Override
    public void store(Body body, Buffer buffer, Expr first, Expr stride, BigType type, BigExpr value) {
        BigExpr.requireWords(buffer);
        requireHeld(type, buffer.name());
        requireFits(value, type, buffer.name());
        Expr[] limbs = evaluate(body, value);
        Expr base = v(body.let("at", first));
        int words = type.words();
        for (int t = 0; t < k; t++) {
            Expr word = limbIndex(body, t);
            Expr limb = buffer.element().equals(U32) ? limbs[t] : new Expr.Bitcast(limbs[t], buffer.element());
            Expr at = index(base, stride, word);
            body.when(lt(word, i(words)), then -> then.store(buffer, at, limb));
        }
    }

    @Override
    public Expr test(Body body, BigOp op, BigExpr lhs, BigExpr rhs) {
        return switch (op) {
            case LESS -> {
                Expr[] difference = evaluate(body, BigExpr.sub(lhs, rhs));
                yield v(body.let("less", gt(shift(BinaryOp.SHIFT_RIGHT, top(body, difference), 31), ZERO)));
            }
            case EQUAL -> {
                Expr[] a = evaluate(body, lhs);
                Expr[] b = evaluate(body, rhs);
                Expr unequal = ZERO;
                for (int t = 0; t < k; t++) {
                    unequal = keep(body, bit(BinaryOp.BIT_OR, unequal, bit(BinaryOp.BIT_XOR, a[t], b[t])));
                }
                Expr any = v(body.subgroup("ne", SubgroupOp.OR, Scan.REDUCE, unequal));
                yield v(body.let("equal", eq(any, ZERO)));
            }
            default -> throw new IllegalArgumentException(op + " is not a test");
        };
    }

    @Override
    public Division divide(Body body, String name, BigExpr lhs, BigExpr rhs) {
        throw refused("division");
    }

    @Override
    public BigVar divideExact(Body body, String name, BigExpr lhs, BigExpr rhs, BigType quotient) {
        throw refused("exact division");
    }

    @Override
    public BigVar gcd(Body body, String name, BigExpr a, BigExpr b) {
        throw refused("the GCD");
    }

    /** Refused: the subgroup is the number, so there are no lanes' numbers to add. */
    @Override
    public BigVar sum(Body body, String name, BigExpr value, int lanes) {
        throw refused("a sum across lanes");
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
            body.set(lost, bit(BinaryOp.BIT_OR, v(lost), new Expr.Select(condition, ONE, ZERO)));
        }
    }

    /** Whether everything since {@link #guard} fitted, the same in every lane. At the top level. */
    @Override
    public Expr fitted(Body body) {
        if (lost == null) {
            throw new IllegalStateException("nothing is watching: call guard first");
        }
        Expr any = v(body.subgroup("lost", SubgroupOp.OR, Scan.REDUCE, v(lost)));
        return v(body.let("fitted", eq(any, ZERO)));
    }

    // --- values: this lane's k limbs, each a constant or the read of a local -------------------------------------

    private Expr[] evaluate(Body body, BigExpr value) {
        requireHeld(value.type(), "a value");
        return switch (value) {
            case BigExpr.Const c -> constant(body, c.value());
            case BigExpr.Read r -> {
                LocalVar[] held = variables.get(r.variable());
                if (held == null) {
                    throw new IllegalArgumentException(r.variable() + " was not made by this lowering");
                }
                Expr[] limbs = new Expr[k];
                for (int t = 0; t < k; t++) {
                    limbs[t] = v(held[t]);
                }
                yield limbs;
            }
            case BigExpr.Load load -> load(body, load);
            case BigExpr.Binary b when b.op() == BigOp.MUL ->
                    product(body, evaluate(body, b.lhs()), b.lhs().type(), evaluate(body, b.rhs()), b.rhs().type());
            case BigExpr.Binary b -> {
                boolean subtract = b.op() == BigOp.SUB;
                Expr[] rhs = evaluate(body, b.rhs());
                if (subtract) {
                    for (int t = 0; t < k; t++) {
                        rhs[t] = keep(body, new Expr.Unary(UnaryOp.NOT, rhs[t]));
                    }
                }
                yield sum(body, evaluate(body, b.lhs()), rhs, subtract ? ONE : ZERO);
            }
            case BigExpr.Shift s -> throw refused("a shift");
            case BigExpr.Fit f -> {
                Expr[] limbs = evaluate(body, f.value());
                if (lost != null && f.value().type().bits() > f.type().bits()) {
                    body.set(lost, bit(BinaryOp.BIT_OR, v(lost), outside(body, limbs, f.type().bits())));
                }
                yield limbs;
            }
        };
    }

    private Expr[] constant(Body body, BigInteger value) {
        Expr fill = value.signum() < 0 ? ONES : ZERO;
        int n = new BigType(value.abs().bitLength()).words();
        Expr[] limbs = new Expr[k];
        for (int t = 0; t < k; t++) {
            Expr word = limbIndex(body, t);
            Expr limb = fill;
            for (int q = n - 1; q >= 0; q--) {
                Expr here = word(value.shiftRight(32 * q).intValue());
                if (!here.equals(fill)) {
                    limb = new Expr.Select(eq(word, i(q)), here, limb);
                }
            }
            limbs[t] = keep(body, limb);
        }
        return limbs;
    }

    private Expr[] load(Body body, BigExpr.Load load) {
        int words = load.type().words();
        Expr base = v(body.let("at", load.first()));
        Expr top = keep(body, asWord(new Expr.BufferLoad(load.buffer(), index(base, load.stride(), i(words - 1)))));
        Expr fill = keep(body, new Expr.Select(gt(shift(BinaryOp.SHIFT_RIGHT, top, 31), ZERO), ONES, ZERO));
        Expr[] limbs = new Expr[k];
        for (int t = 0; t < k; t++) {
            Expr word = limbIndex(body, t);
            // Every lane loads within the number; past its words, the sign.
            Expr loaded = asWord(new Expr.BufferLoad(load.buffer(), index(base, load.stride(),
                    new Expr.Select(lt(word, i(words)), word, i(words - 1)))));
            limbs[t] = keep(body, new Expr.Select(lt(word, i(words)), loaded, fill));
        }
        return limbs;
    }

    /** {@code a + b + carry} in every lane's limbs, {@code carry} 0 or 1 into the lowest; the carry out of the top dropped. */
    private Expr[] sum(Body body, Expr[] a, Expr[] b, Expr carry) {
        Expr[] partial = new Expr[k];
        Expr out = null;
        Expr allOnes = ONE;
        for (int t = 0; t < k; t++) {
            Expr p = keep(body, add(a[t], b[t]));
            partial[t] = out == null ? p : keep(body, add(p, out));
            // At most one of the two carries, so their sum is the carry.
            out = keep(body, out == null ? addCarry(a[t], b[t]) : add(addCarry(a[t], b[t]), addCarry(p, out)));
            allOnes = keep(body, bit(BinaryOp.BIT_AND, allOnes, new Expr.Select(eq(partial[t], ONES), ONE, ZERO)));
        }
        // A lane passes a carry on if it makes one, or if it is all ones and is given one.
        Expr first = keep(body, eq(lane(), i(0)));
        Expr made = keep(body, new Expr.Select(first, bit(BinaryOp.BIT_OR, out, bit(BinaryOp.BIT_AND, allOnes, carry)), out));
        Expr through = carries(body, made, allOnes);
        Expr in = keep(body, new Expr.Select(first, carry, shuffle(body, through, previous(body, 1))));
        return increment(body, partial, in);
    }

    /**
     * Each lane's carry out once the lanes below have passed theirs on: a Kogge-Stone scan, over the lanes, of whether a
     * lane makes a carry and whether it would pass one on.
     */
    private Expr carries(Body body, Expr made, Expr passes) {
        Expr g = made;
        Expr p = passes;
        for (int d = 1; d < LANES; d *= 2) {
            Expr from = previous(body, d);
            Expr below = keep(body, gt(lane(), i(d - 1)));
            Expr g2 = shuffle(body, g, from);
            Expr p2 = shuffle(body, p, from);
            g = keep(body, new Expr.Select(below, bit(BinaryOp.BIT_OR, g, bit(BinaryOp.BIT_AND, p, g2)), g));
            p = keep(body, new Expr.Select(below, bit(BinaryOp.BIT_AND, p, p2), p));
        }
        return g;
    }

    private Expr[] increment(Body body, Expr[] limbs, Expr carry) {
        Expr[] out = new Expr[limbs.length];
        for (int t = 0; t < limbs.length; t++) {
            out[t] = keep(body, add(limbs[t], carry));
            carry = t + 1 < limbs.length ? keep(body, addCarry(limbs[t], carry)) : null;
        }
        return out;
    }

    /**
     * The product, from the magnitudes. Their runs of {@code j} limbs, the narrowest power of two that holds the wider
     * magnitude in {@value #LANES} runs, go one to a lane; the narrower magnitude's runs are passed to every lane in
     * turn while the other's go round the subgroup, so at step {@code s} lane {@code l} multiplies run {@code s} by run
     * {@code l - s}. Below the middle that is column {@code l}'s, above it column {@code l + 32}'s.
     */
    private Expr[] product(Body body, Expr[] a, BigType aType, Expr[] b, BigType bType) {
        Expr aSign = sign(body, a);
        Expr bSign = sign(body, b);
        Expr[] ma = negateIf(body, a, aSign);
        Expr[] mb = negateIf(body, b, bSign);
        int aw = magnitudeWords(aType);
        int bw = magnitudeWords(bType);
        if (aw > bw) {
            Expr[] swap = ma;
            ma = mb;
            mb = swap;
            int w = aw;
            aw = bw;
            bw = w;
        }
        int j = 1;
        while (LANES * j < bw) {
            j *= 2;
        }
        Expr[] runA = spread(body, ma, j);
        Expr[] runB = spread(body, mb, j);
        int steps = (aw + j - 1) / j;

        Expr[] low = zeros(2 * j + 1);
        Expr[] high = zeros(2 * j + 1);
        Expr[] passing = runB.clone();
        Expr back = previous(body, 1);
        for (int s = 0; s < steps; s++) {
            if (s > 0) {
                for (int t = 0; t < j; t++) {
                    passing[t] = shuffle(body, passing[t], back);
                }
            }
            Expr[] given = new Expr[j];
            for (int t = 0; t < j; t++) {
                given[t] = shuffle(body, runA[t], i(s));
            }
            Expr[] p = unsignedProduct(body, given, passing);
            Expr below = keep(body, new Expr.Select(lt(lane(), i(s)), ZERO, ONES));
            Expr above = keep(body, new Expr.Unary(UnaryOp.NOT, below));
            Expr[] toLow = new Expr[2 * j + 1];
            Expr[] toHigh = new Expr[2 * j + 1];
            for (int q = 0; q < 2 * j; q++) {
                toLow[q] = keep(body, bit(BinaryOp.BIT_AND, p[q], below));
                toHigh[q] = s == 0 ? ZERO : keep(body, bit(BinaryOp.BIT_AND, p[q], above));
            }
            toLow[2 * j] = ZERO;
            toHigh[2 * j] = ZERO;
            low = plainSum(body, low, toLow);
            if (s > 0) {
                high = plainSum(body, high, toHigh);
            }
        }
        Expr[][] columns = settle(body, low, high, j);
        return negateIf(body, gather(body, columns[0], columns[1], j), keep(body, bit(BinaryOp.BIT_XOR, aSign, bSign)));
    }

    /**
     * The runs of {@code j} limbs that start at lane {@code l}'s columns {@code l} and {@code l + 32}, each lane's
     * accumulators holding {@code 2j + 1} limbs from there: column {@code m} takes its own accumulator's low {@code j},
     * the next column down's next {@code j}, and the top limb of the one below that, and what that carries is settled by
     * a scan over the low columns and then the high.
     */
    private Expr[][] settle(Body body, Expr[] low, Expr[] high, int j) {
        Expr p1 = previous(body, 1);
        Expr p2 = previous(body, 2);
        Expr past1 = keep(body, gt(lane(), i(0)));
        Expr past2 = keep(body, gt(lane(), i(1)));
        Expr[] lowB = zeros(j + 1);
        Expr[] highB = zeros(j + 1);
        for (int t = 0; t < j; t++) {
            Expr l1 = shuffle(body, low[j + t], p1);
            Expr h1 = shuffle(body, high[j + t], p1);
            lowB[t] = keep(body, new Expr.Select(past1, l1, ZERO));
            highB[t] = keep(body, new Expr.Select(past1, h1, l1)); // column 32's is lane 31's low
        }
        Expr l2 = shuffle(body, low[2 * j], p2);
        Expr h2 = shuffle(body, high[2 * j], p2);
        Expr[] lowC = zeros(j + 1);
        Expr[] highC = zeros(j + 1);
        lowC[0] = keep(body, new Expr.Select(past2, l2, ZERO));
        highC[0] = keep(body, new Expr.Select(past2, h2, l2));
        Expr[] lowV = plainSum(body, plainSum(body, pad(Arrays.copyOf(low, j), j + 1), lowB), lowC);
        Expr[] highV = plainSum(body, plainSum(body, pad(Arrays.copyOf(high, j), j + 1), highB), highC);

        // Each column's carry, at most 2, goes up one; what that carries on is 0 or 1.
        Expr lowCarry = shuffle(body, lowV[j], p1);
        Expr highCarry = shuffle(body, highV[j], p1);
        Expr[] lw = plainSum(body, pad(Arrays.copyOf(lowV, j), j + 1),
                pad(new Expr[] {keep(body, new Expr.Select(past1, lowCarry, ZERO))}, j + 1));
        Expr[] hw = plainSum(body, pad(Arrays.copyOf(highV, j), j + 1),
                pad(new Expr[] {keep(body, new Expr.Select(past1, highCarry, lowCarry))}, j + 1));
        Expr lowPasses = allOnes(body, lw, j);
        Expr highPasses = allOnes(body, hw, j);
        Expr lowOut = carries(body, lw[j], lowPasses);
        Expr total = shuffle(body, lowOut, i(LANES - 1));
        Expr firstHigh = keep(body, new Expr.Select(past1, hw[j],
                bit(BinaryOp.BIT_OR, hw[j], bit(BinaryOp.BIT_AND, highPasses, total))));
        Expr highOut = carries(body, firstHigh, highPasses);
        Expr lowIn = keep(body, new Expr.Select(past1, shuffle(body, lowOut, p1), ZERO));
        Expr highIn = keep(body, new Expr.Select(past1, shuffle(body, highOut, p1), total));
        return new Expr[][] {increment(body, Arrays.copyOf(lw, j), lowIn), increment(body, Arrays.copyOf(hw, j), highIn)};
    }

    /** Each lane's {@code k} limbs, from columns of {@code j}: lane {@code l} takes columns {@code l * k / j} onward. */
    private Expr[] gather(Body body, Expr[] low, Expr[] high, int j) {
        int d = k / j;
        Expr[] out = new Expr[k];
        for (int w = 0; w < d; w++) {
            Expr column = keep(body, add(mul(lane(), i(d)), i(w)));
            Expr from = keep(body, bit(BinaryOp.BIT_AND, column, i(LANES - 1)));
            Expr isLow = keep(body, lt(column, i(LANES)));
            Expr isHigh = keep(body, lt(column, i(2 * LANES)));
            for (int t = 0; t < j; t++) {
                Expr l = shuffle(body, low[t], from);
                Expr h = shuffle(body, high[t], from);
                out[w * j + t] = keep(body, new Expr.Select(isLow, l, new Expr.Select(isHigh, h, ZERO)));
            }
        }
        return out;
    }

    /** A non-negative number's limbs, from {@code k} a lane to {@code j} a lane: lane {@code l}'s run is limb {@code l * j}'s. */
    private Expr[] spread(Body body, Expr[] limbs, int j) {
        int d = k / j;
        if (d == 1) {
            return limbs;
        }
        Expr from = keep(body, div(lane(), i(d)));
        Expr part = keep(body, Body.mod(lane(), i(d)));
        Expr[] out = new Expr[j];
        for (int t = 0; t < j; t++) {
            Expr picked = ZERO;
            for (int r = d - 1; r >= 0; r--) {
                Expr moved = shuffle(body, limbs[r * j + t], from);
                picked = r == d - 1 ? moved : new Expr.Select(eq(part, i(r)), moved, picked);
            }
            out[t] = keep(body, picked);
        }
        return out;
    }

    private static Expr[] unsignedProduct(Body body, Expr[] a, Expr[] b) {
        Expr[] out = new Expr[a.length + b.length];
        for (int x = 0; x < a.length; x++) {
            Expr carry = null;
            for (int y = 0; y < b.length; y++) {
                int column = x + y;
                Expr low = keep(body, mul(a[x], b[y]));
                Expr high = mulHigh(a[x], b[y]);
                for (Expr addend : new Expr[] {out[column], carry}) {
                    if (addend != null) {
                        high = add(high, addCarry(low, addend)); // cannot wrap: the column fits two limbs
                        low = keep(body, add(low, addend));
                    }
                }
                out[column] = low;
                carry = keep(body, high);
            }
            out[x + b.length] = carry;
        }
        for (int q = 0; q < out.length; q++) {
            out[q] = out[q] == null ? ZERO : out[q];
        }
        return out;
    }

    /** {@code a + b} within one lane, of equal lengths, the carry out of the top dropped. */
    private static Expr[] plainSum(Body body, Expr[] a, Expr[] b) {
        Expr[] out = new Expr[a.length];
        Expr carry = null;
        for (int t = 0; t < a.length; t++) {
            Expr p = keep(body, add(a[t], b[t]));
            out[t] = carry == null ? p : keep(body, add(p, carry));
            if (t + 1 < a.length) {
                Expr c = addCarry(a[t], b[t]);
                carry = keep(body, carry == null ? c : add(c, addCarry(p, carry)));
            }
        }
        return out;
    }

    /** {@code limbs} negated where {@code mask} is all ones, kept where it is 0. */
    private Expr[] negateIf(Body body, Expr[] limbs, Expr mask) {
        Expr[] flipped = new Expr[k];
        for (int t = 0; t < k; t++) {
            flipped[t] = keep(body, bit(BinaryOp.BIT_XOR, limbs[t], mask));
        }
        return sum(body, flipped, zeros(k), keep(body, bit(BinaryOp.BIT_AND, mask, ONE)));
    }

    /** All ones if the number is negative, else 0, in every lane. */
    private Expr sign(Body body, Expr[] limbs) {
        return keep(body, new Expr.Select(gt(shift(BinaryOp.SHIFT_RIGHT, top(body, limbs), 31), ZERO), ONES, ZERO));
    }

    /** The highest limb, the last lane's last, in every lane. */
    private Expr top(Body body, Expr[] limbs) {
        return shuffle(body, limbs[k - 1], i(LANES - 1));
    }

    /** Nonzero in every lane when the number is {@code 2^bits} or more in magnitude, as {@link LimbLowering} has it. */
    private Expr outside(Body body, Expr[] limbs, int bits) {
        Expr sign = sign(body, limbs);
        int limb = bits / 32;
        Expr mask = word((1 << bits % 32) - 1);
        Expr high = ZERO;
        Expr low = ZERO;
        for (int t = 0; t < k; t++) {
            Expr word = limbIndex(body, t);
            Expr flipped = bit(BinaryOp.BIT_XOR, limbs[t], sign);
            high = keep(body, bit(BinaryOp.BIT_OR, high, new Expr.Select(gt(word, i(limb)), flipped,
                    new Expr.Select(eq(word, i(limb)), shift(BinaryOp.SHIFT_RIGHT, flipped, bits % 32), ZERO))));
            low = keep(body, bit(BinaryOp.BIT_OR, low, new Expr.Select(lt(word, i(limb)), limbs[t],
                    new Expr.Select(eq(word, i(limb)), bit(BinaryOp.BIT_AND, limbs[t], mask), ZERO))));
        }
        Expr anyHigh = v(body.subgroup("high", SubgroupOp.OR, Scan.REDUCE, high));
        Expr anyLow = v(body.subgroup("low", SubgroupOp.OR, Scan.REDUCE, low));
        return keep(body, bit(BinaryOp.BIT_OR, anyHigh, new Expr.Select(eq(anyLow, ZERO), sign, ZERO)));
    }

    private Expr allOnes(Body body, Expr[] limbs, int n) {
        Expr all = ONE;
        for (int t = 0; t < n; t++) {
            all = keep(body, bit(BinaryOp.BIT_AND, all, new Expr.Select(eq(limbs[t], ONES), ONE, ZERO)));
        }
        return all;
    }

    // --- small things ------------------------------------------------------------------------------------------

    /** The number's limb this lane holds as its {@code t}-th. */
    private Expr limbIndex(Body body, int t) {
        return keep(body, add(mul(lane(), i(k)), i(t)));
    }

    /** The lane {@code d} below this one, round the subgroup. */
    private static Expr previous(Body body, int d) {
        return keep(body, bit(BinaryOp.BIT_AND, add(lane(), i(LANES - d)), i(LANES - 1)));
    }

    private static Expr shuffle(Body body, Expr value, Expr lane) {
        return value instanceof Expr.ConstInt ? value : v(body.shuffle("x", Kind.INDEX, value, lane));
    }

    private static Expr index(Expr base, Expr stride, Expr word) {
        Type type = base.type();
        Expr w = word.type().equals(type) ? word : new Expr.Bitcast(word, type);
        Expr s = stride.type().equals(type) ? stride : new Expr.Bitcast(stride, type);
        return add(base, mul(w, s));
    }

    private static Expr asWord(Expr word) {
        return word.type().equals(U32) ? word : new Expr.Bitcast(word, U32);
    }

    private static int magnitudeWords(BigType type) {
        return Math.max(1, (type.bits() + 31) / 32);
    }

    private static Expr[] zeros(int n) {
        Expr[] out = new Expr[n];
        Arrays.fill(out, ZERO);
        return out;
    }

    private static Expr[] pad(Expr[] limbs, int n) {
        Expr[] out = Arrays.copyOf(limbs, n);
        for (int t = limbs.length; t < n; t++) {
            out[t] = ZERO;
        }
        return out;
    }

    private static Expr bit(BinaryOp op, Expr a, Expr b) {
        return new Expr.Binary(op, a, b);
    }

    private static Expr shift(BinaryOp op, Expr a, int by) {
        return new Expr.Binary(op, a, word(by));
    }

    private static Expr word(int bits) {
        return new Expr.ConstInt(U32, Integer.toUnsignedLong(bits));
    }

    private static Expr keep(Body body, Expr value) {
        return value instanceof Expr.ConstInt ? value : v(body.let("w", value));
    }

    private void requireHeld(BigType type, String what) {
        if (type.words() > LANES * k) {
            throw new IllegalArgumentException(what + " of " + type.bits() + " bits is wider than the " + bits()
                    + " this lowering holds");
        }
    }

    private static void requireFits(BigExpr value, BigType type, String what) {
        if (value.type().bits() > type.bits()) {
            throw new IllegalArgumentException(what + " is " + type + ", too narrow for a value of " + value.type()
                    + ": fit it");
        }
    }

    private static UnsupportedOperationException refused(String what) {
        return new UnsupportedOperationException(what + " is not done with a number spread over a subgroup");
    }
}
