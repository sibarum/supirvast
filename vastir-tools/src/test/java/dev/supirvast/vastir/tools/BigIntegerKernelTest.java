package dev.supirvast.vastir.tools;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigLowering;
import dev.supirvast.vastir.exact.BigOp;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.BigVar;
import dev.supirvast.vastir.exact.LimbLowering;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.load;
import static dev.supirvast.vastir.build.Body.mul;
import static dev.supirvast.vastir.build.Body.not;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Big integers in a kernel ({@link BigExpr}) lowered to limbs: CPU (Truffle) vs GPU (Vulkan) vs {@link BigInteger}.
 * The bounds are on and beside limb boundaries, alike and unalike; the values are what limbs get wrong (zero, one, all
 * ones, carries that run the whole width, the ends of the bound, both signs) and random ones; the shifts run from 0
 * past the width, by amounts known when the kernel is built and not.
 */
class BigIntegerKernelTest {

    private static final int MAX_SHIFT = 100;
    private static final BigInteger ONE = BigInteger.ONE;

    /** What a kernel computes: a result's bound, and its value from the case's. */
    private record Result(String name, BigType type, Reference reference) {}

    /** The exact value, or null where the kernel's is undefined. */
    private interface Reference {
        BigInteger of(BigInteger a, BigInteger b, int s);
    }

    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer A = new Buffer("a", 1);
    private static final Buffer B = new Buffer("b", 2, Type.uint32());
    private static final Buffer S = new Buffer("s", 3);
    private static final Buffer COUNT = new Buffer("count", 4);

    @ParameterizedTest
    @CsvSource({"31,31", "32,32", "63,64", "65,20", "20,130", "255,255", "256,100", "1023,1023"})
    void everyOperationIsExact(int aBits, int bBits) {
        Program program = new Program(aBits, bBits);
        BigExpr a = program.a;
        BigExpr b = program.b;
        Expr s = program.s;
        program.give("a + b", BigExpr.add(a, b), (x, y, n) -> x.add(y));
        program.give("a - b", BigExpr.sub(a, b), (x, y, n) -> x.subtract(y));
        program.give("a * b", BigExpr.mul(a, b), (x, y, n) -> x.multiply(y));
        program.give("-a", BigExpr.neg(a), (x, y, n) -> x.negate());
        program.give("a * a - b * 7", BigExpr.sub(BigExpr.mul(a, a), BigExpr.mul(b, BigExpr.constant(7))),
                (x, y, n) -> x.multiply(x).subtract(y.multiply(BigInteger.valueOf(7))));
        program.give("a * -3", BigExpr.mul(a, BigExpr.constant(-3)), (x, y, n) -> x.multiply(BigInteger.valueOf(-3)));
        for (int amount : new int[] {0, 1, 32, 45, 64}) {
            program.give("a << " + amount, BigExpr.shl(a, amount), (x, y, n) -> x.shiftLeft(amount));
            program.give("a >> " + amount, BigExpr.shr(a, amount), (x, y, n) -> x.shiftRight(amount));
        }
        program.give("a << s", new BigExpr.Shift(BigOp.SHIFT_LEFT, a, s, MAX_SHIFT), (x, y, n) -> x.shiftLeft(n));
        program.give("a >> s", new BigExpr.Shift(BigOp.SHIFT_RIGHT, a, s, MAX_SHIFT), (x, y, n) -> x.shiftRight(n));
        program.give("a + b - b, fitted", BigExpr.fit(BigExpr.sub(BigExpr.add(a, b), b), aBits), (x, y, n) -> x);
        program.give("a < b", program.big.less(program.body, a, b), (x, y, n) -> flag(x.compareTo(y) < 0));
        program.give("b < a", program.big.less(program.body, b, a), (x, y, n) -> flag(y.compareTo(x) < 0));
        program.give("a = b", program.big.equal(program.body, a, b), (x, y, n) -> flag(x.equals(y)));
        program.give("a < 0", program.big.less(program.body, a, BigExpr.constant(0)), (x, y, n) -> flag(x.signum() < 0));
        program.run();
    }

    /**
     * Division, exact division and the GCD. Beside the usual values, numbers made of the limbs that put an estimated
     * quotient limb wrong (zero, all ones, the top bit alone, all but it), and dividends at and beside a multiple.
     */
    @ParameterizedTest
    @CsvSource({"31,31", "32,32", "64,64", "65,20", "20,130", "128,96", "255,255", "256,100", "511,300"})
    void divisionIsExact(int aBits, int bBits) {
        Program program = new Program(aBits, bBits);
        BigLowering big = program.big;
        Body body = program.body;
        big.guard(body);
        BigLowering.Division division = big.divide(body, "d", program.a, program.b);
        program.give("a / b", BigExpr.v(division.quotient()), (a, b, s) -> b.signum() == 0 ? null : a.divide(b));
        program.give("a % b", BigExpr.v(division.remainder()), (a, b, s) -> b.signum() == 0 ? null : a.remainder(b));
        program.give("b is not zero", big.fitted(body), (a, b, s) -> flag(b.signum() != 0));
        program.give("a / b, exact", BigExpr.v(big.divideExact(body, "e", program.a, program.b)),
                (a, b, s) -> b.signum() == 0 || a.remainder(b).signum() != 0 ? null : a.divide(b));
        program.give("a * b / b, exact", BigExpr.v(big.divideExact(body, "e", BigExpr.mul(program.a, program.b),
                program.b)), (a, b, s) -> b.signum() == 0 ? null : a);
BigType aBound = new BigType(aBits);
program.give("a * b / b, exact, stated", BigExpr.v(big.divideExact(body, "e",
        BigExpr.mul(program.a, program.b), program.b, aBound)), (a, b, s) -> b.signum() == 0 ? null : a);
BigType narrow = new BigType(aBits / 2);
program.give("a / b, exact, stated narrow", BigExpr.v(big.divideExact(body, "e", program.a, program.b, narrow)),
        (a, b, s) -> b.signum() == 0 || a.remainder(b).signum() != 0 || !narrow.holds(a.divide(b)) ? null
                : a.divide(b));
program.give("a / b, exact, stated wider", BigExpr.v(big.divideExact(body, "e", program.a, program.b,
        new BigType(aBits + 64))), (a, b, s) -> b.signum() == 0 || a.remainder(b).signum() != 0 ? null
                : a.divide(b));
program.give("a / -24", BigExpr.v(big.divide(body, "c", program.a, BigExpr.constant(-24)).quotient()),
                (a, b, s) -> a.divide(BigInteger.valueOf(-24)));
        program.give("gcd(a, b)", BigExpr.v(big.gcd(body, "g", program.a, program.b)), (a, b, s) -> a.gcd(b));
        program.give("gcd(a * 12, b * 12)", BigExpr.v(big.gcd(body, "g", BigExpr.mul(program.a, BigExpr.constant(12)),
                BigExpr.mul(program.b, BigExpr.constant(12)))), (a, b, s) -> a.gcd(b).multiply(BigInteger.valueOf(12)));

        Random random = new Random(2);
        for (int c = 0; c < 1500; c++) {
            BigInteger b = awkward(1 + random.nextInt(bBits), random);
            program.also(awkward(1 + random.nextInt(aBits), random), b);
            BigInteger multiple = awkward(Math.max(1, aBits - b.bitLength()), random).multiply(b);
            program.also(multiple.add(BigInteger.valueOf(random.nextInt(3) - 1)), b);
            program.also(multiple.add(b).subtract(ONE), b);
        }
        // Where the estimate is still one too many after its check: each limb of these needs the divisor added back.
        for (int k = 64; k + 64 <= Math.min(aBits + 32, bBits + 64); k += 32) {
            BigInteger b = ONE.shiftLeft(k + 31).add(ONE);
            program.also(ONE.shiftLeft(k + 63).subtract(ONE.shiftLeft(k + 31)), b);
            program.also(b.multiply(ONE.shiftLeft(32).subtract(ONE)).subtract(ONE), b);
        }
        program.run();
    }

    private static BigInteger awkward(int bits, Random random) {
        BigInteger value = BigInteger.ZERO;
        for (int k = 0; k < bits; k += 32) {
            long limb = switch (random.nextInt(8)) {
                case 0, 1 -> 0;
                case 2 -> 1;
                case 3 -> 0x7FFFFFFFL;
                case 4 -> 0x80000000L;
                case 5 -> 0xFFFFFFFEL;
                case 6 -> 0xFFFFFFFFL;
                default -> random.nextInt() & 0xFFFFFFFFL;
            };
            value = value.shiftLeft(32).add(BigInteger.valueOf(limb));
        }
        value = value.mod(ONE.shiftLeft(bits));
        return random.nextBoolean() ? value : value.negate();
    }

    /** Variables assigned in loops, one of them run for as long as a comparison says. */
    @Test
    void loopsKeepExactNumbers() {
        Program program = new Program(40, 40);
        Body body = program.body;
        BigLowering big = program.big;

        // ((1 * a + b) * a + b)... s % 8 times, in 320 bits.
        BigType wide = new BigType(330);
        BigVar sum = big.let(body, "sum", wide, BigExpr.constant(1));
        LocalVar k = body.let("k", Body.mod(program.s, i(8)));
        body.loop(Body.gt(Body.v(k), i(0)), pass -> {
            big.set(pass, sum, BigExpr.fit(BigExpr.add(BigExpr.mul(BigExpr.v(sum), program.a), program.b), 330));
            pass.set(k, Body.sub(Body.v(k), i(1)));
        });
        program.give("horner", BigExpr.v(sum), (a, b, s) -> {
            BigInteger value = ONE;
            for (int n = s % 8; n > 0; n--) {
                value = value.multiply(a).add(b);
            }
            return value;
        });

        // The least power of two above a * b, found by doubling: a loop that a comparison ends.
        BigVar product = big.let(body, "product", BigExpr.mul(program.a, program.b));
        BigVar power = big.let(body, "power", new BigType(81), BigExpr.constant(1));
        LocalVar going = body.let("going", not(big.less(body, BigExpr.v(product), BigExpr.v(power))));
        body.loop(Body.v(going), pass -> {
            big.set(pass, power, BigExpr.fit(BigExpr.shl(BigExpr.v(power), 1), 81));
            pass.set(going, not(big.less(pass, BigExpr.v(product), BigExpr.v(power))));
        });
        program.give("power", BigExpr.v(power), (a, b, s) -> {
            BigInteger value = ONE;
            while (value.compareTo(a.multiply(b)) <= 0) {
                value = value.shiftLeft(1);
            }
            return value;
        });

        // Each from the other: read before either is written.
        body.when(Body.gt(program.s, i(50)), then -> {
            big.set(then, sum, BigExpr.fit(BigExpr.shr(BigExpr.v(sum), 32), 330));
            big.set(then, product, BigExpr.neg(BigExpr.v(product)));
        });
        program.give("product", BigExpr.v(product), (a, b, s) -> s > 50 ? a.multiply(b).negate() : a.multiply(b));
        program.give("limb moved down", BigExpr.shr(BigExpr.v(sum), 300), (a, b, s) -> {
            BigInteger value = ONE;
            for (int n = s % 8; n > 0; n--) {
                value = value.multiply(a).add(b);
            }
            return value.shiftRight(s > 50 ? 332 : 300);
        });
        program.run();
    }

    /** The guard, at each of many bounds, on values at, beside and far from every one of them. */
    @Test
    void theGuardIsExactAtTheBound() {
        Program program = new Program(300, 20);
        for (int bits : new int[] {0, 1, 20, 31, 32, 33, 63, 64, 65, 255, 256, 299}) {
            program.big.guard(program.body);
            BigType type = new BigType(bits);
            program.give("a in " + bits, BigExpr.fit(program.a, bits), (a, b, s) -> type.holds(a) ? a : null);
            program.give("fitted " + bits, program.big.fitted(program.body), (a, b, s) -> flag(type.holds(a)));
            for (int delta = -1; delta <= 1; delta++) {
                BigInteger edge = ONE.shiftLeft(bits).add(BigInteger.valueOf(delta));
                program.also(edge);
                program.also(edge.negate());
            }
        }
        program.run();
    }

    /** Once lost it stays lost, whatever fits after; a branch not taken loses nothing; and a loop can end on it. */
    @Test
    void theGuardHoldsThroughLoopsAndBranches() {
        Program program = new Program(40, 40);
        Body body = program.body;
        BigLowering big = program.big;
        big.guard(body);

        // (1 * a + b) * a + b... s % 8 times at most, in 100 bits, for as long as it fits.
        BigVar sum = big.let(body, "sum", new BigType(100), BigExpr.constant(1));
        LocalVar k = body.let("k", Body.mod(program.s, i(8)));
        LocalVar going = body.let("going", Body.gt(Body.v(k), i(0)));
        body.loop(Body.v(going), pass -> {
            big.set(pass, sum, BigExpr.fit(BigExpr.add(BigExpr.mul(BigExpr.v(sum), program.a), program.b), 100));
            pass.set(k, Body.sub(Body.v(k), i(1)));
            pass.set(going, Body.and(Body.gt(Body.v(k), i(0)), big.fitted(pass)));
        });
        body.when(Body.gt(program.s, i(50)), then -> big.let(then, "narrow", BigExpr.fit(program.a, 30)));
        big.let(body, "after", BigExpr.fit(BigExpr.sub(program.a, program.a), 1)); // fits, and changes nothing

        Reference reference = (a, b, s) -> {
            BigInteger value = ONE;
            for (int n = s % 8; n > 0; n--) {
                value = value.multiply(a).add(b);
                if (!new BigType(100).holds(value)) {
                    return null;
                }
            }
            return s > 50 && !new BigType(30).holds(a) ? null : value;
        };
        program.give("sum", BigExpr.v(sum), reference);
        program.give("fitted", big.fitted(body), (a, b, s) -> flag(reference.of(a, b, s) != null));
        program.run();
    }

    private static BigInteger flag(boolean value) {
        return value ? ONE : BigInteger.ZERO;
    }

    /** One kernel: its operands loaded, then what it is told to give, each result after the last in the output. */
    private static final class Program {
        final Body body = new Body();
        final BigLowering big = new LimbLowering();
        final BigType aType;
        final BigType bType;
        final BigExpr a;
        final BigExpr b;
        final Expr s;
        private final Expr gid = new Expr.InvocationId();
        private final List<Result> results = new ArrayList<>();
        private final List<Runnable> stores = new ArrayList<>();
        private final List<BigInteger[]> extra = new ArrayList<>();
        private int words = 0;

        Program(int aBits, int bBits) {
            aType = new BigType(aBits);
            bType = new BigType(bBits);
            // a with its words together; b with every number's same word together, the stride the count of cases.
            a = BigExpr.v(big.let(body, "a", new BigExpr.Load(A, mul(gid, i(aType.words())), i(1), aType)));
            b = BigExpr.v(big.let(body, "b", new BigExpr.Load(B, gid, load(COUNT, i(0)), bType)));
            s = Body.v(body.let("s", load(S, gid)));
        }

        /** One more value for {@code a}, if its type holds it. */
        void also(BigInteger value) {
            also(value, ONE);
        }

        void also(BigInteger x, BigInteger y) {
            if (aType.holds(x) && bType.holds(y)) {
                extra.add(new BigInteger[] {x, y});
            }
        }

        void give(String name, BigExpr value, Reference reference) {
            BigExpr kept = BigExpr.v(big.let(body, "r", value));
            give(name, value.type(), reference, (first, total) ->
                    big.store(body, OUT, add(mul(gid, i(total)), i(first)), i(1), kept.type(), kept));
        }

        void give(String name, Expr flag, Reference reference) {
            give(name, new BigType(1), reference, (first, total) ->
                    body.store(OUT, add(mul(gid, i(total)), i(first)), new Expr.Select(flag, i(1), i(0))));
        }

        private interface Store {
            void at(int first, int total);
        }

        /** Stores wait until every result has its place; what they store was computed where it was given. */
        private void give(String name, BigType type, Reference reference, Store store) {
            int first = words;
            results.add(new Result(name, type, reference));
            words += type.words();
            stores.add(() -> store.at(first, words));
        }

        void run() {
            stores.forEach(Runnable::run);
            Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()), body.finish());
            byte[] spirv = new CoreToSpirv()
                    .lower(new CoreModule().addEntryPoint(EntryPoint.compute(kernel, 1, 1, 1))).toByteArray();
            NativeTools tools = new NativeTools();
            if (tools.isAvailable()) {
                NativeTools.ValidationResult validation = tools.validate(spirv);
                assertTrue(validation.valid(), () -> "spirv-val rejected the kernel:\n" + validation.output());
            }

            Random random = new Random(1);
            List<BigInteger[]> cases = new ArrayList<>();
            for (BigInteger x : values(aType, random)) {
                for (BigInteger y : values(bType, random)) {
                    cases.add(new BigInteger[] {x, y});
                }
            }
            cases.addAll(extra);
            for (BigInteger x : values(aType, random)) { // alike, or as near as the bounds allow
                if (bType.holds(x)) {
                    cases.add(new BigInteger[] {x, x});
                }
            }
            int n = cases.size();
            int[] aWords = new int[n * aType.words()];
            int[] bWords = new int[n * bType.words()];
            int[] shifts = new int[n];
            for (int c = 0; c < n; c++) {
                System.arraycopy(aType.encode(cases.get(c)[0]), 0, aWords, c * aType.words(), aType.words());
                int[] encoded = bType.encode(cases.get(c)[1]);
                for (int k = 0; k < encoded.length; k++) {
                    bWords[c + k * n] = encoded[k];
                }
                shifts[c] = c % (MAX_SHIFT + 1);
            }

            CallTarget cpu = new CoreToTruffle().lowerKernel(kernel, List.of(OUT, A, B, S, COUNT));
            int[][] buffers = {new int[n * words], aWords.clone(), bWords.clone(), shifts.clone(), {n}};
            for (int c = 0; c < n; c++) {
                cpu.call(c, buffers);
            }
            check("CPU", cases, shifts, buffers[0]);

            VulkanCompute vulkan = new VulkanCompute();
            assumeTrue(vulkan.isAvailable(), "no Vulkan compute device available");
            int[][] gpu = vulkan.executeKernel(spirv, "main",
                    new int[][] {new int[n * words], aWords, bWords, shifts, {n}}, n);
            check("GPU", cases, shifts, gpu[0]);
        }

        private void check(String where, List<BigInteger[]> cases, int[] shifts, int[] out) {
            for (int c = 0; c < cases.size(); c++) {
                BigInteger x = cases.get(c)[0];
                BigInteger y = cases.get(c)[1];
                int at = c * words;
                for (Result result : results) {
                    int[] got = Arrays.copyOfRange(out, at, at + result.type().words());
                    at += got.length;
                    BigInteger expected = result.reference().of(x, y, shifts[c]);
                    if (expected == null) {
                        continue;
                    }
                    assertTrue(result.type().holds(expected), () -> result.name() + " is outside its own bound");
                    String what = where + " " + result.name() + ", a=" + x + " b=" + y + " s=" + shifts[c];
                    assertEquals(expected, result.type().decode(got), what);
                }
            }
        }
    }

    private static List<BigInteger> values(BigType type, Random random) {
        int bits = type.bits();
        List<BigInteger> positive = new ArrayList<>(List.of(BigInteger.ZERO, ONE, BigInteger.TWO,
                ONE.shiftLeft(bits).subtract(ONE), ONE.shiftLeft(bits - 1)));
        for (int limb : new int[] {32, bits / 64 * 32}) {
            if (limb > 0 && limb < bits) {
                positive.add(ONE.shiftLeft(limb)); // and its neighbour: all ones below, so a carry runs through
                positive.add(ONE.shiftLeft(limb).subtract(ONE));
            }
        }
        for (int k = 0; k < 6; k++) {
            positive.add(new BigInteger(bits, random));
            positive.add(new BigInteger(random.nextInt(bits + 1), random));
        }
        List<BigInteger> all = new ArrayList<>(positive);
        positive.forEach(value -> all.add(value.negate()));
        return all.stream().distinct().toList();
    }
}
