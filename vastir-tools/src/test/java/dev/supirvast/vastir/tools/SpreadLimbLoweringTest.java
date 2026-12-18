package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.BigVar;
import dev.supirvast.vastir.exact.SpreadLimbLowering;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.BiConsumer;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.mul;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Big integers spread over a subgroup, a number to its 32 lanes: CPU == GPU == {@link BigInteger}. */
class SpreadLimbLoweringTest {

    private static final int LANES = SpreadLimbLowering.LANES;
    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer FLAGS = new Buffer("flags", 1);
    private static final Buffer IN = new Buffer("in", 2);
    private static final int TESTS = 4;

    /**
     * Sums, differences, products and constants, at capacities from one limb a lane to sixteen. The widths are chosen to
     * give a product every way of running: runs as wide as a lane's limbs and narrower, one magnitude much the shorter.
     */
    @ParameterizedTest(name = "{0} bits held, {1} by {2}")
    @CsvSource({"900, 300, 300", "1023, 500, 510", "2047, 1000, 1000", "4095, 2000, 2000", "4095, 100, 3900",
            "4095, 1023, 1025", "4095, 1024, 1024", "4095, 1024, 600", "8191, 4000, 4000", "16000, 4000, 4000", "16000, 33, 7000"})
    void ringOperationsAreAsBigInteger(int capacity, int xBits, int yBits) {
        BigType xType = new BigType(xBits);
        BigType yType = new BigType(yBits);
        List<BigInteger[]> pairs = pairs(xBits, yBits);
        int n = pairs.size();
        BigType[] types = new BigType[3];
        Function kernel = kernel(capacity, (body, big) -> {
            Expr number = SpreadLimbLowering.number();
            int inWords = xType.words() + yType.words();
            BigVar x = big.let(body, "x", new BigExpr.Load(IN, mul(number, i(inWords)), i(1), xType));
            BigVar y = big.let(body, "y", new BigExpr.Load(IN, add(mul(number, i(inWords)), i(xType.words())), i(1),
                    yType));
            BigExpr[] results = {
                    BigExpr.mul(BigExpr.v(x), BigExpr.v(y)),
                    BigExpr.sub(BigExpr.v(y), BigExpr.v(x)),
                    BigExpr.add(BigExpr.neg(BigExpr.mul(BigExpr.add(BigExpr.v(x), BigExpr.constant(-5)),
                            BigExpr.constant(1L << 40))), BigExpr.v(y)),
            };
            for (int r = 0; r < results.length; r++) {
                types[r] = results[r].type();
            }
            int at = 0;
            for (int r = 0; r < results.length; r++) {
                big.store(body, OUT, add(mul(number, i(outWords(types))), i(at)), i(1), types[r], results[r]);
                at += types[r].words();
            }
            Expr[] tests = {
                    big.less(body, BigExpr.v(x), BigExpr.v(y)),
                    big.less(body, BigExpr.v(y), BigExpr.v(x)),
                    big.equal(body, BigExpr.v(x), BigExpr.v(y)),
                    big.equal(body, BigExpr.sub(BigExpr.v(x), BigExpr.v(y)), BigExpr.constant(-1)),
            };
            for (int t = 0; t < TESTS; t++) {
                body.store(FLAGS, add(mul(number, i(TESTS)), i(t)), new Expr.Select(tests[t], i(1), i(0)));
            }
        });
        int[] in = new int[n * (xType.words() + yType.words())];
        for (int item = 0; item < n; item++) {
            int base = item * (xType.words() + yType.words());
            System.arraycopy(xType.encode(pairs.get(item)[0]), 0, in, base, xType.words());
            System.arraycopy(yType.encode(pairs.get(item)[1]), 0, in, base + xType.words(), yType.words());
        }
        int[][] columns = {new int[n * outWords(types)], new int[n * TESTS], in};
        for (int[][] result : runEach(kernel, columns, n)) {
            for (int item = 0; item < n; item++) {
                BigInteger x = pairs.get(item)[0];
                BigInteger y = pairs.get(item)[1];
                BigInteger[] expected = {x.multiply(y), y.subtract(x),
                        x.add(BigInteger.valueOf(-5)).shiftLeft(40).negate().add(y)};
                int at = item * outWords(types);
                for (int r = 0; r < expected.length; r++) {
                    int[] words = new int[types[r].words()];
                    System.arraycopy(result[0], at, words, 0, words.length);
                    at += words.length;
                    assertEquals(expected[r], types[r].decode(words), "result " + r + " of " + x + " and " + y);
                }
                int[] flags = {x.compareTo(y) < 0 ? 1 : 0, y.compareTo(x) < 0 ? 1 : 0, x.equals(y) ? 1 : 0,
                        x.subtract(y).equals(BigInteger.ONE.negate()) ? 1 : 0};
                for (int t = 0; t < TESTS; t++) {
                    assertEquals(flags[t], result[1][item * TESTS + t], "test " + t + " of " + x + " and " + y);
                }
            }
        }
    }

    /** A fit is judged for each number by itself, in all its lanes alike, and lets -2^bits by no more than LimbLowering. */
    @ParameterizedTest(name = "{0} bits held, fitted to {1}")
    @CsvSource({"4095, 1500", "4095, 1504", "8191, 2047"})
    void eachNumberIsFittedByItself(int capacity, int fitBits) {
        BigType type = new BigType(fitBits);
        BigInteger limit = BigInteger.ONE.shiftLeft(fitBits);
        List<BigInteger[]> pairs = new ArrayList<>();
        int half = fitBits / 2;
        pairs.add(new BigInteger[] {limit.subtract(BigInteger.ONE), BigInteger.ONE}); // the most that fits
        pairs.add(new BigInteger[] {limit, BigInteger.ONE});
        pairs.add(new BigInteger[] {BigInteger.ONE.shiftLeft(half).negate(), BigInteger.ONE.shiftLeft(fitBits - half)});
        pairs.add(new BigInteger[] {limit.subtract(BigInteger.ONE).negate(), BigInteger.ONE});
        pairs.add(new BigInteger[] {BigInteger.ONE.shiftLeft(half + 1), BigInteger.ONE.shiftLeft(fitBits - half)});
        pairs.add(new BigInteger[] {BigInteger.ZERO, limit});
        Random random = new Random(fitBits);
        for (int k = 0; k < 18; k++) {
            int bits = fitBits / 2 - 3 + random.nextInt(6);
            pairs.add(new BigInteger[] {new BigInteger(bits, random).negate(), new BigInteger(fitBits - bits, random)});
        }
        BigType operand = new BigType(fitBits + 1);
        int n = pairs.size();
        Function kernel = kernel(capacity, (body, big) -> {
            Expr number = SpreadLimbLowering.number();
            BigExpr x = new BigExpr.Load(IN, mul(number, i(2 * operand.words())), i(1), operand);
            BigExpr y = new BigExpr.Load(IN, add(mul(number, i(2 * operand.words())), i(operand.words())), i(1), operand);
            big.guard(body);
            BigVar product = big.let(body, "product", new BigExpr.Fit(BigExpr.mul(x, y), type));
            big.store(body, OUT, mul(number, i(type.words())), i(1), type, BigExpr.v(product));
            body.store(FLAGS, number, new Expr.Select(big.fitted(body), i(1), i(0)));
        });
        int[] in = new int[n * 2 * operand.words()];
        for (int item = 0; item < n; item++) {
            System.arraycopy(operand.encode(pairs.get(item)[0]), 0, in, item * 2 * operand.words(), operand.words());
            System.arraycopy(operand.encode(pairs.get(item)[1]), 0, in, (item * 2 + 1) * operand.words(),
                    operand.words());
        }
        int[][] columns = {new int[n * type.words()], new int[n], in};
        for (int[][] result : runEach(kernel, columns, n)) {
            for (int item = 0; item < n; item++) {
                BigInteger product = pairs.get(item)[0].multiply(pairs.get(item)[1]);
                boolean fits = type.holds(product);
                assertEquals(fits ? 1 : 0, result[1][item], "whether " + product + " fits " + fitBits + " bits");
                if (fits) {
                    int[] words = new int[type.words()];
                    System.arraycopy(result[0], item * type.words(), words, 0, words.length);
                    assertEquals(product, type.decode(words));
                }
            }
        }
    }

    @Test
    void whatItDoesNotDoIsRefused() {
        Body body = new Body();
        SpreadLimbLowering big = new SpreadLimbLowering(4000);
        assertEquals(4095, big.bits());
        assertEquals(4, big.limbsPerLane());
        BigExpr x = new BigExpr.Load(IN, i(0), i(1), new BigType(1000));
        assertThrows(UnsupportedOperationException.class, () -> big.let(body, "s", BigExpr.shl(x, 3)));
        assertThrows(UnsupportedOperationException.class, () -> big.divide(body, "q", x, x));
        assertThrows(UnsupportedOperationException.class, () -> big.divideExact(body, "q", x, x));
        assertThrows(UnsupportedOperationException.class, () -> big.gcd(body, "g", x, x));
        assertThrows(UnsupportedOperationException.class, () -> big.sum(body, "s", x, 32));
        BigExpr wide = new BigExpr.Load(IN, i(0), i(1), new BigType(2100));
        assertThrows(IllegalArgumentException.class, () -> big.let(body, "p", BigExpr.mul(wide, wide)));
        assertThrows(IllegalArgumentException.class, () -> big.let(body, "p", new BigType(8000), x));
        assertEquals(1023, new SpreadLimbLowering(1).bits());
        assertEquals(16 * 1024 - 1, new SpreadLimbLowering(9000).bits());
    }

    // --- the harness -----------------------------------------------------------------------------------------------

    /** Edges, carries that run the whole width either way, and random numbers, an even count of pairs. */
    private static List<BigInteger[]> pairs(int xBits, int yBits) {
        Random random = new Random(31L * xBits + yBits);
        List<BigInteger> xs = edges(xBits, random);
        List<BigInteger> ys = edges(yBits, random);
        List<BigInteger[]> pairs = new ArrayList<>();
        for (BigInteger x : xs) {
            for (BigInteger y : ys) {
                pairs.add(new BigInteger[] {x, y});
            }
        }
        for (int k = 0; k < 30; k++) {
            BigInteger x = new BigInteger(1 + random.nextInt(xBits), random);
            BigInteger y = new BigInteger(1 + random.nextInt(yBits), random);
            pairs.add(new BigInteger[] {random.nextBoolean() ? x : x.negate(), random.nextBoolean() ? y : y.negate()});
        }
        // Products whose low half, the 32 columns below the middle, is all but all ones, or one: there the columns'
        // carries run the whole half and on into the high one. The columns are runs of the narrowest power of two of
        // limbs that holds the wider magnitude in 32 runs.
        int run = 1;
        while (32 * run < Math.max((xBits + 31) / 32, (yBits + 31) / 32)) {
            run *= 2;
        }
        int half = 32 * 32 * run;
        if (half <= xBits) {
            BigInteger modulus = BigInteger.ONE.shiftLeft(half);
            for (BigInteger low : new BigInteger[] {BigInteger.ONE.negate(), BigInteger.TWO.negate(), BigInteger.ONE,
                    BigInteger.ONE.shiftLeft(half - 1).subtract(BigInteger.ONE)}) {
                BigInteger y = new BigInteger(yBits, random).setBit(0);
                BigInteger x = low.multiply(y.modInverse(modulus)).mod(modulus);
                pairs.add(new BigInteger[] {x, y});
                pairs.add(new BigInteger[] {x.negate(), y});
            }
        }
        // At runs of one limb, a product whose low half's lookahead carries out of column 31 into a column 32 that is
        // all ones, so the carry goes on through the high half's scan. Found by searching the columns' arithmetic.
        if (run == 1 && xBits >= 1024 && yBits >= 993) {
            BigInteger x = new BigInteger("fffffffeffffffff00000003", 16).shiftLeft(32 * 29);
            BigInteger y = BigInteger.ONE.shiftLeft(32 * 31).add(new BigInteger("8000000080000001", 16));
            pairs.add(new BigInteger[] {x, y});
            pairs.add(new BigInteger[] {x.negate(), y.negate()});
        }
        BigInteger common = new BigInteger(Math.min(xBits, yBits), random);
        pairs.add(new BigInteger[] {common, common});
        pairs.add(new BigInteger[] {common, common.add(BigInteger.ONE)});
        if (pairs.size() % 2 != 0) {
            pairs.remove(pairs.size() - 1);
        }
        return pairs;
    }

    private static List<BigInteger> edges(int bits, Random random) {
        BigInteger most = BigInteger.ONE.shiftLeft(bits).subtract(BigInteger.ONE);
        BigInteger half = BigInteger.ONE.shiftLeft(bits - 1);
        return List.of(most, most.negate(), BigInteger.ONE.negate(), BigInteger.ZERO, BigInteger.ONE, half, half.negate(),
                most.subtract(BigInteger.valueOf(random.nextInt(1000))));
    }

    private static int outWords(BigType[] types) {
        int words = 0;
        for (BigType type : types) {
            words += type.words();
        }
        return words;
    }

    private static Function kernel(int capacity, BiConsumer<Body, SpreadLimbLowering> writer) {
        Body body = new Body();
        writer.accept(body, new SpreadLimbLowering(capacity));
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), body.finish());
    }

    private static List<int[][]> runEach(Function kernel, int[][] columns, int n) {
        return List.of(run(kernel, columns, n, false), run(kernel, columns, n, true));
    }

    /** On the CPU, or on the GPU where there is one: {@value #LANES} invocations a number. */
    private static int[][] run(Function kernel, int[][] columns, int n, boolean gpu) {
        int[][] data = {columns[0].clone(), columns[1].clone(), columns[2].clone()};
        if (gpu) {
            try (Accelerator accelerator = new Accelerator()) {
                KernelHandle handle = accelerator.register(new KernelSpec(kernel, List.of(
                        KernelColumn.output("out", 0).withLength(1), KernelColumn.output("flags", 1).withLength(1),
                        KernelColumn.input("in", 2).withLength(1)))).orElseThrow();
                if (handle.preferredBackend() == KernelHandle.Backend.GPU) {
                    return handle.run(data, LANES * n);
                }
                assertFalse(Boolean.getBoolean("supirvast.requireGpu"), "not run on a GPU, and one is required");
            }
        }
        new CoreToTruffle().lowerDispatch(kernel, List.of(OUT, FLAGS, IN), KernelSpec.DEFAULT_WORKGROUP_SIZE, LANES)
                .dispatch(data, LANES * n);
        return data;
    }
}
