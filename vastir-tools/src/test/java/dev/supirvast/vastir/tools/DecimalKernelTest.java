package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigLowering;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.BigVar;
import dev.supirvast.vastir.exact.DecimalExpr;
import dev.supirvast.vastir.exact.DecimalLowering;
import dev.supirvast.vastir.exact.LimbLowering;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.BiFunction;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.gt;
import static dev.supirvast.vastir.build.Body.sub;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.mul;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Decimals in a kernel: CPU == GPU == {@link BigDecimal}, every rounding mode, and rounding within an error. */
class DecimalKernelTest {

    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer FITTED = new Buffer("fitted", 1);
    private static final Buffer IN = new Buffer("in", 2);
    private static final Expr ID = new Expr.InvocationId();
    private static final Expr COUNT = new Expr.InvocationCount();
    private static final List<RoundingMode> MODES = List.of(RoundingMode.UP, RoundingMode.DOWN, RoundingMode.CEILING,
            RoundingMode.FLOOR, RoundingMode.HALF_UP, RoundingMode.HALF_DOWN, RoundingMode.HALF_EVEN);

    /** Sums, differences, products, roundings to fewer places and more, and quotients, by every mode but UNNECESSARY. */
    @ParameterizedTest
    @CsvSource({"3,2,40,40", "0,5,64,30", "10,10,130,100", "-2,4,40,64", "20,0,200,32"})
    void decimalsAreAsBigDecimal(int aScale, int bScale, int aBits, int bBits) {
        Program program = new Program(aScale, bScale, aBits, bBits);
        program.give("a + b", (dec, body, a, b) -> DecimalExpr.add(a, b), BigDecimal::add);
        program.give("a - b", (dec, body, a, b) -> DecimalExpr.sub(a, b), BigDecimal::subtract);
        program.give("a * b", (dec, body, a, b) -> DecimalExpr.mul(a, b), BigDecimal::multiply);
        for (RoundingMode mode : MODES) {
            for (int by : new int[] {1, 2, 3, 12}) {
                int scale = aScale - by;
                program.give("a to " + scale + ", " + mode, (dec, body, a, b) -> dec.round(body, "r", a, scale, mode),
                        (a, b) -> a.setScale(scale, mode));
            }
            program.give("a to " + (aScale + 3) + ", " + mode,
                    (dec, body, a, b) -> dec.round(body, "r", a, aScale + 3, mode), (a, b) -> a.setScale(aScale + 3, mode));
            for (int scale : new int[] {0, 2, 7}) {
                program.give("a / b to " + scale + ", " + mode, (dec, body, a, b) -> dec.divide(body, "q", a, b, scale, mode),
                        (a, b) -> b.signum() == 0 ? null : a.divide(b, scale, mode));
            }
        }
        program.fitted((a, b) -> b.signum() != 0); // a quotient by zero does not fit
        program.run();
    }

    /** UNNECESSARY rounds what needs no rounding, and makes fitted false for what does. */
    @Test
    void unnecessaryRoundingIsExactOrDoesNotFit() {
        for (int by : new int[] {1, 5}) {
            Program program = new Program(6, 0, 60, 8);
            program.give("a to " + (6 - by), (dec, body, a, b) -> dec.round(body, "r", a, 6 - by, RoundingMode.UNNECESSARY),
                    (a, b) -> a.stripTrailingZeros().scale() <= 6 - by ? a.setScale(6 - by) : null);
            program.fitted((a, b) -> a.stripTrailingZeros().scale() <= 6 - by);
            program.run();
        }
    }

    /**
     * A value known only to within an error is rounded right, or fitted is false: false exactly when the numbers within
     * the error do not all round alike, which values beside a tie or a step are picked to make so.
     */
    @ParameterizedTest
    @CsvSource({"0", "1", "7", "1000"})
    void roundingWithinAnErrorIsRightOrDoesNotFit(int error) {
        for (RoundingMode mode : MODES) {
            Program program = new Program(12, 0, 80, 8);
            BigDecimal ulp = BigDecimal.ONE.movePointLeft(12);
            BigDecimal e = ulp.multiply(BigDecimal.valueOf(error));
            program.give("within", (dec, body, a, b) -> dec.roundWithin(body, "w", a, BigExpr.constant(error), 4, mode),
                    (a, b) -> {
                        BigDecimal low = a.subtract(e).setScale(4, mode);
                        return low.equals(a.add(e).setScale(4, mode)) ? low : null;
                    });
            program.fitted((a, b) -> a.subtract(e).setScale(4, mode).equals(a.add(e).setScale(4, mode)));
            program.run();
        }
    }

    /**
     * Harmonic numbers to 30 places, correctly rounded: each term cut to the working scale a tier's width allows, so each
     * is within a unit of its last place and the sum within K. Where that error leaves the rounding open the item runs
     * again at the next tier, with ten more places; none is ever wrong.
     */
    @Test
    void aSeriesIsRoundedRightByRunningAgainWider() {
        int items = 400;
        BigInteger[][] in = new BigInteger[items][];
        int[][] words = new int[items][];
        for (int item = 0; item < items; item++) {
            int count = 1 + item * 5;
            in[item] = new BigInteger[] {BigInteger.valueOf(count)};
            words[item] = new int[] {count};
        }
        try (Accelerator accelerator = new Accelerator();
             TieredKernel harmonic = new TieredKernel(accelerator, 1, 1, 1, tier -> {
                 Body body = tier.body();
                 BigLowering big = tier.big();
                 DecimalLowering dec = new DecimalLowering(big);
                 int working = (int) ((tier.bits() - 12) * Math.log10(2)); // the sum is below 2^4
                 BigVar sum = big.let(body, "sum", new BigType(tier.bits()), BigExpr.constant(0));
                 BigVar k = big.let(body, "k", new BigType(16), BigExpr.constant(1));
                 LocalVar left = body.let("left", tier.word(0));
                 body.loop(gt(Body.v(left), i(0)), pass -> {
                     DecimalExpr term = dec.divide(pass, "term", DecimalExpr.constant(BigDecimal.ONE),
                             new DecimalExpr(BigExpr.v(k), 0), working, RoundingMode.DOWN);
                     big.set(pass, sum, tier.fit(BigExpr.add(BigExpr.v(sum), term.unscaled())));
                     big.set(pass, k, BigExpr.fit(BigExpr.add(BigExpr.v(k), BigExpr.constant(1)), 16));
                     pass.set(left, sub(Body.v(left), i(1)));
                 });
                 tier.output(0, dec.roundWithin(body, "h", new DecimalExpr(BigExpr.v(sum), working), tier.input(0), 30,
                         RoundingMode.HALF_EVEN).unscaled());
             }, List.of(128, 160), 160)) {
            TieredKernel.Result result = harmonic.run(in, words);
            assertTrue(result.complete(), "every item answered");
            for (int item = 0; item < items; item++) {
                int count = in[item][0].intValueExact();
                BigInteger numerator = BigInteger.ZERO;
                BigInteger denominator = BigInteger.ONE;
                for (int j = 1; j <= count; j++) {
                    numerator = numerator.multiply(BigInteger.valueOf(j)).add(denominator);
                    denominator = denominator.multiply(BigInteger.valueOf(j));
                }
                BigDecimal expected = new BigDecimal(numerator).divide(new BigDecimal(denominator), 30, RoundingMode.HALF_EVEN);
                assertEquals(expected, new BigDecimal(result.outputs(0)[item], 30), "H(" + count + ")");
            }
            System.out.println("[decimals] harmonic numbers: " + result.attempts());
            assertTrue(result.attempts().get(1).items() > 0, "some rounding was left open at 34 places");
            assertTrue(result.attempts().get(1).items() < items / 2, "most were settled at 34 places");
        }
    }

    // --- the harness -----------------------------------------------------------------------------------------------

    private interface Write {
        DecimalExpr of(DecimalLowering dec, Body body, DecimalExpr a, DecimalExpr b);
    }

    private record Result(String name, DecimalExpr[] value, BiFunction<BigDecimal, BigDecimal, BigDecimal> reference) {}

    /** Two decimals an item, a at its scale and bound and b at its own; results checked item by item. */
    private static final class Program {
        final int aScale;
        final int bScale;
        final BigType aType;
        final BigType bType;
        final Body body = new Body();
        final BigLowering big = new LimbLowering();
        final DecimalLowering dec = new DecimalLowering(big);
        final DecimalExpr a;
        final DecimalExpr b;
        final List<Result> results = new ArrayList<>();
        final List<Runnable> stores = new ArrayList<>();
        int words;
        BiFunction<BigDecimal, BigDecimal, Boolean> fitted = (x, y) -> true;

        Program(int aScale, int bScale, int aBits, int bBits) {
            this.aScale = aScale;
            this.bScale = bScale;
            aType = new BigType(aBits);
            bType = new BigType(bBits);
            big.guard(body);
            a = new DecimalExpr(held("a", 0, aType), aScale);
            b = new DecimalExpr(held("b", aType.words(), bType), bScale);
        }

        private BigExpr held(String name, int row, BigType type) {
            BigVar x = big.let(body, name, type, BigExpr.constant(0));
            body.when(lt(ID, COUNT), then -> big.set(then, x,
                    new BigExpr.Load(IN, add(ID, mul(COUNT, i(row))), COUNT, type)));
            return BigExpr.v(x);
        }

        void give(String name, Write write, BiFunction<BigDecimal, BigDecimal, BigDecimal> reference) {
            DecimalExpr value = write.of(dec, body, a, b);
            BigVar kept = big.let(body, "kept", value.unscaled());
            DecimalExpr[] held = {new DecimalExpr(BigExpr.v(kept), value.scale())};
            results.add(new Result(name, held, reference));
            int first = words;
            words += kept.type().words();
            stores.add(() -> body.when(lt(ID, COUNT), then -> big.store(then, OUT, add(mul(ID, i(words)), i(first)), i(1),
                    kept.type(), BigExpr.v(kept))));
        }

        void fitted(BiFunction<BigDecimal, BigDecimal, Boolean> expected) {
            fitted = expected;
        }

        void run() {
            stores.forEach(Runnable::run);
            Expr ok = big.fitted(body);
            body.when(lt(ID, COUNT), then -> then.store(FITTED, ID, new Expr.Select(ok, i(1), i(0))));
            Function kernel = new Function("main", new Type.FunctionType(Type.VOID, List.of()), body.finish());

            List<BigDecimal[]> cases = cases();
            int n = cases.size();
            int[] in = new int[n * (aType.words() + bType.words())];
            for (int c = 0; c < n; c++) {
                scatter(aType.encode(cases.get(c)[0].unscaledValue()), in, 0, c, n);
                scatter(bType.encode(cases.get(c)[1].unscaledValue()), in, aType.words(), c, n);
            }
            for (boolean gpu : new boolean[] {false, true}) {
                int[][] out = run(kernel, new int[][] {new int[n * words], new int[n], in}, n, gpu);
                for (int c = 0; c < n; c++) {
                    BigDecimal x = cases.get(c)[0];
                    BigDecimal y = cases.get(c)[1];
                    String where = (gpu ? "GPU" : "CPU") + ", a=" + x + " b=" + y;
                    boolean fits = fitted.apply(x, y);
                    assertEquals(fits ? 1 : 0, out[1][c], "fitted, " + where);
                    int at = c * words;
                    for (Result result : results) {
                        DecimalExpr value = result.value()[0];
                        BigType type = value.unscaled().type();
                        int[] got = new int[type.words()];
                        System.arraycopy(out[0], at, got, 0, got.length);
                        at += got.length;
                        BigDecimal expected = result.reference().apply(x, y);
                        if (expected != null && fits) {
                            assertEquals(expected, new BigDecimal(type.decode(got), value.scale()), result.name() + ", " + where);
                        }
                    }
                }
            }
        }

        /** Values beside every kind of step a rounding has, by the digit places that matter, and random ones. */
        private List<BigDecimal[]> cases() {
            Random random = new Random(aScale * 31 + bScale);
            List<BigInteger> as = new ArrayList<>();
            BigInteger aMost = BigInteger.ONE.shiftLeft(aType.bits()).subtract(BigInteger.ONE);
            for (int place = 0; place <= 13; place++) {
                BigInteger unit = BigInteger.TEN.pow(place);
                for (long digits : new long[] {0, 1, 4, 5, 6, 9, 10, 14, 15, 16, 25, 35, 99}) {
                    BigInteger base = BigInteger.valueOf(digits).multiply(unit).divide(BigInteger.TEN.max(BigInteger.ONE));
                    for (BigInteger v : new BigInteger[] {base, base.add(BigInteger.ONE), base.subtract(BigInteger.ONE),
                            BigInteger.valueOf(digits).multiply(unit)}) {
                        if (v.abs().compareTo(aMost) <= 0) {
                            as.add(v);
                            as.add(v.negate());
                        }
                    }
                }
            }
            as.add(aMost);
            as.add(aMost.negate());
            for (int k = 0; k < 60; k++) {
                BigInteger v = new BigInteger(1 + random.nextInt(aType.bits()), random);
                as.add(random.nextBoolean() ? v : v.negate());
            }
            BigInteger bMost = BigInteger.ONE.shiftLeft(bType.bits()).subtract(BigInteger.ONE);
            List<BigInteger> bs = new ArrayList<>(List.of(BigInteger.ZERO, BigInteger.ONE, BigInteger.TWO.negate(),
                    BigInteger.valueOf(3), BigInteger.TEN, bMost, bMost.negate()));
            for (int k = 0; k < 4; k++) {
                BigInteger v = new BigInteger(1 + random.nextInt(bType.bits()), random);
                bs.add(random.nextBoolean() ? v : v.negate());
            }
            List<BigDecimal[]> out = new ArrayList<>();
            for (int k = 0; k < as.size(); k++) {
                for (int j = 0; j < (k % 5 == 0 ? bs.size() : 1); j++) {
                    BigInteger y = bs.get((k + j) % bs.size());
                    out.add(new BigDecimal[] {new BigDecimal(as.get(k), aScale), new BigDecimal(y, bScale)});
                }
            }
            return out;
        }

        private static void scatter(int[] words, int[] to, int row, int item, int n) {
            for (int w = 0; w < words.length; w++) {
                to[(row + w) * n + item] = words[w];
            }
        }

        private static int[][] run(Function kernel, int[][] columns, int n, boolean gpu) {
            int[][] data = {columns[0].clone(), columns[1].clone(), columns[2].clone()};
            if (gpu) {
                try (Accelerator accelerator = new Accelerator()) {
                    KernelHandle handle = accelerator.register(new KernelSpec(kernel, List.of(
                            KernelColumn.output("out", 0).withLength(1), KernelColumn.output("fitted", 1),
                            KernelColumn.input("in", 2).withLength(1)))).orElseThrow();
                    if (handle.preferredBackend() == KernelHandle.Backend.GPU) {
                        return handle.run(data, n);
                    }
                    assertFalse(Boolean.getBoolean("supirvast.requireGpu"), "not run on a GPU, and one is required");
                }
            }
            new CoreToTruffle().lowerDispatch(kernel, List.of(OUT, FITTED, IN), KernelSpec.DEFAULT_WORKGROUP_SIZE,
                    KernelSpec.DEFAULT_SUBGROUP_SIZE).dispatch(data, n);
            return data;
        }
    }
}
