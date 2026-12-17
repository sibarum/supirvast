package dev.supirvast.vastir.tools;

import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.BigVar;
import org.junit.jupiter.api.Test;

import java.math.BigInteger;
import java.util.List;
import java.util.Random;

import static dev.supirvast.vastir.build.Body.and;
import static dev.supirvast.vastir.build.Body.gt;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.sub;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A batch of powers {@code x^e} whose sizes run from nothing to thousands of bits, with no width chosen for any of
 * them: every answer is {@link BigInteger}'s, each from the narrowest width that could hold it, and each width runs
 * only what the ones below could not.
 */
class TieredKernelTest {

    private static final List<Integer> TIERS = List.of(64, 128, 256, 512);

    /** {@code x^e} by repeated multiplication, stopping as soon as it does not fit; and {@code x - x^e}. */
    private static void power(TieredKernel.Tier t) {
        BigVar power = t.big().let(t.body(), "power", new BigType(t.bits()), BigExpr.constant(1));
        LocalVar left = t.body().let("left", t.word(0));
        LocalVar going = t.body().let("going", gt(v(left), i(0)));
        t.body().loop(v(going), pass -> {
            t.big().set(pass, power, t.fit(BigExpr.mul(BigExpr.v(power), t.input(0))));
            pass.set(left, sub(v(left), i(1)));
            pass.set(going, and(gt(v(left), i(0)), t.fitted(pass)));
        });
        t.output(0, BigExpr.v(power));
        t.output(1, BigExpr.sub(t.input(0), BigExpr.v(power)));
    }

    @Test
    void aBatchOfMixedSizesIsExactAtTheNarrowestWidthThatHoldsIt() {
        int ceiling = 2048;
        Random random = new Random(1);
        int n = 1000;
        BigInteger[][] in = new BigInteger[n][];
        int[][] exponents = new int[n][];
        for (int item = 0; item < n; item++) {
            BigInteger x = new BigInteger(random.nextInt(81), random);
            in[item] = new BigInteger[] {random.nextBoolean() ? x : x.negate()};
            // Mostly small, with a few that outgrow every tier.
            exponents[item] = new int[] {random.nextInt(item % 20 == 0 ? 25 : 5)};
        }

        try (Accelerator accelerator = new Accelerator();
             TieredKernel kernel = new TieredKernel(accelerator, 1, 1, 2, TieredKernelTest::power, TIERS, ceiling)) {
            TieredKernel.Result result = kernel.run(in, exponents);

            List<Integer> widths = List.of(64, 128, 256, 512, 1024, 2048);
            int[] ran = new int[widths.size()];
            for (int item = 0; item < n; item++) {
                BigInteger x = in[item][0];
                BigInteger power = x.pow(exponents[item][0]);
                BigInteger difference = x.subtract(power);
                int narrowest = 0;
                for (int w = widths.size() - 1; w >= 0; w--) {
                    BigType type = new BigType(widths.get(w));
                    if (type.holds(x) && type.holds(power) && type.holds(difference)) {
                        narrowest = widths.get(w);
                    }
                }
                assertTrue(narrowest > 0, "the batch was meant to fit the ceiling");
                for (int w = 0; w < ran.length; w++) {
                    if (new BigType(widths.get(w)).holds(x) && widths.get(w) <= narrowest) {
                        ran[w]++;
                    }
                }
                assertArrayEquals(new BigInteger[] {power, difference}, result.values()[item],
                        x + "^" + exponents[item][0]);
                assertEquals(narrowest, result.bits()[item], "width of " + x + "^" + exponents[item][0]);
            }
            assertTrue(result.complete());

            KernelHandle.Backend tiersOn = accelerator.capabilities().gpuAvailable()
                    ? KernelHandle.Backend.GPU : KernelHandle.Backend.CPU;
            for (int w = 0; w < ran.length; w++) {
                assertTrue(ran[w] > 0, "nothing in the batch reaches " + widths.get(w) + " bits");
                assertEquals(new TieredKernel.Attempt(widths.get(w), ran[w],
                        w < TIERS.size() ? tiersOn : KernelHandle.Backend.CPU), result.attempts().get(w));
            }
            assertEquals(ran.length, result.attempts().size());
        }
    }

    @Test
    void whatOutgrowsTheCeilingHasNoAnswerAndTheRestDo() {
        BigInteger ten = BigInteger.TEN;
        try (Accelerator accelerator = new Accelerator();
             TieredKernel kernel = new TieredKernel(accelerator, 1, 1, 2, TieredKernelTest::power, List.of(64), 100)) {
            TieredKernel.Result result = kernel.run(
                    new BigInteger[][] {{ten}, {ten}, {ten}, {ten.pow(40)}}, new int[][] {{3}, {30}, {40}, {0}});
            assertEquals(BigInteger.valueOf(1000), result.values()[0][0]);
            assertEquals(ten.pow(30), result.values()[1][0]);
            assertNull(result.values()[2]);
            assertNull(result.values()[3]); // too wide to begin with
            assertArrayEquals(new int[] {64, 100, 0, 0}, result.bits());
            assertFalse(result.complete());
            assertEquals(0, kernel.run(new BigInteger[0][], new int[0][]).values().length);
        }
    }

    @Test
    void aKernelThatForgetsAnOutputIsRefused() {
        try (Accelerator accelerator = new Accelerator()) {
            assertThrows(IllegalStateException.class, () -> new TieredKernel(accelerator, 1, 0, 2,
                    t -> t.output(0, t.input(0)), List.of(64), 64));
        }
    }
}
