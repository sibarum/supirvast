package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.math.BigInteger;

import static dev.supirvast.vastir.exact.BigExpr.add;
import static dev.supirvast.vastir.exact.BigExpr.constant;
import static dev.supirvast.vastir.exact.BigExpr.fit;
import static dev.supirvast.vastir.exact.BigExpr.mul;
import static dev.supirvast.vastir.exact.BigExpr.neg;
import static dev.supirvast.vastir.exact.BigExpr.shl;
import static dev.supirvast.vastir.exact.BigExpr.shr;
import static dev.supirvast.vastir.exact.BigExpr.v;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Bounds, the words a number has in a buffer, and what is refused when a kernel is written. */
class BigTypeTest {

    private static final BigExpr X = BigExprs.of(100);

    @Test
    void wordsAreTwosComplementLowestFirst() {
        assertArrayEquals(new int[] {-1, -1}, new BigType(32).encode(BigInteger.valueOf(-1)));
        assertArrayEquals(new int[] {-1, 0}, new BigType(32).encode(BigInteger.valueOf(0xFFFFFFFFL)));
        assertEquals(1, new BigType(31).words());
        assertEquals(2, new BigType(32).words());
        for (int bits : new int[] {0, 1, 31, 32, 63, 64, 65, 200}) {
            BigType type = new BigType(bits);
            BigInteger most = BigInteger.ONE.shiftLeft(bits).subtract(BigInteger.ONE);
            assertEquals(most, type.decode(type.encode(most)));
            assertEquals(most.negate(), type.decode(type.encode(most.negate())));
            assertThrows(IllegalArgumentException.class, () -> type.encode(most.add(BigInteger.ONE)));
        }
    }

    @Test
    void boundsGrowByWhatTheOperationCanGive() {
        assertEquals(101, add(X, BigExprs.of(7)).type().bits());
        assertEquals(107, mul(X, BigExprs.of(7)).type().bits());
        assertEquals(100, neg(X).type().bits());
        assertEquals(137, shl(X, 37).type().bits());
        assertEquals(64, shr(X, 37).type().bits());
        assertEquals(1, shr(X, 500).type().bits()); // 0 or -1
        assertEquals(3, constant(-5).type().bits());
        assertEquals(40, fit(X, 40).type().bits());
    }

    @Test
    void aWiderValueIsRefusedUnlessFitted() {
        Body body = new Body();
        LimbLowering big = new LimbLowering();
        BigVar x = big.let(body, "x", new BigType(64), constant(3));
        assertThrows(IllegalArgumentException.class, () -> big.set(body, x, mul(v(x), v(x))));
        big.set(body, x, fit(mul(v(x), v(x)), 64));
        assertThrows(IllegalArgumentException.class, () -> new LimbLowering().let(body, "y", v(x)));
        assertThrows(IllegalArgumentException.class, () -> new BigExpr.Load(new Buffer("f", 0, Type.float32()),
                Body.i(0), Body.i(1), new BigType(8)));
    }

    @Test
    void askingWhatNothingWatchedIsRefused() {
        assertThrows(IllegalStateException.class, () -> new LimbLowering().fitted(new Body()));
    }

    /** A fit that cannot fail is not checked, nor is any before the guard. */
    @Test
    void onlyAFitThatCouldFailIsChecked() {
        LimbLowering big = new LimbLowering();
        Body body = new Body();
        BigVar x = big.let(body, "x", new BigType(64), constant(3));
        int bare = statementsOf(big, body, fit(v(x), 10));
        big.guard(body);
        assertEquals(bare, statementsOf(big, body, fit(v(x), 64)) - 2); // two limbs more to declare
        assertTrue(statementsOf(big, body, fit(v(x), 10)) > bare);
    }

    private static int statementsOf(LimbLowering big, Body body, BigExpr value) {
        int before = body.region().statements().size();
        big.let(body, "y", value);
        return body.region().statements().size() - before;
    }

    /** An operand of a given bound, for bounds alone. */
    private static final class BigExprs {
        static BigExpr of(int bits) {
            return new BigExpr.Load(new Buffer("in", 0), Body.i(0), Body.i(1), new BigType(bits));
        }
    }
}
