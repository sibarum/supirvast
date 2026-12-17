package dev.supirvast.vastir.exact;

import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.type.Type;

import java.math.BigInteger;

/**
 * An exact integer computed in a kernel. Its {@link #type} is a bound worked out from its operands' bounds, wide enough
 * for any value they could give, so nothing here overflows: a sum is a bit wider than its wider operand, a product as
 * wide as both together. What grows in a loop is brought back to a fixed bound by {@link Fit}, the one place a value
 * can be too wide for its type.
 *
 * <p>An expression used twice is computed twice; keep it in a {@link BigVar} to compute it once.
 */
public sealed interface BigExpr {

    BigType type();

    record Const(BigInteger value) implements BigExpr {
        @Override
        public BigType type() {
            return new BigType(value.abs().bitLength());
        }
    }

    record Read(BigVar variable) implements BigExpr {
        @Override
        public BigType type() {
            return variable.type();
        }
    }

    /**
     * A number from its words (see {@link BigType}) in a buffer of i32 or u32: word {@code k} is at
     * {@code first + k * stride}. A stride of 1 keeps a number's words together; a stride of the count of numbers
     * keeps every number's same word together. A number outside the type's bound gives an undefined result.
     */
    record Load(Buffer buffer, Expr first, Expr stride, BigType type) implements BigExpr {
        public Load {
            requireWords(buffer);
        }
    }

    /** {@link BigOp#ADD}, {@link BigOp#SUB} or {@link BigOp#MUL}. */
    record Binary(BigOp op, BigExpr lhs, BigExpr rhs) implements BigExpr {
        public Binary {
            if (op != BigOp.ADD && op != BigOp.SUB && op != BigOp.MUL) {
                throw new IllegalArgumentException(op + " does not take two big integers to one");
            }
        }

        @Override
        public BigType type() {
            int a = lhs.type().bits();
            int b = rhs.type().bits();
            if (op == BigOp.MUL) {
                return new BigType(a == 0 || b == 0 ? 0 : a + b);
            }
            return new BigType(a == 0 || b == 0 ? a + b : Math.max(a, b) + 1); // a bound of 0 bits is the number 0
        }
    }

    /**
     * {@link BigOp#SHIFT_LEFT} or {@link BigOp#SHIFT_RIGHT} by {@code amount}, an i32 or u32 that must be within
     * {@code 0..max}; outside that the result is undefined. {@code max} is what bounds a left shift's result.
     */
    record Shift(BigOp op, BigExpr value, Expr amount, int max) implements BigExpr {
        public Shift {
            if (op != BigOp.SHIFT_LEFT && op != BigOp.SHIFT_RIGHT) {
                throw new IllegalArgumentException(op + " is not a shift");
            }
            if (!(amount.type() instanceof Type.Int i) || i.width() != 32) {
                throw new IllegalArgumentException("a shift amount is a 32-bit integer, not " + amount.type());
            }
            if (max < 0 || (amount instanceof Expr.ConstInt c && (c.value() < 0 || c.value() > max))) {
                throw new IllegalArgumentException("a shift by " + amount + " is not within 0.." + max);
            }
        }

        @Override
        public BigType type() {
            int bits = value.type().bits();
            if (bits == 0) {
                return value.type();
            }
            if (op == BigOp.SHIFT_LEFT) {
                return new BigType(bits + (amount instanceof Expr.ConstInt c ? (int) c.value() : max));
            }
            // Rounding down can take a negative number to -2^(bits - amount) exactly, hence the bit more.
            int least = amount instanceof Expr.ConstInt c ? (int) c.value() : 0;
            return new BigType(Math.min(bits, Math.max(bits - least, 0) + 1));
        }
    }

    /**
     * {@code value}, held to a narrower bound that it is expected to keep. If it does not keep it the result is
     * undefined, which {@link BigLowering#guard} detects and nothing else does.
     */
    record Fit(BigExpr value, BigType type) implements BigExpr {}

    static BigExpr constant(long value) {
        return new Const(BigInteger.valueOf(value));
    }

    static BigExpr v(BigVar variable) {
        return new Read(variable);
    }

    static BigExpr add(BigExpr a, BigExpr b) {
        return new Binary(BigOp.ADD, a, b);
    }

    static BigExpr sub(BigExpr a, BigExpr b) {
        return new Binary(BigOp.SUB, a, b);
    }

    static BigExpr mul(BigExpr a, BigExpr b) {
        return new Binary(BigOp.MUL, a, b);
    }

    static BigExpr neg(BigExpr a) {
        return new Binary(BigOp.SUB, constant(0), a);
    }

    static BigExpr shl(BigExpr a, int amount) {
        return new Shift(BigOp.SHIFT_LEFT, a, new Expr.ConstInt(Type.uint32(), amount), amount);
    }

    static BigExpr shr(BigExpr a, int amount) {
        return new Shift(BigOp.SHIFT_RIGHT, a, new Expr.ConstInt(Type.uint32(), amount), amount);
    }

    static BigExpr fit(BigExpr a, int bits) {
        return new Fit(a, new BigType(bits));
    }

    /** A number's words are 32-bit integers, so its buffer's elements are. */
    static void requireWords(Buffer buffer) {
        if (!(buffer.element() instanceof Type.Int i) || i.width() != 32) {
            throw new IllegalArgumentException("a big integer's words go in a buffer of i32 or u32, not "
                    + buffer.element());
        }
    }
}
