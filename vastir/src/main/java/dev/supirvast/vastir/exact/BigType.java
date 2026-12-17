package dev.supirvast.vastir.exact;

import java.math.BigInteger;

/**
 * An integer known to be smaller in magnitude than {@code 2^bits}, of either sign. The bound is all the type says:
 * how such a number is held while a kernel computes is the lowering's business.
 *
 * <p>Outside a kernel, in a buffer, it has one fixed form, its <em>words</em>: {@link #words()} 32-bit words of two's
 * complement, the lowest first. {@link #encode} and {@link #decode} are that form on the host.
 */
public record BigType(int bits) {

    public BigType {
        if (bits < 0) {
            throw new IllegalArgumentException("a bound of " + bits + " bits");
        }
    }

    /** The 32-bit words this takes in a buffer: its bits and a sign. */
    public int words() {
        return bits / 32 + 1;
    }

    /** Whether {@code value} is within the bound. */
    public boolean holds(BigInteger value) {
        return value.abs().bitLength() <= bits;
    }

    public int[] encode(BigInteger value) {
        if (!holds(value)) {
            throw new IllegalArgumentException(value + " does not fit " + bits + " bits");
        }
        int[] words = new int[words()];
        for (int k = 0; k < words.length; k++) {
            words[k] = value.shiftRight(32 * k).intValue();
        }
        return words;
    }

    public BigInteger decode(int[] words) {
        if (words.length != words()) {
            throw new IllegalArgumentException(words.length + " words, not the " + words() + " of " + this);
        }
        byte[] bytes = new byte[words.length * 4]; // highest byte first, as BigInteger reads them
        for (int k = 0; k < bytes.length; k++) {
            bytes[bytes.length - 1 - k] = (byte) (words[k / 4] >>> (8 * (k % 4)));
        }
        return new BigInteger(bytes);
    }
}
