package dev.supirvast.vastir.core;

/** Unary operators. {@code LOGICAL_NOT} returns bool; every other returns the operand type. */
public enum UnaryOp {
    /** Arithmetic negation (int/float). */
    NEGATE,
    /** Bitwise complement (int). */
    NOT,
    /** Boolean negation. */
    LOGICAL_NOT,
    /**
     * The index of the highest set bit, 0 being the lowest: {@code 31 - numberOfLeadingZeros}. Of zero, -1 (all ones
     * when unsigned). It reads the bit pattern whatever the sign, so a negative number gives 31; that is GLSL's
     * {@code findMSB} on unsigned integers, not its signed one. 32-bit integers only, as are the next two: that is
     * the width Vulkan and GLSL.std.450 have them at.
     */
    HIGHEST_BIT,
    /** The index of the lowest set bit: {@code numberOfTrailingZeros}, but -1 of zero, as {@link #HIGHEST_BIT}. */
    LOWEST_BIT,
    /** How many bits are set. */
    BIT_COUNT;

    /** Whether this reads the bits of a 32-bit integer, and so takes no other operand. */
    boolean readsBits() {
        return this == HIGHEST_BIT || this == LOWEST_BIT || this == BIT_COUNT;
    }
}
