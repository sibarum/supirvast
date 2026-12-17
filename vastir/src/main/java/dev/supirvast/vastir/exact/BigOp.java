package dev.supirvast.vastir.exact;

/** What can be done to big integers, each operation with its {@link Kind}. */
public enum BigOp {
    ADD(Kind.RING),
    SUB(Kind.RING),
    MUL(Kind.RING),
    /** Over the lanes of a subgroup. */
    SUM(Kind.RING),
    EQUAL(Kind.RING),
    /** By a power of two, so a multiplication. */
    SHIFT_LEFT(Kind.RING),
    /** Divides by a power of two, rounding down: {@code -1 >> 1 == -1}, as {@link java.math.BigInteger#shiftRight}. */
    SHIFT_RIGHT(Kind.ORDER),
    LESS(Kind.ORDER),
    /** With a remainder, rounding toward zero. */
    DIVIDE(Kind.ORDER),
    /** Of a multiple of the divisor. To residues a multiplication, by an inverse each modulus coprime to it has. */
    DIVIDE_EXACT(Kind.RING),
    GCD(Kind.ORDER);

    /**
     * What an operation asks of a representation. A lowering to limbs does both alike. One to residues would do
     * {@code RING} operations on each residue by itself, and have to rebuild the number for an {@code ORDER} one.
     */
    public enum Kind { RING, ORDER }

    private final Kind kind;

    BigOp(Kind kind) {
        this.kind = kind;
    }

    public Kind kind() {
        return kind;
    }
}
