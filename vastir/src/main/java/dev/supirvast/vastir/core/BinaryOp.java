package dev.supirvast.vastir.core;

/**
 * Target-neutral binary operators. The lowering picks the concrete SPIR-V opcode from the operand type
 * (e.g. {@code ADD} → {@code OpIAdd} for ints, {@code OpFAdd} for floats), so core stays type-driven.
 *
 * <p>Three kinds: arithmetic/bitwise (result = operand type), comparison (result = bool), and logical
 * (bool operands → bool). Logical ops are <em>not</em> short-circuit — both operands are always evaluated,
 * matching {@code OpLogicalAnd}/{@code OpLogicalOr}.
 */
public enum BinaryOp {
    ADD(Kind.ARITHMETIC),
    SUB(Kind.ARITHMETIC),
    MUL(Kind.ARITHMETIC),
    /**
     * Division. On signed integers it truncates, rounding the quotient toward zero as Java's {@code /} does:
     * {@code -7 / 2 == -3}. Unsigned integers divide as unsigned; floats are IEEE division.
     */
    DIV(Kind.ARITHMETIC),
    /**
     * Remainder of the truncated division {@link #DIV}: {@code a - (a / b) * b}, as Java's {@code %}. On signed
     * integers it has the sign of the dividend, or is zero: {@code -7 % 3 == -1}, {@code 7 % -3 == 1}. Not the
     * floored modulo (GLSL's {@code mod}, SPIR-V's {@code OpSMod}), which takes the divisor's sign. Unsigned
     * integers take the unsigned remainder; floats the truncated one ({@code OpFRem}, Java's float {@code %}).
     * A zero divisor, and {@code MIN_VALUE / -1}, are not defined to agree between the backends.
     */
    MOD(Kind.ARITHMETIC),
    /**
     * The high word of the full product, of which {@link #MUL} is the low word: for a width of {@code w} bits,
     * {@code (a * b) >> w} computed exactly. Integers only, signed or unsigned by the operand type; the two differ.
     */
    MUL_HIGH(Kind.ARITHMETIC),
    /**
     * The carry out of {@link #ADD}: 1 when {@code a + b} does not fit the width, else 0, in the operand type.
     * Unsigned integers only, since a carry is a fact about the unsigned sum; {@link Expr.Bitcast} signed ones.
     */
    ADD_CARRY(Kind.ARITHMETIC),
    /** The borrow out of {@link #SUB}: 1 when {@code a < b}, else 0. Unsigned integers only, as {@link #ADD_CARRY}. */
    SUB_BORROW(Kind.ARITHMETIC),
    BIT_AND(Kind.ARITHMETIC),
    BIT_OR(Kind.ARITHMETIC),
    BIT_XOR(Kind.ARITHMETIC),
    /**
     * Left shift. The amount is taken modulo the shifted operand's bit width, {@code amount & (width - 1)}, as Java's
     * {@code <<} does for {@code int} and {@code long}: an i32 shifted by 32 is unchanged, by 33 is shifted by 1, by
     * -1 is shifted by 31. Both backends compute this; SPIR-V alone would leave a shift by the width or more undefined.
     * A multi-limb shift whose amount can reach the width (the {@code 32 - s} half when {@code s} is 0) must still
     * treat that case itself: masked, it yields the operand, not zero.
     */
    SHIFT_LEFT(Kind.ARITHMETIC),
    /**
     * Right shift: arithmetic (sign-filling) on signed integers, logical (zero-filling) on unsigned ones, with the
     * amount masked to the width as {@link #SHIFT_LEFT} has it.
     */
    SHIFT_RIGHT(Kind.ARITHMETIC),
    LESS_THAN(Kind.COMPARISON),
    GREATER_THAN(Kind.COMPARISON),
    EQUAL(Kind.COMPARISON),
    LOGICAL_AND(Kind.LOGICAL),
    LOGICAL_OR(Kind.LOGICAL);

    private enum Kind { ARITHMETIC, COMPARISON, LOGICAL }

    private final Kind kind;

    BinaryOp(Kind kind) {
        this.kind = kind;
    }

    /** Comparisons and logical ops yield a boolean; arithmetic/bitwise yields the operand type. */
    public boolean producesBool() {
        return kind != Kind.ARITHMETIC;
    }
}
