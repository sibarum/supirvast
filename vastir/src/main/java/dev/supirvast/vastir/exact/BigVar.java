package dev.supirvast.vastir.exact;

/**
 * A big integer held in a kernel and assigned to, as {@link dev.supirvast.vastir.core.LocalVar} is for {@code core}'s
 * types. Made by {@link BigLowering#let}, and known only to the lowering that made it. Identity is by reference.
 */
public final class BigVar {

    private final String name;
    private final BigType type;

    BigVar(String name, BigType type) {
        this.name = name;
        this.type = type;
    }

    public String name() {
        return name;
    }

    public BigType type() {
        return type;
    }

    @Override
    public String toString() {
        return name;
    }
}
