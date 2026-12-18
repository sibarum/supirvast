/**
 * Exact integers of many bits, as a layer above {@code core}: {@link dev.supirvast.vastir.exact.BigExpr} says what is
 * computed, and a {@link dev.supirvast.vastir.exact.BigLowering} writes it into a kernel's
 * {@link dev.supirvast.vastir.build.Body} as the {@code core} there already is, so both backends run it and neither
 * knows of it. {@link dev.supirvast.vastir.exact.LimbLowering} is the one lowering so far: 32-bit limbs in scalar
 * locals, one number to an invocation. {@link dev.supirvast.vastir.exact.DecimalExpr} is a decimal over such an integer,
 * which {@link dev.supirvast.vastir.exact.DecimalLowering} rounds. The design is docs/exact-arithmetic.md.
 */
package dev.supirvast.vastir.exact;
