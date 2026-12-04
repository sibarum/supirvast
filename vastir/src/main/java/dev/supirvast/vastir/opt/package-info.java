/**
 * Rewrites of the {@code core} IR into {@code core}: each takes a program and gives back one that computes the
 * same, run before either lowering so the GPU and the CPU both get it, and checked by running both forms on both.
 * {@link dev.supirvast.vastir.opt.BranchFusion} merges the two sides of a divergent branch.
 */
package dev.supirvast.vastir.opt;
