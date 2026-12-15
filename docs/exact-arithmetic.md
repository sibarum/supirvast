# Exact arithmetic: big integers and big decimals in vastir

Status: **design, not built.** Drafted 2026-12-14. Nothing here exists yet except the shift semantics it depends on
(see *What `core` needs*); what is left to settle is listed at the end.

## The problem

Supir-Vast has so far run the GPU's usual work: floats, fixed-size vectors, shading. Exact arithmetic on integers of
hundreds to millions of bits, and decimals of a chosen precision, looks like the opposite of that. A CPU library
allocates as a number grows, branches on its length and walks carries from the bottom limb up. A GPU wants a fixed
plan that varies only in iteration count.

It fits anyway, for three reasons:

- **Widths can be fixed per kernel.** Vastir lowers at runtime, so "arbitrary precision" can mean "a precision
  chosen when the kernel is built", and a kernel can be rebuilt at another width when it is needed.
- **Carries are associative.** A carry chain looks serial, but its step, (generate, propagate), combines in any
  grouping, so a scan resolves it in log n steps, with the subgroup and workgroup scans vastir already has.
- **Exact work is safe to retry.** An exact kernel is a pure function of its inputs: rerun at a wider width, an item
  gives exactly the answer it would have had there from the start. Nothing to reconcile, if results are written to
  scratch and committed only when they fit.

And the differential harness gives exactness a reference for free: `java.math.BigInteger` and `BigDecimal`. Every
lowering, at every setting, is checked CPU == GPU == `BigInteger`.

## The idea

A **big integer type** in vastir, lowered by a pass to the `core` that exists, so that both backends get it without
either knowing it. Its width is a bound fixed when the kernel is built. Its layout is not part of what it means: it
is a **setting of the lowering**, on a few dials, chosen by measurement unless pinned.

**Big decimals** are a big integer mantissa and a scale. The mantissa is the big integer type; what the decimal adds
is the scale, a rounding mode and a tolerance (see *Dials*).

## Contracts

The type is built for one representation, limbs, and must leave room for others, a residue number system above all
(see *Deferred*). Five contracts do that. Each but the second is good design for limbs on its own terms.

1. **Only meaningful operations are exposed**: add, subtract, multiply, compare, divide, shift, convert. Never limbs,
   limb counts or carries. Code that reaches into the representation pins it.
2. **Operations are classed.** *Ring* operations (add, subtract, multiply, equality) are tagged apart from *ordering*
   operations (compare, sign, divide, shift). The limb lowering ignores the tag. A residue lowering would use it to
   decide, region by region, where it is legal and where conversions go.
3. **Width is a bound, not a limb count.** The type carries "magnitude below 2^k". Limbs derive a limb count from it;
   residues would derive a set of moduli. The bound is also what bit-width inference computes and what headroom adds
   to.
4. **Boundaries are explicit.** Loading into the type, storing out of it and converting from it are distinct points
   in the IR, where a representation encodes on the way in and decodes on the way out. For limbs they are trivial.
5. **The overflow guard is an abstract hook.** The retry protocol (see *Tiers*) asks only "did this fit?". Limbs
   answer from the final carry or the top limb; a residue system would answer from a redundant modulus.

## Dials

Most layout choices are not features but points on a few continuous tradeoffs. Each dial's ends are what would
otherwise be separate implementations.

| Dial | Low end | High end | Machinery |
| --- | --- | --- | --- |
| **Lanes per number** | 1: many numbers, one per lane; best throughput | a workgroup: one number across all of it; least latency | one carry scan whose group size is the dial |
| **Headroom** | width as predicted; fast, more retries | worst-case width; no retries, wasted width | tiers and retries |
| **Tolerance** (decimals) | loose: few upgrades | tight: more items recomputed wider | the guard's trigger |

**Lanes per number.** At 1, each lane runs a whole number serially, carries unrolled, nothing crossing lanes:
batch modular exponentiation, exact Monte Carlo, checking a formula over millions of inputs. At a workgroup, a sum is
a carry-lookahead scan and a large product a number-theoretic transform; that wins over the CPU only from about 10^5
digits. Every power of two between is a real setting (a subgroup per number, a quarter of one). Below a subgroup it
needs clustered subgroup operations.

**Headroom.** How much width above the prediction (from bit-width inference, or from what past runs needed).

**Tolerance.** A decimal's failure is lost accuracy, not overflow, and trips no carry. The decimal carries an error
bound, by interval arithmetic or tracked explicitly, and is recomputed wider when its result cannot be rounded with
certainty: Ziv's strategy, as correctly rounded math libraries use, and as exact real arithmetic (iRRAM) does.

**The default is measured.** A dial is honest only if something finds its sweet spot, and the cost curves are not
smooth: some settings lose on every measure. The probe's per-pass GPU timing (`-Dprobe.passes=true`) gives an
auto-tuner what it needs: sweep lanes per number and headroom on real data, keep the best, and let an application pin
any dial.

## Tiers

Speculation and retry, as Truffle does it underneath: run on a cheap assumption, check it with a guard, fall back
when it breaks. Here on the GPU, by batch.

1. **Widths are lowered ahead**, as tiers: for example 4, 8, 16 and 32 limbs. The next tier's pipeline is built in
   the background before it is needed, as the next zone's shadelets are warmed.
2. **Guards are nearly free**: the final carry, or a nonzero top limb, ORed into a per-item flag at the end. A uniform
   check, no divergence inside the arithmetic.
3. **Only failures go up a tier.** The host reads the flags once the run's fence is seen, compacts the failed items
   with a scan (the counting sort's machinery), and dispatches them alone at the next width. Every lane of a dispatch
   then runs at one width, so subgroups stay uniform.
4. **The CPU is the last tier.** Truffle runs the same kernel, so the rare item that outgrows the widest GPU tier runs
   on the CPU at whatever width it needs.

**Prediction before reaction.** Integer growth is bounded: a sum needs one bit more than its wider operand, a product
the two operands' bit lengths together. A bit-width inference pass over straight-line code can pick the tier up
front; reaction is then needed only where a loop's count depends on the data (exponentiation chains, iterative
refinement).

## What `core` needs

- **Shifts defined for every amount.** Done ahead of this proposal: `SHIFT_LEFT` and `SHIFT_RIGHT` take the amount
  modulo the shifted width, as Java does, on both backends, and the SPIR-V lowering emits the mask rather than leaving
  a shift by the width or more undefined (`ShiftKernelTest`). A multi-limb shift must still treat an amount equal to
  the width itself: masked, `x << 32` is `x`, not 0.
- **Carry and wide-multiply operations**: `OpIAddCarry`, `OpISubBorrow`, `OpUMulExtended` (and `OpSMulExtended`). In
  the generated SPIR-V vocabulary already; on the CPU, `Math.unsignedMultiplyHigh` and friends. Without them limbs
  can go through i64, which kernels have, at a cost on many GPUs.
- **Bit counting**: find the highest set bit (`FindUMsb`), count bits (`OpBitCount`), bit-field extract. Division
  normalizes its divisor with them. `core` has none.
- **Clustered subgroup operations**, for lanes per number below the subgroup size. Listed as not yet supported.
- **Per-invocation arrays.** `core` has no array type for locals. A fixed width can unroll into scalar locals; wide
  numbers at one lane per number need an array, or limbs in workgroup memory.

## Testing

The differential harness, as everywhere: each lowering at each setting runs on both backends and against `BigInteger`
(or `BigDecimal`), byte for byte. The representation and the dials are parameters of the test, so a new setting is a
new case, and a future representation inherits the whole suite on its first day. Inputs include the edges limbs get
wrong: zero, one, all-ones limbs, carries that ripple the full width, shift amounts of 0 and the limb width, and
results that land exactly on a tier's bound.

## Plan

In order of dependency. Each step lands on its own, and each is checked CPU == GPU == `BigInteger`.

**Milestone 1: the primitives in `core`.**

1. **Carry and wide-multiply operations**: `OpIAddCarry`, `OpISubBorrow`, `OpUMulExtended` and `OpSMulExtended`.
   Each yields two values, so the first decision is how `core` holds that: a pair result, or separate low, high and
   carry operations that the driver fuses. Done when a differential test agrees with `Math.unsignedMultiplyHigh` and
   friends.
2. **Bit counting**: find the highest set bit, count bits, extract a bit field, with zero's result defined (GLSL
   gives -1). Done when a differential test covers zero and all-ones.

**Milestone 2: fixed-width big integers, one per lane.**

3. **The type and its lowering pass.** A big integer with its width as a bound and its operations classed, lowered at
   one lane per number into limbs in scalar locals, unrolled: add, subtract, multiply, compare, shift, and explicit
   load and store boundaries. Settles where the type lives (see *Open questions*). Done when the differential test
   passes on the edge inputs under *Testing*.
4. **The overflow guard**: a per-item flag through the abstract hook. Done when tests trip and clear it at exactly a
   width's bound.
5. **Tiers and retries**: widths lowered ahead, failures compacted by a scan and dispatched again, the CPU as the
   last tier. Host side, in `vastir-tools` beside `PassRunner`. Done when a batch of mixed sizes comes out exact with
   no width chosen by hand.

At the end of milestone 2, exact integers that widen themselves: the first version worth showing.

**Milestone 3: the integers completed.**

6. **Division**: the divisor normalized with step 2, then schoolbook division or a Newton reciprocal.
   With it, two that lattice-exact needs (see *First user*): **exact division**, by a divisor known to divide, which
   is cheaper than the general kind; and **GCD**, binary, from shifts, subtraction and step 2. A GCD's iteration
   count depends on the data, so its lanes diverge.
7. **Bit-width inference** (optional; see *Open questions*): the tier chosen ahead for straight-line code.
8. **Sums across lanes**: a dot product of big integers, each limb position summed in a wider accumulator and the
   carries resolved once at the end.
9. **Lanes per number above 1**: a subgroup per number on the subgroup scans there are, then a workgroup, then
   clustered subgroup operations for the sizes between. Very wide numbers at one lane each need per-invocation arrays
   here, or limbs in workgroup memory.
10. **The auto-tuner**: lanes per number and headroom swept on the probe's per-pass timing, any dial pinnable.

**Milestone 4: beyond integers.**

11. **Big decimals**: scale, rounding modes, and an upgrade guard driven by the error bound.
12. **NTT multiplication** for very large numbers across lanes.

## First user

lattice-exact's `certgen` orthogonalizes vectors over ℤ[ζ₁₂], four big integers to an element, and spends its effort
holding coefficient growth down. Measured on one 4D lattice (`Tri4 2 3 2 3 2 2 1`, 144 vectors), on the CPU with
`BigInteger`; every variant that finished gave the same vectors, 490 bits at their widest:

| Growth held down by | Widest intermediate |
| --- | --- |
| GCD of the whole vector after each projection (as `certgen` does) | 2452 bits |
| the same, and the projection's two scalars reduced by their own GCD first | 739 bits |
| the two scalars only, the vector once at the end | 12654 bits |
| small primes only (2 to 13), the vector once at the end | over 53453 bits, stopped after 60 s |
| every projection taken from the original vector, over a common denominator | 12655 bits |

So the GCD stays, and reducing the two scalars first is worth doing: the width, and with it the tier, falls by about
three. The last row trades width for depth: the earlier vectors are orthogonal already, so exact projections do not
depend on one another and can run together, but over a denominator as wide as the widest intermediate. Which wins on a
GPU is not measured.

## Deferred

**A residue number system.** A number as its residues modulo many coprime primes. Add, subtract and multiply are
carry-free and componentwise, which maps straight onto vectors; comparison, sign, division and overflow detection
need the number rebuilt (Chinese remainder or mixed-radix conversion) and are dear. A specialist mode: it pays when
an algorithm runs long stretches of ring operations with few comparisons (polynomial evaluation, integer matrix
products, modular cryptography, multi-modular NTT multiplication). Two properties to keep in mind: going up a tier is
incremental, since adding moduli leaves the residues already computed valid; and it composes with lanes per number,
since its channels are independent lanes or components.

Not built until a workload asks for it: a real workload whose profile, with lanes per number and headroom already
tuned, is dominated by multiplication. The contracts keep the door open: ring and ordering classes (2), a bound the
moduli can be chosen from (3), boundaries to convert at (4), and a guard a redundant modulus can answer (5).

## Open questions

- **Tier widths**: which to lower ahead, and whether to grow by doubling.
- **Decimal rounding**: which modes to offer (half-even at least), and whether scale is per value or per kernel.
- **Bit-width inference in the first version**, or reactive tiers only at first.
- **Where the type lives**: in `core` itself, or a layer above it with its lowering as a pass into `core`, as
  `BranchFusion` is a pass over it.
- **Limb base**: binary limbs, or 10^9 for decimals, whose input and output are then trivial and whose arithmetic is
  dearer.
