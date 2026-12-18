# Exact arithmetic: big integers and big decimals in vastir

Status: **design; steps 1 to 6, 8, 11 and the straight-line part of 9 are built; step 7 was tried and not kept.** Drafted 2026-12-14. Beyond that and the shift semantics (see
*What `core` needs*) nothing here exists yet; what is left to settle is listed at the end.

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
2. **Operations are classed.** *Ring* operations (add, subtract, multiply, shift left, equality) are tagged apart from
   *ordering* operations (compare, sign, divide, shift right). The limb lowering ignores the tag. A residue lowering would use it to
   decide, region by region, where it is legal and where conversions go.
3. **Width is a bound, not a limb count.** The type carries "magnitude below 2^k". Limbs derive a limb count from it;
   residues would derive a set of moduli. The bound is also what bit-width inference computes and what headroom adds
   to.
4. **Boundaries are explicit.** Loading into the type, storing out of it and converting from it are distinct points
   in the IR, where a representation encodes on the way in and decodes on the way out. For limbs they are trivial.
5. **The overflow guard is an abstract hook.** The retry protocol (see *Tiers*) asks only "did this fit?". Limbs
   answer from the bits above the bound; a residue system would answer from a redundant modulus.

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
2. **Guards are cheap**: at each `fit`, one pass over the limbs ORed into a per-item flag. A uniform check, no
   divergence inside the arithmetic. A loop that a comparison ends has to end on the flag too, since a number that did
   not fit may never satisfy it.
3. **Only failures go up a tier.** The host reads the flags once the run's fence is seen, compacts the failed items
   with a scan (the counting sort's machinery), and dispatches them alone at the next width. Every lane of a dispatch
   then runs at one width, so subgroups stay uniform.
4. **The CPU is the last tier.** Truffle runs the same kernel, so the rare item that outgrows the widest GPU tier runs
   on the CPU at whatever width it needs.

**Prediction before reaction.** Integer growth is bounded: a sum needs one bit more than its wider operand, a product
the two operands' bit lengths together. A bit-width inference pass over straight-line code can pick the tier up
front; reaction is then needed only where a loop's count depends on the data (exponentiation chains, iterative
refinement). Tried, and not kept: see step 7.

## What `core` needs

- **Shifts defined for every amount.** Done ahead of this proposal: `SHIFT_LEFT` and `SHIFT_RIGHT` take the amount
  modulo the shifted width, as Java does, on both backends, and the SPIR-V lowering emits the mask rather than leaving
  a shift by the width or more undefined (`ShiftKernelTest`). A multi-limb shift must still treat an amount equal to
  the width itself: masked, `x << 32` is `x`, not 0.
- **Carry and wide-multiply operations.** Done (step 1): `MUL_HIGH`, `ADD_CARRY` and `SUB_BORROW`.
- **Bit counting.** Done (step 2): `HIGHEST_BIT`, `LOWEST_BIT` and `BIT_COUNT`. Division normalizes its divisor with
  the first, and a binary GCD strips factors of two with the second.
- **Clustered subgroup operations**, for lanes per number below the subgroup size. Listed as not yet supported.
- **Shuffles in uniform control flow.** Only at the top level now; a loop over a number spread on a subgroup needs
  them inside control flow that is uniform over the subgroup.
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

1. **Carry and wide-multiply operations.** Done (2026-12-15): `BinaryOp.MUL_HIGH`, `ADD_CARRY` and `SUB_BORROW`, over
   `OpUMulExtended`/`OpSMulExtended`, `OpIAddCarry` and `OpISubBorrow`. Those yield a pair; `core` asks for its high
   word alone, `MUL`, `ADD` and `SUB` being the low one, so an expression still has one value. Whether a driver joins
   the two is not measured. `WideArithmeticKernelTest`: 8 to 64 bits and a vector, CPU == GPU == `BigInteger`.
2. **Bit counting.** Done (2026-12-15): `UnaryOp.HIGHEST_BIT`, `LOWEST_BIT` and `BIT_COUNT`, the first two -1 of
   zero, on 32-bit integers, the width Vulkan and GLSL.std.450 have them at. No bit-field extract: it is a shift and a
   mask, which `core` has. `BitKernelTest`: every power of two and its neighbours, zero and all ones, CPU == GPU ==
   Java.

**Milestone 2: fixed-width big integers, one per lane.**

3. **The type and its lowering.** Done (2026-12-15): `vastir.exact`, a layer above `core`, which neither it nor either
   backend knows of. `BigExpr` says what is computed, signed, over a bound (`BigType`); a `BigLowering` writes it into a
   `Body` as `core` statements; `LimbLowering` is the first, two's complement limbs in u32 locals, unrolled, one number
   to a lane. Add, subtract, multiply, compare, shift by constant and run-time amounts, loads and stores. An
   expression's bound is worked out from its operands', so nothing overflows but at `fit`, which holds a value to a
   narrower bound: where step 4's guard goes, and the straight-line half of step 7. `BigIntegerKernelTest`: bounds from
   20 to 1023 bits, CPU == GPU == `BigInteger`.
4. **The overflow guard.** Done (2026-12-15): `BigLowering.guard` starts watching, and `fitted` is whether every `fit`
   since kept its bound, sticky through loops and branches. Exact at the bound, -2^k included: two's complement would
   let that by, a bit wider than its type says. The kernel decides what to do with the answer; step 5 stores it.
   `BigIntegerKernelTest` trips and clears it at and beside twelve bounds.
5. **Tiers and retries.** Done (2026-12-15): `TieredKernel` in `vastir-tools`. A kernel is written once, for a width it is
   told; a batch runs at the narrowest tier, what did not fit at the next, and what outgrows the last on the CPU,
   doubling up to a ceiling. A result says which width answered each item and how many items each width ran.
   `TieredKernelTest`: 1000 powers, up to 2048 bits, each exact and from the narrowest width that holds it. Simpler
   than designed in two ways, until a measurement asks for more: the host gathers the failures, through
   host arrays, rather than a scan on the device; and every tier is lowered at the start, none in the background.

At the end of milestone 2, exact integers that widen themselves: the first version worth showing.

**Milestone 3: the integers completed.**

6. **Division.** Done (2026-12-16): `BigLowering.divide`, schoolbook, with a remainder and rounding toward zero;
   `divideExact`, by a divisor known to divide, its work cut to the quotient's width where that is stated; and `gcd`,
   binary. Each a loop over limbs, so its code grows with the width and not its square. Dividing by zero trips the
   guard. A GCD's passes depend on the numbers, so its lanes wait for the slowest. `BigIntegerKernelTest`, on limbs
   picked to put an estimated quotient limb wrong.
7. **Bit-width inference** (optional). Tried and not kept (2026-12-17). A lowering that wrote nothing and only worked out
   bounds was run over the author's kernel at each item's input widths, and each item started at the narrowest tier
   sure to hold it; kernels with a loop of their own were left to the tiers. Every item then ran once instead of a third
   of them twice, and `TieredKernel` was slower: picking the tiers on the host cost as much as the reruns it saved, and
   with that cost left out it would only tie (see *Measured*). The reason is structural: the bounds can be known ahead
   only where there is no loop, and a kernel with no loop is cheap to run again. Where a failed attempt is dear, loops of
   divisions or GCDs, nothing can be known ahead. The patch is not in the repository; the measurement is.
8. **Sums across lanes.** Done (2026-12-17): `BigLowering.sum`, over a subgroup, exact, every lane given the total. A number
   is cut into digits that leave a word room for every lane's (27 bits for 32 lanes), each digit summed by itself and
   the carries settled once. A batch is summed in passes, each a 32nd of the last; the host writes those, as there is
   no helper for it yet. A lane whose numbers did not fit spoils the sum for its subgroup, and all of them are told.
   `BigSumKernelTest`: bounds from 1 to 1023 bits, and dot products in passes, CPU == GPU == `BigInteger`.
9. **Lanes per number above 1**: a subgroup per number on the subgroup scans there are, then a workgroup, then
   clustered subgroup operations for the sizes between. Very wide numbers at one lane each need per-invocation arrays
   here, or limbs in workgroup memory. A subgroup per number is done (2026-12-18) for straight-line work:
   `SpreadLimbLowering`, every number at one width of `32 k` limbs, `k` a lane, `k` a power of two. A sum settles its
   carries with a lookahead scan across the lanes. A product multiplies the magnitudes at runs of the narrowest power
   of two of limbs that holds the wider in 32 runs: one number's runs are passed to every lane in turn while the
   other's go round the subgroup, so a lane does `32 j^2` steps, not the square of the width, and the columns' carries
   are settled the same way. Comparisons, fits and the guard reduce over the subgroup. Shifts, division, exact
   division, the GCD and loops are refused: `core` takes shuffles only at a kernel's top level, so a loop needs them
   allowed in control flow uniform over a subgroup, which one number to a subgroup gives, and division needs a loop.
   A workgroup per number and the sizes between are not built.
10. **The auto-tuner**: lanes per number and headroom swept on the probe's per-pass timing, any dial pinnable.

**Milestone 4: beyond integers.**

11. **Big decimals.** Done (2026-12-17): `DecimalExpr`, an unscaled big integer and a scale fixed when the kernel is built,
    as a bound is; add, subtract and multiply exact. `DecimalLowering` rounds as `BigDecimal` does, to a scale or in
    dividing, by all eight `RoundingMode`s; one that `UNNECESSARY` forbids makes `fitted` false, through the new
    `BigLowering.lose`. The guard is `roundWithin`: a value known to within an error its author states is rounded
    right, or `fitted` is false and `TieredKernel` runs it again at a wider working scale. The error is stated rather
    than tracked, which is all a sum of roundings needs; interval arithmetic can come when something needs more.
    `DecimalKernelTest`: every mode on values beside every kind of step, CPU == GPU == `BigDecimal`; and 400 harmonic
    numbers to 30 places, 82 of them run again at 44 places after 34 left their rounding open, every one exact.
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

Among these the GCD is needed, and reducing the two scalars first narrows the widest number by about three. What a
GPU wants is none of them: fraction-free elimination over the whole matrix divides exactly by the pivot before, so a
number never outgrows a minor of the matrix and no GCD is taken until the end. Its numbers stay within 376 bits here,
its dividends about three times that, and it gives the same vectors. See *Measured*.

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

**One kernel over any of these.** A kernel written once and built as float32, big integers, decimals or rationals is
not a feature of this layer: it is a template, with these lowerings as its bindings. See docs/templates.md.

## Measured

2026-12-15, RTX 5070 Ti Laptop against `BigInteger` on the 20 threads of a Core Ultra 7 255HX. Best of five to ten runs,
in ms, every answer checked. *Heavy* is 64 steps of `x = (x * a >> s) + b`; *light* is one `a * b`. *Device* is the kernel
alone, its data already on the GPU. *Tiered* is `TieredKernel` with one tier, `BigInteger` in and out; *before* is the
same without the two fixes below. Runs differ by up to half as much again, the laptop's clocks being what they are.

| Work | Bits | Items | CPU, all threads | Device | Tiered, before | Tiered |
|---|---|---|---|---|---|---|
| heavy | 128 | 100 000 | 54 | 0.33 | 46 | 20 |
| heavy | 256 | 1 000 | 0.63 | 0.20 | 1.8 | 0.88 |
| heavy | 256 | 10 000 | 6.9 | 0.24 | 9.7 | 3.1 |
| heavy | 256 | 100 000 | 69 | 0.76 | 87 | 24 |
| heavy | 512 | 100 000 | 109 | 2.3 | 161 | 48 |
| heavy | 1024 | 100 000 | 218 | 9.7 | 338 | 93 |
| heavy | 2048 | 20 000 | 131 | 9.9 | 165 | 83 |
| light | 256 | 100 000 | 0.42 | 0.10 | 63 | 16 |
| light | 1024 | 100 000 | 1.1 | 2.2 | 296 | 75 |

- **The arithmetic is fast; getting to it is most of the cost.** On heavy work in large batches the kernel alone beats
  every CPU thread by about 10 times at 2048 bits, where schoolbook limbs cost the square of the width, to over 100 at
  128. `TieredKernel`, which has to convert and move every number, keeps 1.6 to 3.6 of that from 10 000 items up, and
  is still a little behind at 1 000.
- **Two fixes made it pay.** The array path of `KernelHandle.run` read its results back from uncached host memory; it now
  prefers cached, as resident reads did, which took 100 000 light items at 256 bits from 42 ms to about 5, and serves
  every kernel run over arrays. And `BigInteger` is converted to limbs and back on every core.
- **A light kernel over host data never pays**: one product costs less than moving it. Keep the data resident, or put
  more of the work in the kernel.
- **Tiers pay.** 200 000 powers, most small: 54 ms over tiers of 256, 512 and 2048 bits, 114 at 2048 alone.
- **Division costs about what a product does.** On the device, 100 000 of each: at 1024 bits by 512, 0.22 ms against
  0.21 for a product, and `divideExact` 0.15; a GCD of two of 512 bits 2.1, where every CPU thread takes 45. Below 512 bits
  `divideExact` gains less. A loop also builds faster: 0.27 s at first for that division, 0.87 for the unrolled product.
  One division over host data is still light work, and moving it costs more than the CPU takes to do it.
- **A trial on lattice-exact pays** (2026-12-17; the elimination is its `certgen/Elim.java`, the kernels are not kept).
  Its 4D certificates come out byte for byte the same by fraction-free elimination: a whole matrix a step, dividing
  exactly, no GCD until the end. For the largest, 288 vectors and numbers to 759 bits, its own `Tri4` takes 214 s, the
  elimination 4.2 s on every CPU thread and about 0.3 s with the GPU, plus some 25 s for the driver's first build of ten
  widths, 3 once cached. Its widths are bounded beforehand, so nothing reruns.
- **State a quotient's width.** There a dividend is three times as wide as its quotient. Stating that to `divideExact` took
  the kernels from about 160 ms to 120. It did not shorten the build.
- **A dot product pays once its data is resident.** A million products of two 256-bit numbers, summed in four passes: 0.22 ms
  on the device, where every CPU thread takes 11; of 512-bit ones 0.47 against 18; 100 000 of 1024-bit ones 0.18
  against 3 to 5. Summing costs less than multiplying, and the whole can take less time than storing the products would.
  Settling the carries once, rather than adding whole numbers lane to lane, takes up to a quarter off at 1024 bits and
  nothing at 128.
- **Decimals cost what integer division does.** 100 000 items, data resident, against `BigDecimal` on every CPU thread: at
  1024 bits a rounding to 10 fewer places takes 0.05 ms against 2.7, a quotient to 20 places 0.11 against 4.1 to 4.8,
  and `roundWithin`, two roundings, 0.08. Below 512 bits the device's times are mostly a dispatch's fixed cost, about
  0.03 ms. One rounding over host data is light work, as one division is.
- **Choosing tiers ahead does not pay.** `x·y + z` over inputs of random widths, tiers 256, 512 and 1024, best of ten,
  the reactive `TieredKernel` against one that chose each item's tier from its inputs' widths: 32 to 37 ms against 46 to
  54 for 100 000 items, 143 to 160 against 207 to 227 for 400 000. Choosing took 58 to 70 ms of that on the host; the
  reruns it saved, a third of the items, cost the device next to nothing.
- **A subgroup per number pays from 4096 bits.** Signed products, data resident, best of eight, one number to a lane
  (`LimbLowering`) against one to a subgroup (`SpreadLimbLowering`) and `BigInteger` on every thread: at 4096 bits,
  100 000 products take 12.4 ms against 4.0 and 39, and 100 take 0.39 against 0.03; at 8192 bits 12.3 ms against
  302 on the CPU, a width one lane a number could not reasonably build. Built in 0.9 s at 4096 bits where one lane a
  number took 31, as its registers ran out. At 2048 bits the subgroup is faster for small batches and slower for
  large; below that, one lane a number wins throughout.
- **Unrolling has a limit, and the driver sets it.** A first build took about 0.1 s at 256 bits, 1.1 at 1024 and 8 to 13
  at 2048, nearly all of it the driver's, which then caches it. Past 1024 bits, build in the background or lower the
  product as a loop.

## Open questions

- **Tier widths**: which to lower ahead, and whether to grow by doubling.
- **Decimal rounding**: settled by step 11. All eight modes, and a scale per value, fixed when the kernel is built.
- **Limb base**: binary limbs, or 10^9 for decimals, whose input and output are then trivial and whose arithmetic is
  dearer.
