# Templates: kernels written over virtual types, methods and operators

Status: **design, not built.** Drafted 2026-12-17. Nothing here exists yet; what is left to settle is listed at the
end. Its first builtin user is generic numerics: one kernel, compiled as float32, as exact integers, as decimals or as
rationals.

docs/language.md (2026-12-20) proposes that templates be written as a library in a staged language, not as an
expansion pass of their own: what this design says templates must do, and how they are tested, stands; its plan's
steps 1 to 3 become steps 3 and 4 there.

## The problem

A kernel's arithmetic is fixed when it is written. `core` has `Type.Float(32)` and `Type.Int(32, true)`;
`vastir.exact` has `BigExpr` over a bound and `DecimalExpr` over a scale; nothing has rationals or IEEE decimals. The
three are unrelated expression types with different operations, so a dot product written for floats has to be
written again for big integers and again for decimals.

The pattern that would fix it has already been built by hand, three times, each in its own shape:

- **`vastir.exact`.** `BigExpr` says what is computed; `LimbLowering` replaces it with `core` written into a `Body`:
  a number becomes a run of u32 locals, an add becomes a carry chain, a division a loop. `DecimalExpr` is a second
  layer of the same over the first.
- **Shadelets** (docs/shadelets.md). A role is a Java method that builds vastir expressions or statements, inlined
  into the one branch that runs it, with contributions to named injection points (declarations, outputs).
- **`TieredKernel`.** A kernel written once for a width it is told, lowered as a family, with a guard to say when an
  item moves up.

A generic numeric type would be a fourth. So the pattern should be a feature, and generic numerics one builtin use of
it, built from parts any other use can take.

## The idea

A **template** is a kernel written against things that do not exist in `core`: virtual types, virtual methods, and
operators on them. A **binding** says what each one is. **Expansion** is a pass that, given a template and a binding,
replaces every virtual thing with `core`, so the result is an ordinary kernel and neither backend knows templates
exist. It is monomorphization: one template, many bindings, each expanded on its own.

The template is **data**, as `core` is, not Java that runs once and leaves `core` behind. Replacement rules (below)
match shapes in it, such as `a * b + c`, and they can only see shapes that are still there. Java builders sit on top,
as `Body` sits on top of `core`.

It sits above `core`. It is the start of the `kernel` level in TODO.md, whose first feeder pass was to be
monomorphization; see *Open questions*.

## The parts

Each part is general. Generic numerics uses all of them; another template may use one.

### Virtual types

A name in the template, `N`, that a binding gives a **representation**. The representation decides more than which
`core` type a value is: it decides **where and how everything a value needs is constructed**.

| Scope | What the binding constructs there | float32 | big integer, 256 bits |
| --- | --- | --- | --- |
| a value | the locals that hold one value | one f32 local | eight u32 locals |
| a function | scratch the operations share | nothing | a division's remainder limbs |
| a module | helper functions, tables, shared arrays | nothing | a static `divide`, if it is not inlined |
| a boundary | how a value is loaded, stored, converted | one column, one word | a column of limbs, a stride |

The boundaries are contract 4 of docs/exact-arithmetic.md, made general: loading into the representation, storing out
of it and converting between two are distinct points, where it encodes and decodes.

A representation is a value object, as `Type` is. Two uses of one representation share their module-scope
declarations, deduplicated by equality as `CoreToSpirv` deduplicates types. A virtual type may be built over another:
a decimal is a big integer and a scale, a rational two big integers.

### Virtual methods

A call in the template whose body the binding supplies, and which **replaces the caller's AST** at expansion. The
binding also picks the form the replacement takes, per method:

| Form | What expansion writes | When |
| --- | --- | --- |
| **intrinsic** | one `core` expression | float add is `BinaryOp.ADD` |
| **inline** | statements spliced before the call, and an expression for its value | a carry chain; what `LimbLowering` does now |
| **static** | one `core` `Function` in the module, and an `Expr.Call` at each site | a 2048-bit multiply, whose inlined build takes the driver 8 to 13 s (docs/exact-arithmetic.md, *Measured*) |

The form is a setting, not meaning: every form of one method computes the same thing, so it is a dial in the sense of
docs/exact-arithmetic.md, measured or pinned, and tested by running each form against the others.

**Hoisting.** An inline method in expression position writes statements, which cannot go inside an expression.
Expansion moves them before the statement that holds the call, and keeps what `core` means:

- operands are evaluated in order, once each, as before;
- a call in a `While` condition is re-expanded at the end of the body as well as before the loop, so it runs each
  iteration;
- a call in an arm of a `Select` runs whichever arm is chosen, as `core`'s `Select` evaluates both. Under a guarded
  binding the arm not chosen can still trip the guard (a division by zero there), so a template that means a branch
  writes an `If`.

**The static form needs a function that returns many words.** A `core` `Function` returns one value, and a 256-bit
integer is eight. That waits on TODO.md's `Struct` (or a fixed `Array`) in `type`, or on out-parameters. Until then
a multi-word representation's methods are intrinsic or inline only.

### Operators: overloading and replacement rules

**Overloading.** An operator on virtual operands, `a + b`, is a call of the binding's virtual method for it. Which
operators a binding answers is part of what it declares (below). Mixed operands (`N + int`) go through a declared
conversion, never an implicit one the template's author did not see.

**Replacement rules.** A binding may declare rewrites over the template, applied before expansion: a pattern, a
condition, a replacement. They are how a representation's own best code is reached without the template knowing it:

| Binding | Pattern | Replacement |
| --- | --- | --- |
| float | `a * b + c` | a fused multiply-add, where the binding allows it |
| big integer | `a / b`, where `b` is known to divide `a` | `divideExact`, its work cut to the quotient's width |
| big integer | a sum of one value over the subgroup's lanes | `BigLowering.sum`'s digit split, not a tree of adds |
| rational | the end of an expression | one normalization by the GCD, not one per operation |

Rules apply in declared order, to a fixed point, and each must keep what the template means under its binding; they
are checked as everything is, by the differential harness, with and without the rule. A rule that changes rounding
(fused multiply-add on floats) is one a binding opts into and names; it is never on by default.

### Capabilities

A template states what it needs of each virtual type; a binding states what it gives. They are grouped as contract 2
of docs/exact-arithmetic.md groups operations:

- **ring**: add, subtract, multiply, negate, equality, constants;
- **ordered**: compare, sign;
- **field**: divide;
- **guarded**: the binding can say an item's answer is not to be trusted (see *Tiers*).

Plus any named method a template calls. Expansion refuses a binding that lacks what the template needs, before any
`core` is written, and names what is missing, as a shadelet composition refuses an injection point that does not
exist. So a kernel that divides cannot be built over plain big integers without its author choosing a division with
a rounding.

### Guards

`fitted` in `vastir.exact`, made general: a guarded binding gives an expression that is false for an item whose answer
is not to be trusted. A big integer that outgrew its bound, a decimal whose rounding was left open, a float interval
too wide to round. A binding with no guard (plain floats) is trusted as computed.

## Generic numerics, the builtin

One template interface, `Num`, with the ring, ordered and field capabilities split as above, and bindings built from
the parts:

| Binding | Representation | Methods | Guard | Built from |
| --- | --- | --- | --- | --- |
| float32, float64 | one local | intrinsic | none | `core` as it is |
| big integer, at a bound | u32 limbs | inline; static once multi-word returns exist | `fit` | `LimbLowering`, wrapped |
| decimal, at a scale and rounding mode | a big integer and a scale | inline | `roundWithin` | the big integer binding, wrapped by `DecimalLowering` |
| rational, at a bound | two big integers | inline; GCD normalization as a rule | `fit` on either | the big integer binding |
| IEEE decimal128 | four u32 words, BID | static | none, or inexact | new; when something asks for it |

`BigLowering` and `DecimalLowering` stay as they are and become what the big integer and decimal bindings are written
with. The decimal binding over the big integer binding, and the rational over it too, are the test of whether
bindings compose; if they do not, the parts are wrong.

## Tiers over bindings

`TieredKernel` lowers one kernel as a family indexed by width and moves an item up when its guard trips. With
templates the index can be any binding, so a ladder may cross representations:

- big integer at 256, 512, 1024 bits, then the CPU: what `TieredKernel` does now;
- decimal at a working scale, then a wider one: what `DecimalKernelTest` does now;
- float32 interval, float64 interval, then rationals: fast where floats are good enough, exact where they are not,
  and the interval's width is the guard.

The last needs an interval float binding, which is a binding like the others. `TieredKernel` is generalized to a
ladder of bindings once two kinds of ladder exist to generalize from.

## Testing

The differential harness, as everywhere, with the binding as one more parameter: each template under each binding,
CPU == GPU == a Java reference (`float`, `BigInteger`, `BigDecimal`, a reference rational). Each method form against
the others, and each replacement rule on and off, give the same results. A template expanded twice under one binding
gives the same `core`.

## Plan

In order of dependency. Each step lands on its own.

1. **Templates, expansion, the float bindings.** Virtual types, virtual methods in the intrinsic and inline forms,
   operator overloading, and hoisting. One template, a dot product and a polynomial with a loop, under float32 and
   float64, CPU == GPU == Java.
2. **Capabilities.** A binding that lacks what a template needs is refused at expansion, by name.
3. **The big integer binding**, over `LimbLowering`. The step 1 templates under it, exact against `BigInteger`.
   Generic numerics is first worth showing here.
4. **Replacement rules**, and their first users: `divideExact` and the subgroup sum for big integers, the fused
   multiply-add as an opt-in for floats.
5. **Decimal and rational bindings**, each over the big integer binding.
6. **Tiers over bindings**, once a ladder that crosses representations is wanted.
7. **The static form**, after `type` gains `Struct` or a fixed `Array`.
8. **IEEE decimal128**, and other representations, when something asks.

## Open questions

- **Is this the `kernel` level?** TODO.md plans a `kernel` level above `core` whose feeder passes include
  monomorphization. Templates could be its first piece, or a level of their own that `kernel` later builds on.
- **Multi-word returns** for the static form: `Struct`, a fixed `Array`, or out-parameters.
- **Rule order.** Declared order to a fixed point is simple; whether rules from two bindings that are composed (a
  rational over a big integer) ever conflict is not known until there are some.
- **A text form.** Supir prints and parses `core`. Whether it gets templates, or they stay Java, as `Body` came
  before Supir.
- **Shadelets.** Roles and injection points are virtual methods and module-scope declarations under another name.
  Whether shadelets are rewritten on templates is for after both exist, not a goal of this design.
