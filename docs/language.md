# A staged shader language over `kernel`: macros, structure, proofs and tools

Status: **step 1 of the plan is built** (2026-12-22, see *What is built*), and tried on a BRDF; the rest is design. Drafted 2026-12-20, and revised the same day to make the language staged: programs
that run at build time and write shaders. Revised 2026-12-22 with what vexelray-game-engine needs of it
(*What the game engine needs*), and the plan reordered around that. What is left to settle is listed at the end. It builds on docs/templates.md and docs/shadelets.md, and on the `kernel` level planned in TODO.md.

## What is built

Modules `vastir-lang` (package `dev.supirvast.lang`, and the thin `kernel` in `dev.supirvast.kernel`) and
`vastir-lang-testing`. A file is a resource, `.svl` for now; the language has no name yet.

```
struct Hit { d: f32, at: vec3 }
const MOST = 24;
extern fn noise(p: vec3) -> f32;          // given by Java when the file is loaded

fn march(from: vec3, along: vec3) -> Hit {
    var t = 0.0;
    for step in 0..MOST {
        let d = length(from + t * along) - 1 + 0.1 * noise(from);
        if d < 1e-4 { break; }
        t += d;
    }
    return Hit(d: t, at: from + t * along);
}

test "it stops outside" for p in vec3(2)..vec3(3) samples 500 {
    let hit = march(p, normalize(-p));
    assert hit.d >= 0;                    // on the CPU, and on the GPU
    agree hit within 1e-4;                // the one against the other
}
```

- **Types**: `bool i32 u32 f32 vec2 vec3 vec4`, structs, arrays `[T; n]`. Nothing converts by itself but a whole number
  written out: `2 * x` is of `f32` if `x` is, and `n * x` with an `i32` n is an error.
- **Statements**: `let`, `var`, `=` and `+=` and the like to a variable or any part of one (lanes too: `v.xz = ...`), `if`,
  `for i in a..b`, `while`, `break`, `continue`, `return`, `discard`. `if` is an expression as well. `&&` and `||` stop early.
- **Refused**: recursion, a name used again inside its own scope, a path that returns nothing, code nothing reaches, a
  division or an index known to be wrong. Every mistake in a file is reported at once, at its line and column, and what
  follows from a mistake is not reported again.
- **From Java**: `Lang.load(Owner.class, "file.svl", given...)` is a `Unit`; `function(name)` is a `core.Function` and
  `with(name)` it and all it calls, which is what a shadelet's `helpers()` wants.
- **Tests**: `LangTests.of(unit)` is a JUnit `@TestFactory`'s stream. Samples are the same at every run.
- **The build**: `compile-shaders` checks every `.svl` among a module's classes and fails at the line. `ContentHash` names a
  compiled shader by its code.
- **Not there**: buffers, textures, stages, push constants (step 2), 64-bit and small integers, matrices, generics.

What it was found to cost, on the two fractals of vexelray-game-engine moved over from Java: every number they give on
the CPU is the same to the bit, over 20,000 points each. On the CPU they take as long as they did, within a tenth. A
frame of the demo on an RTX 5070 Ti Laptop takes no longer, and one filled by the Mandelbulb gem 3 to 9% less; why was
not looked into. Structs in variables are held as a variable a member, since a write to a part of a value copies all of
it on the CPU: before that the Mandelbulb was a third slower there.

`x != x` is no test for a NaN on a GPU: a driver may take it that there are none, and NVIDIA's does.

## The problem

Writing a shader in vastir is writing its AST by hand. `Body` makes a kernel shorter, and Supir gives `core` a text
form, but Supir is assembly on purpose: one operation per line, every intermediate named, nothing nested. Neither is
a language anyone would choose to write `CanvasShader` or `PbrShader` in.

`core` can now say nearly everything a shader needs: vectors, functions, structured control flow, atomics, workgroup
memory, subgroups, wide integer arithmetic, exact big integers and decimals. What is missing is above it, and it is
already being written, in Java, as programs that run at build time and write vastir:

- **Shadelets** (docs/shadelets.md): roles are Java methods that build vastir, inlined into the one branch that runs
  them, and the composition generates `distanceAt`, a switch over the sources.
- **`vastir.exact`**: `LimbLowering` writes a carry chain into a `Body` for each add, a loop for each division.
- **`TieredKernel`**: one kernel written for a width it is told, expanded into a family.
- **Templates** (docs/templates.md, not built): virtual types and methods, and bindings that expand them to `core`.

Each is a macro system, built by hand and each in its own shape, with Java as the macro language. Java is good at
running and poor at quoting: the code it writes is a tree of constructor calls, unchecked until it is lowered, with no
source of its own to point an error or a debugger at.

The mistakes left open are the ordinary ones of shader code: a distance in pixels where canvas units were meant, a
colour in sRGB where linear light was meant, a barrier in divergent control flow found only by a check at lowering, a
location number that two stages disagree on.

TODO.md already says where the answer goes: the infix "modernized shader language" belongs at a higher authoring
layer that lowers *to* this IR.

## The idea

A language with **two stages**:

- **Shader code**, which runs on the GPU (and on the CPU, through `CoreToTruffle`). Its lines read like WGSL or Slang.
- **Build-time code** (`comptime`), which runs once, on the CPU, when the shader is built, and writes shader code.
  Types, lists of shadelets, widths, dials and pieces of quoted shader code are its values.

Build-time code takes over what Java does now. Generic numerics, shadelet composition, `distanceAt`, a tier ladder,
unrolling a loop, choosing a dial: each is an ordinary build-time function, in a library, instead of a mechanism of its
own. The compiler keeps only what a library cannot do well: types, checks, rewrite rules, proofs, spans.

Expansion writes **`kernel` data**, not `core`. That is the line docs/templates.md draws ("the template is data, not
Java that runs once and leaves `core` behind"), kept here: after expansion the program is a `kernel` tree like any
other, so rewrite rules still see shapes like `a * b + c`, and every check runs on what will actually run.

```
source ──parse──▶ staged program ──run comptime (Truffle)──▶ kernel (data, spans) ──rules / check──▶ core
                                                                                                    ├─▶ SPIR-V ─▶ GPU, GLSL/HLSL/MSL
                                                                                                    ├─▶ Truffle ─▶ CPU, debugger
                                                                                                    └─▶ WGSL ─▶ browser
```

Four things set it apart from the shader languages that already exist, and all four come from what SupirVast is:

1. **Composition is build-time code, in one mechanism.** A generic function, a shadelet pipeline, a pass graph, a tier
   ladder: functions written in the language, not features of its compiler.
2. **Every shader function also runs on the CPU.** So a shader can be unit-tested and debugged as an ordinary program,
   a pixel at a time, with breakpoints in its own source, including the source of the macro that wrote it.
3. **Claims carry witnesses.** A claim the program makes (this index is in bounds, this barrier is uniform, this rewrite
   keeps meaning) is settled by the cheapest thing that can settle it, and the fallback is always the differential
   test. Nothing is assumed, and no macro can skip it.
4. **Both stages run on Truffle.** Build-time code needs an interpreter; SupirVast is already built on the framework
   for writing one.

## The parts

### 1. The `kernel` level, with spans

TODO.md plans `kernel` above `core`, with feeder passes and a legalization to `core`. It is the target of expansion,
and needs of it:

- **`Struct` and fixed `Array`** in `type`, already planned. They also give multi-word returns.

  **Built (2026-12-20): in `type` and `core`.** Struct and array values are made whole (`Composite`, `Zero`), taken
  apart (`Extract`), passed and returned like any value, and a local is read or written a part at a time along a path
  (`ReadElement`, `AssignElement`) whose array steps may be computed. Both lowerings, with value semantics on the CPU
  (a write copies; nothing aliases) and an index past the end refused there. Not yet: Supir syntax, and structs in
  buffers, stage interfaces and push constants, which need layout decorations.

- **Source spans on every node, with provenance.** A node written by expansion has a chain: the quoted line it came
  from, the macro that holds that line, and each call site that expanded it, outermost last. The chain goes through
  `kernel` into `core`, is kept by every pass that rewrites a node, and is emitted on the GPU as SPIR-V debug lines
  and on the CPU as Truffle source sections. Every tool below needs it, so it comes first.

  **Built (2026-12-20): spans in `core`, per statement.** A `SourceSpan` is a range of a `SourceFile` (a name and the
  text). `Region` keeps one per statement, alongside its statements and left out of its equality, so statements stay
  plain values and a pass that compares them sees what it always did. `Body.at(span)` gives the statements written
  after it a span; Supir's parser gives each statement its own (`Supir.parseModule(name, source)`); `BranchFusion`
  and `Accelerator`'s guard keep the spans of what they keep, and a fused statement takes the span of the one it came
  from. `CoreToSpirv` declares each file once (`OpString`, and `OpSource` with the text, continued past 200 000 bytes)
  and puts an `OpLine` before each statement, again in a loop's condition block, and an `OpNoLine` before a statement
  with no span. `CoreToTruffle` gives each statement node, and each node of a workgroup plan made from a statement, its
  `SourceSection`. Still to come: spans on expressions, provenance chains (nothing expands yet), and the nodes'
  instrumentation tags, which the debugger needs along with a registered Truffle language.

`kernel` is data, as `core` is. Java builders sit on it as `Body` sits on `core`, so a program can be built from Java,
from the language, or from both, and Java hosts can move to the language one at a time.

### 2. Staging

**Build-time values.** A `comptime` parameter or binding is known when the shader is built. Its values may be
anything the build-time language has (integers, strings, lists, records, functions, types) and **code**.

**Code is a typed value.** `quote { ... }` makes a value of type `Code<T>`, where `T` is the shader type of what it
computes. `$(e)` splices a `Code<T>` into the quote around it, and is checked against `T` where it is written. So a
quote that type-checks expands to code that type-checks, for every input that reaches it (the guarantee MetaOCaml
gives): a malformed splice is an error in the macro, at the macro, not in each shader it is used in.

```
comptime fn compose(source: Source, painters: []Painter) -> Code<fn(Frag) -> rgba<Linear, Premul>> {
    return quote |f| {
        let d = $(source.distance)(f.local);
        var acc = rgba(0);
        $(for p in painters { quote { acc = under(acc, $(p.paint)(d, f.style)); } })
        acc
    };
}
```

Outside a `quote` runs at build time; inside is shader code. The syntax is a sketch, not settled.

**Hygiene.** A name a quote introduces never captures or shadows a name at the splice site, and the two stages have
separate scopes: a shader local is not a build-time value, and a build-time value reaches shader code only through a
splice (or as a constant, if its type has a shader form).

**Generic functions are build-time parameters.** A type parameter is a `comptime` parameter whose value is a type:

```
fn dot<N: Ring>(a: [N; 4], b: [N; 4]) -> N {
    var s = N.zero;
    for i in comptime 0..4 { s = s + a[i] * b[i]; }
    return s;
}
```

`dot<f32>`, `dot<Big<256>>` and `dot<Decimal<12, HalfEven>>` are three expansions. A **capability** (`Ring`,
`Ordered`, `Field`, `Guarded`) is an interface a build-time value satisfies, and a generic function's body is checked
against the capability it states, before any expansion, so an error in `dot` is reported once and not once per type.
A **binding** is a build-time record: a representation and its methods, each a quote, or a function that returns one.
`for i in comptime 0..4` unrolls; a plain `for` stays a loop in the shader.

**Build-time code runs on Truffle.** It is the language with more in it (lists, strings, recursion, allocation) than a
shader may have, run by an interpreter of its own built on Truffle. That interpreter is not `CoreToTruffle`, which runs
expanded shader code and is the CPU path the harness proves.

**Expansion is bounded and measured.** Build-time evaluation runs on fuel and stops with the call chain that spent it.
The build reports each kernel's expanded size, since what expansion writes the driver must compile: an inlined
2048-bit multiply already takes it 8 to 13 s (docs/exact-arithmetic.md, *Measured*).

**Expansion is deterministic.** The same program and build-time inputs expand to the same `kernel`, node for node,
so a build is reproducible and a cached expansion is valid.

### 3. Libraries in the language

What is a mechanism of its own today becomes a library, and the parts of each design that are about meaning stay:

| Today | In the language |
| --- | --- |
| templates' virtual types and bindings (docs/templates.md) | build-time records; the bindings `f32`, `f64`, `Big<n>` over `LimbLowering`'s scheme, `Decimal`, `Rational` |
| a method's form, intrinsic, inline or static | a binding's choice: splice the quote, or generate a function once and splice a call |
| a shadelet composition, and `distanceAt` (docs/shadelets.md) | a build-time function from a list of shadelets to a host's fragment body |
| `TieredKernel` | a build-time loop over widths, or over bindings, writing each tier and its guard |
| `Pass`, `BufferSpec` | a build-time pass graph, producing the data `PassRunner` already runs |
| dials | `comptime` parameters; the build enumerates them for the differential test, or measures them |

Docs/templates.md stays the specification of what the numeric library must do (capabilities, guards, tiers, the
hoisting of statements out of expression position) and how it is tested. Its expansion pass, as a Java mechanism, is
not built; the language's expansion is that pass.

Two bindings matter beyond numerics, and both are libraries once bindings are:

- **Dual numbers: forward-mode autodiff.** A value `(v, dv)` and methods that apply the chain rule. A gradient of a
  shading function, a normal from an SDF, a Jacobian for an optimizer.
- **Intervals: conservative bounds.** A value `[lo, hi]`, rounded outward. An SDF's reach, a safe step for sphere
  tracing, the f32-interval to f64-interval to rational ladder of docs/templates.md.

Not a library: **stage interfaces**. A vertex stage's outputs and a fragment stage's inputs are a struct the two
share, and the compiler gives them locations; nobody writes `@loc`. That is the compiler's, because the locations of a
pipeline must agree across everything any library contributes, and the check that two contributions agree is the one
vastir's lowering already makes.

### 4. Types that say what a number means

These are checked on the **expanded** program. A macro can write a `vec2<Canvas>`; it cannot write code that skips
the check on it.

**Spaces and encodings** as type parameters, erased at the end:

```
vec2<Canvas>, vec2<Screen>, vec3<World>, vec3<View>
rgba<Linear, Premul>, rgba<Srgb, Straight>
```

Converting between spaces is a named function (`toScreen(p, pixelsPerUnit)`), never an implicit coercion. Adding a
`Canvas` distance to a `Screen` one is a type error. The shadelets design already has these distinctions (canvas units
against screen pixels, premultiplied layers against a straight-alpha output); here the compiler checks them.

**Uniformity** as a qualifier: `uniform` (the same across the workgroup or subgroup it names) or `varying`. The
analysis exists (`vastir.core.Uniformity`, the barrier check's). Making it visible in types moves the error to the line
that caused it: a barrier, a subgroup operation or a `BranchFusion` candidate under divergent control flow is refused
with the variable that made it divergent, and with the provenance chain when a macro wrote it. Inference fills in most
qualifiers; a function's signature states them.

### 5. Rewrite rules and proofs

**Rewrite rules are not macros.** A rule is declarative: a pattern, a condition, a replacement, as docs/templates.md
has them. A rule written as arbitrary build-time code could do anything, and nothing could prove it keeps meaning; a
pattern and a replacement can be compared. Rules run after expansion, on the `kernel` tree, in declared order to a
fixed point. A library may declare rules (a binding its fused multiply-add, the big integer binding its `divideExact`),
but declares them as rules, not as code that rewrites.

**Proofs.** A claim is settled by the first of these that can:

| Settled by | Cost | For example |
| --- | --- | --- |
| the type system | none at run time | spaces, encodings, uniformity, capabilities |
| a solver, at build time | build time | an index below a buffer's length; an integer rewrite rule equal to what it replaces |
| a guard, at run time | a check per item | an exact integer within its bound (`fit` in `vastir.exact`); a division by a value the solver could not rule out as zero |
| the differential test | test time | anything else: CPU == GPU == a Java reference |

A claim is written in shader code where it is made (`requires i < len(buf)`, `ensures result >= 0`), including inside
a quote, and is checked on each expansion: a macro carries its claims into every shader it writes, and each is settled
there. Proving that a macro writes correct code for every input it could be given is out of scope. The build reports
which row settled each claim; a claim nothing could settle before testing is still checked by the differential test,
never dropped and never assumed.

What is in scope, in order of how much it catches for what it costs:

- **Spaces, encodings and uniformity**, above. No solver.
- **Bounds and ranges**, local and opt-in: a claim on a function's parameters and results, checked against its body,
  never inferred across the program. docs/exact-arithmetic.md records why: bit-width inference was tried there and not
  kept. A claim the solver cannot prove becomes a guard, if the author allows it, or an error that names it.
- **Rewrite rules.** A rule on integers or bits is proved equal to what it replaces by an SMT solver over bit-vectors,
  where equality is decidable. A rule on floats that changes rounding (a fused multiply-add) is never proved, only
  named and opted into.
- **Lipschitz bounds** on distance functions, by the interval binding: a proof that a "distance" moves no faster than
  the point does, so a sphere tracer's step, or a painter's offset within reach, is safe.

Out of scope: proofs of whole-program correctness, dependent types, a user-facing proof language. The aim is to catch
the bugs shaders have, not to verify shaders.

### 6. Tools

Each depends on spans and their provenance (part 1), and most on nothing else.

- **A pixel debugger.** Pick a pixel or an invocation, run that one on the CPU through `CoreToTruffle`, and step through
  it in the language's own source: breakpoints, locals, watch expressions. A line a macro wrote shows its quote and
  each call site that expanded it, and a breakpoint in a quote stops in every expansion of it. Truffle provides the
  debugger protocols (Chrome inspector, DAP) to any language whose nodes have source sections and instrumentation tags,
  so the work is to carry spans and tag the nodes, not to write a debugger. The CPU run computes what the GPU computes;
  the differential harness is the evidence.
- **A build-time debugger.** The same protocols on the build-time interpreter: step through a composition as it writes
  the shader.
- **Tests in the language.** A `test` block calls shader functions as ordinary functions on the CPU, with assertions
  and generated inputs, and the same test runs CPU == GPU by default, under each binding and each dial setting it
  names.
- **An expansion and lowering view.** Source, the expanded `kernel` (as text), `core` (as Supir), SPIR-V, and GLSL or
  WGSL side by side, linked by span.
- **Live preview.** `vastir-preview`, or a VexelRay host through `ottermate`, rebuilt on save. Per-pass GPU time
  (`-Dprobe.passes=true`) shown against the pass that spent it.
- **A language server**, once the parser exists: diagnostics with provenance and with the witnesses `Accelerator` and
  the checks above already produce, completion, go-to-definition across macros, shadelets and hosts.

## Testing

As everywhere: the differential harness. Each program in the language expands to `kernel`, lowers to `core` and runs
CPU == GPU == a Java reference. Further:

- **Against the hand-written shaders and generators.** A shader ported into the language computes what its Java-built
  original computes, on both backends, on the same inputs. A library that replaces a Java generator (`LimbLowering`,
  the shadelet composition) writes code that computes what the generator's code computes.
- **Expansion is deterministic.** Expanding twice gives the same `kernel`, node for node.
- **Typed quotes hold.** Every expansion of a quote that type-checked type-checks, over the libraries' own tests and
  generated build-time inputs; a failure is a bug in the checker, not in the macro.
- **Spans survive.** Every `core` node after every pass has a span, and its provenance chain ends at a call site in the
  program being built.
- **Each proof against its fallback.** A claim the solver settles is also checked by a guard in a test build, so a wrong
  proof is a failing test, not a silent assumption.
- **Each dial at each setting, each binding, each rule on and off**, as in docs/templates.md.

## What the game engine needs

`vexelray-game-engine` is the first project to write its shaders in `core` at length: by 2026-12-22 a marcher, a clip-shell
technique, a composition of shadelets, two fractals and their CPU twin, about 2,200 lines of Java. This section is what
that found, and it is why the plan below is in the order it is. The design above stands; what changes is what comes first.

### What it costs today

`leaningAt` leans a surface's normal with the slope of a fractal's orbit traps. In Java it is 30 lines, most of them
`new Statement.Assign(...)` and `new Expr.Read(...)`. The same function in the language (a sketch):

```
fn leaningAt(o: Object, p: point<World>, n: unit<World>, eps: f32<World>, r: Relief) -> unit<World> {
    var g = vec3(0);
    for c in comptime CORNERS {
        let s = fieldAt(o, p + c * eps);
        g += c * (r.trapA * s.trapA + r.trapB * s.trapB);
    }
    let width = eps / o.scale;
    g = (g - n * dot(g, n)) * 0.25 / (width * (1 + sq(width / r.grain)));
    return normalize(n - g / (1 + length(g) / r.most));
}
```

The length is the smaller cost. What went wrong, or nearly did, was all of kinds a compiler would have caught:

| Found while writing it | What would catch it |
| --- | --- |
| An object's record is read as `load(object + 4)`: some 50 bare offsets, and the CPU twin has five more of its own, in Java, that must agree with them | structs in buffers, and their layout generated for Java |
| An object, a look, a shell and a style are all an `i32` into one table, and any can be passed for another | a typed handle for each |
| A push constant is said three times: its place in a list of names, a constant, and the Java that writes it | one struct, both sides generated |
| `sample.z` is the first trap | structs as results: `core` has had them since 2026-12-20, and nothing made them easy to use |
| A width in the world's units divided by hand into the object's, right only because it was remembered | spaces |
| A parameter added to `shade` broke a test in another module, found by the full build: a call there is a row of 15 floats | calls and tests in the language |
| A compiled shader is named by the layouts it was made from and a revision string moved by hand, **not by its code**. Change a fractal and forget to rebuild a game, and it draws the old shape and stands on the new one | a name that is a hash of the code |
| Leaving a loop is `left = 0`, four times, for want of a `break`; a pixel is abandoned by losing the depth test, for want of a `discard` | both, in `core` |

### Requirements

**R1. The first language is small, and Java can use it at once.** Functions, structs, `let` and `var`, operators,
swizzles, `for`, `while`, `break`, `continue`, early `return`; no stages. Under it is a **thin `kernel`**: the checked tree, with spans, and one legalization to `core`.
**A function in it is a `core.Function` to a Java host, and it may call one a Java host gives it.** That is all a
shadelet's `helpers()` asks for, so a fractal can move over by itself, the week the parser works. This settles for the
unstaged language what *Java and build-time code together* leaves open for the staged one.

**Why `kernel` from the start, and how much of it.** There are to be four backends (SPIR-V, Truffle, JVM bytecode, WGSL),
and whatever goes into `core` is written four times. What can be said in terms of `core` belongs above it and is written
once: loops and leaving them, swizzles, compound assignment, handles and tables, spaces and their erasure. The checker needs a
tree of its own to hang types on in any case, and it may as well be the one staging later expands into, or the front end is
written twice. What `kernel` does **not** have yet is the rest of TODO.md's plan for it: sum types, monomorphizing,
defunctionalizing, recursion, Java builders, provenance chains. They come with the step that uses them, and until
staging does, `kernel` is the language's own business and free to change.

**R2. Types come with it**, not after it. A wrong operand is an error at its line and column, where today it is an
exception from the lowering that names neither.

**R3. A compiled shader is named by its code**: a hash of the `core` that was lowered, spans left out, and of the target.
The build writes the name beside the binary, so nothing need lower a shader at run time to find out what it is called.
*Built as `ContentHash`, with one part missing:* a shader still builds its `core` at startup to be hashed, 0.13 s for the
game engine's two.

**R4. Layouts are said once.** A struct may be a buffer's element, a push constant block or a stage interface, and the
build generates the Java that writes it and reads it. A table of mixed records, which a world's is, needs one thing more: a **handle**
`ref<Object>`, a typed index into a buffer of words, so `o.scale` is a load at an offset nobody writes. The `@Style`
records of vexelray-canvas already generate half of this and should end as one of its users.

**R5. Spaces early.** `World`, `Local` and `View`, and `point`, `vec` and `unit` as kinds of vector: a point does not scale, a
unit vector stays one only through a turn. They need no staging, and a 3D engine confuses them daily. Uniformity can wait;
nothing here has a barrier.

**R6. Tests in the language, CPU against GPU, from the first step.** Not a tool for later: here the CPU run is not only
evidence, it is what the player stands on.

**R7. The CPU path fast enough to ship.** The game runs shader functions on the CPU in every step of the world. Measured
2026-12-22 on a JVM without Graal's compiler, where Truffle only interprets: 0.5 us for a sphere's distance, 4 to 5 for a
Mandelbulb's, and a person pressed against a carved thing takes 1 to 2 ms of a 16 ms step. One function has already been
written a second time by hand in Java to avoid the call (`Twin.off`), which is the copy that drifts. Wanted: `core` to **JVM
bytecode** (the class-file API), vectors taken apart into locals, buffers read from a `float[]` or a segment. To measure
first: the same with Graal's compiler present. A shipped game cannot count on having it, but it says what is there to win.
The interpreter stays, for the debugger, and as the reference the bytecode is tested against.

**R8. Derivatives as a pass, before they are a binding.** A forward derivative of a `core.Function` along a direction is a
rewrite of `core`, and needs neither staging nor generics. A normal takes four distances today and relief four more, each a
whole Mandelbulb. It does not replace differences everywhere: a difference over a pixel's width is also a filter, and an
exact slope at a point shimmers where detail is finer than a pixel. So it is a choice the shader makes.

**R9. `comptime` parameters before quotes.** The first thing wanted of staging is the plainest: one function in two forms.
The Mandelbulb works out a proved step with up to 24 tries a point; collision needs that and the picture does not. A
`comptime prove: bool` and a build-time `if` say so. Composition by quotes is wanted too, but the Java that does it works.

**R10. In `core`, only what a backend alone can do**: `discard`, and a promise about the written depth (SPIR-V's
`DepthGreater` and `DepthLess`), so a hidden clip shell is not marched. `break` and `continue` are legalized to a flag, as
they are written by hand today, and go into `core` if a driver is measured to compile that worse. A table of words needs
nothing of `core`; a struct with a driver's own layout, in a push constant block or an interface, may (R4).

Not needed by it, and so later: exact numerics, tiers, solver-backed claims, rewrite rules, subgroups, pass graphs.

### Its first program

A principled BRDF, which the engine wants next: GGX with energy compensation, Fresnel, metal, clearcoat, thin film. It is
mathematics nearly all the way through, it is written fresh, so nothing is ported, and it has a test that needs no reference
picture: under even white light a white surface returns no more than it is given, at any roughness. f it is not plainly
better to write there than in Java, stop and change the language.

**Written 2026-12-23**, as `light.svl` in vexelray-game-shadelets: that, and a sky, about 200 lines and 130 of
tests. It is plainly better. The formulas read as they do in the papers, and the file says of itself what no test in
Java said of a shader there: it adds the light up over all directions, on both backends, from inside. What the language did:

- The checker stopped a real mistake before anything ran: three colour channels' phases mixed with the eye's three curves,
  a `vec3` where an `f32` was meant.
- `test` found another: a film thinning to nothing did not become the bare surface.
- A struct goes over from Java as one argument, so a light is `lit(surface, toward)` and not fifteen floats.

What was missing, to add when a step is near it:

- **`near(a, b, within)`** for vectors: `abs(x.x - y.x) < e && ...` was written out five times.
- **What a failed `assert` of several parts was given**: it shows both sides of one comparison, not of `a && b`.
- **Libraries.** The next surface's file will want these functions, and so far only Java can hand them over.

## Plan

In order of what the game engine needs, within what depends on what. Each step lands on its own and is useful without the
ones after it. The order drafted first began with the whole of `kernel`, then staging. Here `kernel` starts thin, grows with
the steps that need it, and staging waits until the plain language has been used in earnest.

1. **The shader language, unstaged, over a thin `kernel`** (R1, R2, R3, R6). Parser, types, spans to the expression, the
   legalization to `core`, `test` blocks run CPU == GPU, content names, the Maven goal; `discard` in `core`. **Built
   2026-12-22**, and `mandelbulbAt` and `mengerAt` ported; the BRDF followed on
   2026-12-23 (*Its first program*). *Already there:* statement
   spans, `Struct` and fixed `Array`. Acceptance: the game engine's BRDF written in it; then `mandelbulbAt` ported, equal
   to the original on both backends.
2. **Layouts** (R4, R10). Structs in buffers, push constants and interfaces, handles, and the Java for them generated.
   Legalized to loads of words wherever `core` can already say it.
   Acceptance: `ShellShader` ported, with no offset written by hand on either side.
3. **Spaces** (R5), in the checker of step 1. Encodings (`Linear`, `Srgb`) with them, since they are the same mechanism.
4. **`core` to JVM bytecode** (R7). It depends on nothing here and can go beside any step, first if a world holds a crowd.
5. **The derivative pass** (R8). Depends only on `core`.
6. **`comptime` parameters** (R9): build-time values and `if`, unrolling, specialised forms. The start of the build-time
   interpreter, on Truffle, with fuel.
7. **Typed quotes.** Splices, hygiene, provenance chains, expanding to the `kernel` that is there. First user: unrolling and the
   float bindings of a generic `dot` and polynomial (step 1 of docs/templates.md, as a library).
8. **The pixel debugger**, over spans and Truffle's instruments. It needs only step 1, and moves up the first time a
   picture is wrong and nobody can see why.
9. **Shadelets and pass graphs as libraries.** Acceptance: the game engine's `WorldComposition`, then `CanvasShader` and its
   shadelets, the composition written in the language.
10. **The numeric library.** Capabilities checked before expansion, then the big integer binding over `LimbLowering`'s
    scheme, exact against `BigInteger` (steps 2 and 3 of docs/templates.md). The dual-number and interval bindings.
11. **Uniformity in types, rewrite rules, and solver-backed claims and rules.**
12. **The language server, the build-time debugger and the expansion view**, once the syntax has settled. Colouring and
    errors in an editor can come any time after step 1.

The acceptance tests differ because they test different things: the BRDF mathematics, `ShellShader` layouts and spaces,
`WorldComposition` and `CanvasShader` composition. If any is not clearer in the language than in Java, the design is wrong
where it is unclear, and that is where to change it.

## Open questions

- **A name**, and a file extension. It is `.svl` until there is one.
- **Where it lives.** Modules of its own in supir-vast, as built (it must not reference VexelRay), with shadelet hosts written
  in vexelray-canvas in the language.
- **How much the build-time language has.** Enough to write the libraries above is the floor. Whether it reads files
  (a table, an atlas's layout) or calls Java, and so whether a build stays a function of its sources, is not settled.
- **How a handle is checked.** `ref<Object>` is read from a table of numbers, so something has to vouch for it: the
  generated writer, a check on the CPU path only, or both.
- **Where a file's imports come from.** A game's shader calls functions from an engine's jar. By name, by hash, or by the
  Java that joins them.
- **Java and build-time code together.** Whether a Java builder can call a build-time function and get `kernel`
  back, so a Java host can use a library written in the language before it moves.
- **Capabilities checked before expansion, or after.** Checking a generic body against its capability is what keeps an
  error to one report; how far that can go once bodies branch at build time on the type they are given is not known.
- **Which solver**, and whether the build can depend on a native one (Z3, cvc5) or needs one on the JVM.
- **Reverse-mode autodiff.** Wanted for neural shading and inverse rendering; it needs a tape or a transpose of the
  program, and is a transformation of expanded code, not a binding.
- **The web backend.** WGSL may compute differently from SPIR-V where behaviour is undefined or defined differently.
  Whether the language exposes that (a target build-time code can see and branch on) or only the harness records it.
- **Pontif.** TODO.md plans a `pontif-spirv` adapter that also targets `kernel`. Two front ends on one level is the
  point of `kernel`; whether they share a proof and witness format is not settled.
