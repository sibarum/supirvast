# A shader language over `kernel`: structure, proofs and tools

Status: **design, not built.** Drafted 2026-12-20. Nothing here exists yet; what is left to settle is listed at the
end. It builds on docs/templates.md and docs/shadelets.md, and on the `kernel` level planned in TODO.md.

## The problem

Writing a shader in vastir is writing its AST by hand. `Body` makes a kernel shorter, and Supir gives `core` a text
form, but Supir is assembly on purpose: one operation per line, every intermediate named, nothing nested. Neither is
a language anyone would choose to write `CanvasShader` or `PbrShader` in.

`core` can now say nearly everything a shader needs: vectors, functions, structured control flow, atomics, workgroup
memory, subgroups, wide integer arithmetic, exact big integers and decimals. What is missing is above it. Three ways to
compose a program have been built by hand, each in its own shape:

- **Shadelets** (docs/shadelets.md): roles (source, modifier, painter, composite) and injection points, written as
  Java methods that build vastir, composed into an ubershader at build time.
- **Templates** (docs/templates.md): virtual types, methods and operators, and bindings that expand them to `core`.
- **Passes** (`vastir.pass`): a multi-pass program over named buffers, as data, run by `PassRunner`.

Each works, and each is Java glue around an AST. A fourth is coming whenever something new needs composing. The
mistakes they leave open are the ordinary ones of shader code: a distance in pixels where canvas units were meant, a
colour in sRGB where linear light was meant, a barrier in divergent control flow found only by a check at lowering, a
location number that two stages disagree on.

TODO.md already says where the answer goes: the infix "modernized shader language" belongs at a higher authoring
layer that lowers *to* this IR.

## The idea

A language whose **lines read like WGSL or Slang**, and whose **structure is what SupirVast has built by hand**:
generics over capabilities, pipelines of roles, pass graphs. It lowers to a `kernel` level, as data, which lowers to
`core`. So both backends, the CPU==GPU harness, `spirv-val`, spirv-cross and the WGSL spike all keep working
without knowing the language exists.

Three things set it apart from the shader languages that already exist, and all three come from what SupirVast is:

1. **Every function also runs on the CPU.** So a shader can be unit-tested and debugged as an ordinary program, a pixel
   at a time, with breakpoints in its own source.
2. **Claims carry witnesses.** A claim the program makes (this index is in bounds, this barrier is uniform, this rewrite
   keeps meaning) is settled by the cheapest thing that can settle it, and the fallback is always the differential
   test. Nothing is assumed.
3. **Composition is declared, not glued.** A shadelet pipeline, a template binding or a pass graph is a declaration
   the compiler checks, not Java that builds an AST.

The language is built in layers, and the syntax is the last and thinnest of them:

```
source text ──parse──▶ kernel (data, with spans) ──expand / check──▶ core ──┬─▶ SPIR-V ─▶ GPU, GLSL/HLSL/MSL
                                                                             ├─▶ Truffle ─▶ CPU, debugger
                                                                             └─▶ WGSL   ─▶ browser
```

## The parts

### 1. The `kernel` level, with spans

TODO.md plans `kernel` above `core`, with feeder passes (monomorphization first) and a legalization to `core`. This
design takes it as the language's target and adds what the language needs of it:

- **`Struct` and fixed `Array`** in `type`, already planned. They also give multi-word returns, which the templates'
  static form waits on.
- **Generics expanded per binding**: templates (docs/templates.md) as `kernel`'s generics, not a level of their own.
  This settles that design's first open question.
- **Source spans on every node.** `core` carries none today; Supir has a `Span` for its own diagnostics only. A span
  goes from the source through `kernel` into `core`, is kept by every pass that rewrites a node, and is emitted on the
  GPU as SPIR-V debug lines and on the CPU as Truffle source sections. Every tool below needs it, so it comes first, not
  last.

`kernel` is data, as `core` is. Java builders sit on it as `Body` sits on `core`, so a program can be built from Java,
from the language, or from both: a shadelet written in the language and a host still written in Java.

### 2. Generics over capabilities

Templates with a syntax. A function is written against capabilities (`Ring`, `Ordered`, `Field`, `Guarded`, or a named
interface), and a binding says what a type is:

```
fn dot<N: Ring>(a: [N; 4], b: [N; 4]) -> N {
    var s = N(0);
    for i in 0..4 { s += a[i] * b[i]; }
    return s;
}
```

`dot<f32>`, `dot<Big<256>>` and `dot<Decimal<12, HalfEven>>` are three expansions of one function, as the templates
design lays out. Two bindings matter beyond numerics, and both are cheap once bindings exist:

- **Dual numbers: forward-mode autodiff.** A binding whose value is `(v, dv)` and whose methods apply the chain rule.
  A gradient of a shading function, a normal from an SDF, a Jacobian for an optimizer, with no new compiler machinery.
  Reverse mode is a real project of its own and is deferred.
- **Intervals: conservative bounds.** A binding whose value is `[lo, hi]`, rounded outward. It gives an SDF's reach,
  a safe step for sphere tracing, and the f32-interval to f64-interval to rational ladder of the templates design.

### 3. Types that say what a number means

**Spaces and encodings** as type parameters, erased at expansion:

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
with the variable that made it divergent. Inference fills in most qualifiers; a function's signature states them, so
a call is checked without looking inside.

### 4. Structure: pipelines, stages, passes and dials

**Pipelines of roles.** A host declares its roles and injection points; a shadelet declares what it contributes; a
composition lists shadelets. The roles of docs/shadelets.md become checked signatures:

```
shadelet Glow : Painter {
    style { color: rgba<Linear, Premul>, radius: f32<Canvas> }
    reach(s) = s.radius;
    fn paint(d: Dist<Canvas>, s: Style) -> rgba<Linear, Premul> { ... }
}
```

The processor that generates a style's layout and reads, and the composition that inlines roles and generates
`distanceAt`, stay as they are; the language is a front for them. One composition still yields both hosts, the canvas
and the panel.

**Stage interfaces by name and type.** A vertex stage's outputs and a fragment stage's inputs are a struct the two
share. The compiler gives them locations; nobody writes `@loc`.

**Pass graphs.** A multi-pass program is declared as passes over named buffers, and the compiler produces the
`Pass`/`BufferSpec` data `PassRunner` already runs. Reads and writes are checked against what each pass declares.

**Dials.** A choice that changes cost and never meaning (a method's form, inline or static; a workgroup size; a
branch fused or not) is written as a dial, pinned or measured, in the sense of docs/exact-arithmetic.md. Every
setting of a dial is a case of the differential test.

### 5. Proofs, each with a fallback

A claim is settled by the first of these that can:

| Settled by | Cost | For example |
| --- | --- | --- |
| the type system | none at run time | spaces, encodings, uniformity, capabilities |
| a solver, at build time | build time | an index below a buffer's length; an integer rewrite rule equal to what it replaces |
| a guard, at run time | a check per item | an exact integer within its bound (`fit` in `vastir.exact`); a division by a value the solver could not rule out as zero |
| the differential test | test time | anything else: CPU == GPU == a Java reference |

A claim is written where it is made (`requires i < len(buf)`, `ensures result >= 0`), and the build reports which
row settled each one. A claim nothing could settle before testing is still checked by the differential test; it is
never dropped and never assumed.

What is in scope, in order of how much it catches for what it costs:

- **Spaces, encodings and uniformity**, above. No solver.
- **Bounds and ranges**, local and opt-in: a claim on a function's parameters and results, checked against its body,
  never inferred across the program. docs/exact-arithmetic.md records why: bit-width inference was tried there and not
  kept. A claim the solver cannot prove becomes a guard, if the author allows it, or an error that names it.
- **Rewrite rules.** A rule on integers or bits is proved equal to what it replaces by an SMT solver over bit-vectors,
  where equality is decidable. A rule on floats that changes rounding (a fused multiply-add) is never proved, only
  named and opted into, as the templates design already requires.
- **Lipschitz bounds** on distance functions, by the interval binding: a proof that a "distance" moves no faster than
  the point does, so a sphere tracer's step, or a painter's offset within reach, is safe.

Out of scope: proofs of whole-program correctness, dependent types, a user-facing proof language. The aim is to catch
the bugs shaders have, not to verify shaders.

### 6. Tools

Each depends on spans (part 1), and most on nothing else.

- **A pixel debugger.** Pick a pixel or an invocation, run that one on the CPU through `CoreToTruffle`, and step through
  it in the language's own source: breakpoints, locals, watch expressions. Truffle provides the debugger protocols
  (Chrome inspector, DAP) to any language whose nodes have source sections and instrumentation tags, so the work is to
  carry spans and tag the nodes, not to write a debugger. The CPU run computes what the GPU computes; the differential
  harness is the evidence.
- **Tests in the language.** A `test` block calls shader functions as ordinary functions on the CPU, with assertions
  and generated inputs, and the same test runs CPU == GPU by default.
- **A lowering view.** Source, `kernel`, `core` (as Supir), SPIR-V, and GLSL or WGSL side by side, linked by span.
- **Live preview.** `vastir-preview`, or a VexelRay host through `ottermate`, rebuilt on save. Per-pass GPU time
  (`-Dprobe.passes=true`) shown against the pass that spent it.
- **A language server**, once the parser exists: diagnostics with the witnesses `Accelerator` and the checks above
  already produce, completion, go-to-definition across shadelets and hosts.

## Testing

As everywhere: the differential harness. Each program in the language lowers to `core` and runs CPU == GPU == a Java
reference. Further:

- **Against the hand-written shaders.** A shader ported into the language computes what its Java-built original
  computes, on both backends, on the same inputs.
- **Spans survive.** Every `core` node after every pass has a span, and it points inside the function it came from.
- **Each proof against its fallback.** A claim the solver settles is also checked by a guard in a test build, so a wrong
  proof is a failing test, not a silent assumption.
- **Each dial at each setting**, and each binding of a generic function, as in docs/templates.md.

## Plan

In order of dependency. Each step lands on its own and is useful without the ones after it.

1. **`kernel` with spans.** `Struct`, fixed `Array`, spans from `kernel` to `core`, SPIR-V debug lines and Truffle
   source sections. Java builders over it. First user: `PbrShader` built through `kernel` instead of `Body`.
2. **Templates in `kernel`.** Steps 1 and 2 of docs/templates.md, done there as `kernel`'s generics.
3. **The syntax and parser.** Functions, structs, generics, stages, tests. First acceptance test: `PbrShader` ported
   into the language, shorter than the original and equal to it under the harness.
4. **Spaces, encodings and uniformity** in the type checker.
5. **The pixel debugger**, over spans and Truffle's instruments.
6. **Shadelets and pass graphs in the language.** Second acceptance test: `CanvasShader` and its shadelets.
7. **Solver-backed claims and rules**, and the dual-number and interval bindings.
8. **The language server and lowering view**, once the syntax has settled.

Two shaders are the acceptance tests because they test different things: `PbrShader` math and generics,
`CanvasShader` composition and spaces. If either is not clearer in the language than in Java, the design is wrong
where it is unclear, and that is where to change it.

## Open questions

- **A name**, and a file extension.
- **Where it lives.** A module of its own in supir-vast (it must not reference VexelRay), with shadelet hosts declared
  in vexelray-canvas in the language.
- **Is the front end a Truffle language?** The parser could build `kernel` directly, or the language could be a Truffle
  language whose CPU run is its own interpreter. The first keeps one CPU path, `CoreToTruffle`, which is the one the
  harness proves; it is the starting assumption.
- **Which solver**, and whether the build can depend on a native one (Z3, cvc5) or needs one on the JVM.
- **Reverse-mode autodiff.** Wanted for neural shading and inverse rendering; it needs a tape or a transpose of the
  program, not a binding.
- **The web backend.** WGSL may compute differently from SPIR-V where behaviour is undefined or defined differently.
  Whether the language exposes that (a target the program states) or only the harness records it.
- **Pontif.** TODO.md plans a `pontif-spirv` adapter that also targets `kernel`. Two front ends on one level is the
  point of `kernel`; whether they share a proof and witness format is not settled.
