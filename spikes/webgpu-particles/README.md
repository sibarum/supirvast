# Spike: particle fields, authored in SupirVast, run in WebGPU

Electron clouds as volumetric fog, with the electrons themselves jumping to a fresh random place inside their cloud
every frame. The scenes are hydrogen-like orbitals, a water molecule, and a helium-4 nucleus with its quarks. The
shader is written in SupirVast's core IR. Nothing in this spike is hand-written WGSL.

```
ParticleShader.java (core IR, vastir only) ─► CoreToSpirv ─► spirv-val ─► naga ─► particles.{vert,frag}.wgsl
index.html: scenes, camera, electron sampling, HTML labels ─► one storage buffer ─► one fullscreen draw
```

## Running it

```
bash build.sh                            # needs naga, ~/.supirvast's SPIR-V tools, GraalVM 25, vastir in ~/.m2
jwebserver -p 8732 -d <this folder>      # any static server; WebGPU wants localhost or https
```

Open `http://localhost:8732/index.html` (or add `#water` or `#nucleus`) in Chrome or Edge. Drag to turn the camera
and use the wheel to zoom.

## How it works

- **The fog is |ψ|².** Each cloud is a hydrogen-like orbital (1s, 2s, 2p, 3d z²) or a soft gaussian (bonds, nucleons,
  the gluon haze), scaled so its peak is about 1. The fragment shader marches the view ray in 96 jittered steps and
  accumulates the clouds' emission and absorption. A drifting product of sines (the turbulence) thins and thickens
  the fog into wisps.
- **Electrons are samples of the same |ψ|².** Every frame, at "every" on the jump-rate slider, the page draws each
  electron's new position from its cloud's density by rejection sampling. So over time the electrons fill exactly
  the fog they sit in, and **Afterimages** makes that visible. The density is written twice, in the shader and in JS,
  and the two must agree.
- **Nuclei are solid spheres.** They're ray-traced in the same pass, and the fog marches only up to them.
- **Labels are HTML text over the canvas**, placed where their point projects: the browser does the text.
- **Everything the scene says is in one storage buffer** (`scene`, group 0 binding 0), because WebGPU has no push
  constants. `layout.json`, written by the generator, gives the page the offsets.

## What it showed (2026-12-20, Intel Arc xe-lpg, Edge 156 headless, 1280×800)

- **SupirVast authoring works end to end for the web.** The module lowered by `CoreToSpirv` passes `spirv-val` and
  translates with Naga, and the browser compiles it with no warnings. The pipeline builds in about 170 ms cold; the
  shader is 4 KB of SPIR-V.
- **About 40 fps** at 80% resolution on the integrated GPU, and ~30 fps before two optimisations:
  - each cloud is skipped past its reach (faded to zero there, so the cut never shows);
  - the 80% render resolution.
- **Authoring in Java against the raw core IR is verbose.** A vector times a scalar has to be written as a vector
  times a splat, every swizzle is an extract, and locals need explicit types. `ParticleShader` carries a small
  vocabulary of its own (`add`, `scale`, `loop`, `ifThen`, …). A shared builder in vastir, or the templates proposal,
  would make this the pleasant part instead of the tedious one.

## Not done

- The sampler is on the CPU: fine for tens of electrons, not for thousands. A SupirVast compute kernel that
  rejection-samples on the GPU and writes the points buffer would remove both the CPU cost and the duplicated
  density function.
- No real physics: the clouds don't evolve, the water's orbitals are a cartoon of sp³ lone pairs and bonds, and the
  nucleus is not to scale with anything.
