# Spike: the vexelray canvas ubershader on WebGPU

Can SupirVast's ubershader architecture drive an interactive page in a browser? This spike takes the **real**
canvas shaders and the **real** shadelet tables and draws them with WebGPU. Nothing is hand-translated.

```
vexelray-canvas jar ─► canvas.vert.spv, canvas.frag.<hash>.spv      (built by supirvast-maven-plugin)
                    ─► spirv-opt --split-combined-image-sampler     (WGSL has no combined samplers)
                    ─► naga ─► .wgsl                                (+ one diagnostic directive, below)
Canvas + LookTable  ─► CanvasDump.java ─► vertices, tables, scene.json
index.html          ─► WebGPU: one pipeline, one draw, hover/drag/animate in JS
```

## Running it

```
bash build.sh           # needs naga (cargo install naga-cli), ~/.supirvast's SPIR-V tools, GraalVM 25, Maven
jwebserver -p 8731 -d <this folder>     # any static server; WebGPU wants localhost or https
```

Open `http://localhost:8731/index.html` in Chrome or Edge. The Claude desktop app's browser pane has no WebGPU
adapter, so it can't show the page.

## What it showed (2026-12-20, Intel Arc xe-lpg, Edge 156 headless)

- **The whole core-set ubershader translates and runs.** It has 18 shadelets: the box, text and field sources and
  every painter. The fragment shader is 451 KB of SPIR-V and 718 KB of WGSL. Naga and the browser both accepted it
  with no warnings. The glow, drop shadow, node stroke and fill, and ring all draw as they should.
- **The interaction model maps straight across.**
  - A hover is a *different look*: new vertices that name another record, with no new data.
  - A drag moves `pos` and `clipRs.xy` together.
  - `@PerInstance` values (the node's stroke width, the ring's offset) are rewritten in the tables each frame with
    `writeBuffer`, exactly as the canvas rewrites its records above `RECORDS_BASE`.
- **It runs at 144 fps** (vsync).
- **The first pipeline build takes about 4 s**, mostly the browser compiling 718 KB of WGSL. The browser's shader
  cache brings that down to about 30 ms on reload. It is the main cost to plan around: the web needs a smaller
  composition than the desktop core set, or a loading state.

## What it needed

1. **Splitting combined image samplers.** The canvas binds its atlas and image as combined image samplers, which WGSL
   doesn't have. `spirv-opt --split-combined-image-sampler --resolve-binding-conflicts` splits each into a
   texture at binding 0 and a sampler at binding 1 of the same group.
2. **`diagnostic(off, derivative_uniformity)`.** The ubershader samples textures inside the look's if-chain, which
   WGSL's uniformity analysis refuses (Naga accepted it; the browser's compiler checks more strictly). The canvas's
   textures have no mipmaps, so the derivatives only ever pick level 0: switching the check off is the sensible
   choice. A proper lowering could emit `textureSampleLevel(…, 0)` for textures it knows have no mips.
3. **Nothing for the Y axis.** Naga flips `position.y` from Vulkan's clip space to WebGPU's itself, and
   `OriginUpperLeft` already matches.

## What this spike doesn't do yet

- No text or images. The atlas and the image are 1x1 white, so the MSDF and image paths compiled but were not drawn.
- The vertices come from Java. A real web runtime would emit them in JS or TS from the same `CanvasVertex` layout;
  the look table could still be built in Java at build time and shipped as data.
- Only the MSDF fragment variant is drawn. The SDF variant translates too.
