#!/usr/bin/env bash
# Builds the WebGPU canvas spike into ./out: the canvas ubershader's SPIR-V from the vexelray-canvas jar, made
# WebGPU-shaped (combined image samplers split by spirv-opt), translated to WGSL by naga, and a scene drawn by the
# real Canvas (CanvasDump.java). Needs: naga (cargo install naga-cli), the SPIR-V tools supirvast fetched into
# ~/.supirvast, GraalVM JDK 25 and Maven (see SUPIRVAST_JAVA_HOME / SUPIRVAST_MAVEN below).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="$here/out"
github="$(cd "$here/../../.." && pwd)"
canvas_module="$github/vexelray/vexelray-canvas"
version="${CANVAS_VERSION:-0.2.1-SNAPSHOT}"
jar="$HOME/.m2/repository/dev/vexelray/vexelray-canvas/$version/vexelray-canvas-$version.jar"
sdk_bin="$(ls -d "$HOME"/.supirvast/vulkan/*/sdk/Bin | tail -1)"
java_home="${SUPIRVAST_JAVA_HOME:-/c/JDK/graalvm-jdk-25.0.3+9.1}"
maven="${SUPIRVAST_MAVEN:-/c/JDK/apache-maven-3.9.16/bin/mvn.cmd}"

mkdir -p "$out/spv"
rm -f "$out"/*.wgsl

echo "== shaders from $jar"
(cd "$out/spv" && unzip -o -q -j "$jar" 'META-INF/supirvast/shaders/*.spv')

naga "$out/spv/canvas.vert.spv" "$out/canvas.vert.wgsl"
for frag in "$out"/spv/canvas.frag.*.spv; do
  name="$(basename "$frag" .spv)"
  # WGSL has no combined image samplers: split each into a texture and a sampler (the sampler takes binding + 1).
  "$sdk_bin/spirv-opt" --split-combined-image-sampler --resolve-binding-conflicts "$frag" -o "$out/spv/$name.split.spv"
  naga "$out/spv/$name.split.spv" "$out/$name.raw.wgsl"
  # The ubershader samples inside the look's if-chain, which WGSL's uniformity analysis refuses. The canvas's
  # textures have no mipmaps, so the derivatives an implicit-LOD sample takes only pick level 0 anyway: turn the
  # check off rather than rewrite every sample.
  { echo "diagnostic(off, derivative_uniformity);"; cat "$out/$name.raw.wgsl"; } > "$out/$name.wgsl"
  rm "$out/$name.raw.wgsl"
done

echo "== scene from the real Canvas"
cp_file="$out/canvas.classpath"
(cd "$canvas_module" && JAVA_HOME="$java_home" "$maven" -q -o dependency:build-classpath \
  "-Dmdep.outputFile=$(cygpath -w "$cp_file" 2>/dev/null || echo "$cp_file")")
classpath="$(cygpath -w "$jar" 2>/dev/null || echo "$jar");$(cat "$cp_file")"
"$java_home/bin/java" -cp "$classpath" "$here/CanvasDump.java" "$out"

echo "== done: serve $here and open index.html"
