#!/usr/bin/env bash
# Builds the particle-field spike into ./out: the shader authored in SupirVast's core IR (ParticleShader.java),
# lowered to SPIR-V, checked by spirv-val, and translated to WGSL by naga. Needs: naga (cargo install naga-cli), the
# SPIR-V tools supirvast fetched into ~/.supirvast, GraalVM JDK 25, and vastir installed in ~/.m2
# (mvn -pl vastir install in the supirvast checkout).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="$here/out"
version="${SUPIRVAST_VERSION:-0.2.4-SNAPSHOT}"
vastir="$HOME/.m2/repository/dev/supirvast/vastir/$version/vastir-$version.jar"
sdk_bin="$(ls -d "$HOME"/.supirvast/vulkan/*/sdk/Bin | tail -1)"
java_home="${SUPIRVAST_JAVA_HOME:-/c/JDK/graalvm-jdk-25.0.3+9.1}"

maven="${SUPIRVAST_MAVEN:-/c/JDK/apache-maven-3.9.16/bin/mvn.cmd}"
winpath() { cygpath -w "$1" 2>/dev/null || echo "$1"; }

mkdir -p "$out"
# vastir's own runtime dependencies (atchung-probe), resolved offline from its pom.
cp_file="$out/vastir.classpath"
(cd "$here/../../vastir" && JAVA_HOME="$java_home" "$maven" -q -o dependency:build-classpath \
  -Dmdep.includeScope=runtime "-Dmdep.outputFile=$(winpath "$cp_file")")
"$java_home/bin/java" -cp "$(winpath "$vastir");$(cat "$cp_file")" "$here/ParticleShader.java" "$out"

for stage in vert frag; do
  "$sdk_bin/spirv-val" "$out/particles.$stage.spv"
  naga "$out/particles.$stage.spv" "$out/particles.$stage.wgsl"
done
echo "== done: serve $here and open index.html"
