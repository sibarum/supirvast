package dev.supirvast.vastir.shader;

import java.util.List;

/**
 * Several {@link ShaderSource}s that are made from one thing, such as the passes of one renderer. The build discovers it as
 * it does a source: a public concrete class with a public no-argument constructor, each of whose {@link #shaders()} is
 * compiled under its own name. So whoever says what the renderer is made from says it once, and not in a class a shader.
 */
public interface ShaderBundle {

    /** The shaders, the same at every call. */
    List<? extends ShaderSource> shaders();
}
