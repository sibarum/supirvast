package dev.supirvast.vastir.core;

import java.util.Objects;

/**
 * A source text that {@link SourceSpan}s point into: a name for people and tools (a path, or {@code <supir>}), and
 * the text itself, so that a debugger can show it and a SPIR-V module can carry it without the file at hand.
 */
public record SourceFile(String name, String text) {

    public SourceFile {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(text, "text");
    }

    /** The span from {@code line:column} to {@code endLine:endColumn} of this file, the end exclusive. */
    public SourceSpan span(int line, int column, int endLine, int endColumn) {
        return new SourceSpan(this, line, column, endLine, endColumn);
    }

    /** The text's name, not the text. */
    @Override
    public String toString() {
        return name;
    }
}
