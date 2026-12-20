package dev.supirvast.vastir.core;

import java.util.Objects;

/**
 * Where a statement was written: a range of a {@link SourceFile}, lines and columns counted from 1, in characters,
 * the end exclusive.
 *
 * <p>A span is where code came from, never what it means. {@link Region} keeps one per statement and leaves them out
 * of its equality, so a pass that compares statements, or two branches that say the same thing on different lines,
 * see what they always saw. The lowerings pass spans on: {@code CoreToSpirv} as {@code OpLine}, with the file's
 * text in {@code OpSource}; {@code CoreToTruffle} as each node's source section.
 */
public record SourceSpan(SourceFile file, int line, int column, int endLine, int endColumn) {

    public SourceSpan {
        Objects.requireNonNull(file, "file");
        if (line < 1 || column < 1) {
            throw new IllegalArgumentException("a span starts at line 1, column 1 or later, not " + line + ":" + column);
        }
        if (endLine < line || endLine == line && endColumn < column) {
            throw new IllegalArgumentException("a span ends before it starts: " + line + ":" + column + " to "
                    + endLine + ":" + endColumn);
        }
    }

    /** {@code name:line:column}, the form a diagnostic leads with. */
    @Override
    public String toString() {
        return file.name() + ":" + line + ":" + column;
    }
}
