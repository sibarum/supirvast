package dev.supirvast.vastir.core;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * A structured region: an ordered sequence of statements forming a single-entry, single-exit body.
 *
 * <p>This is the shared structural notion the naming convention calls out — the same region concept both the
 * SPIR-V structured CFG and the future Truffle tree build on. Nested regions (inside if/loop statements) give
 * structured control flow without a flat block graph.
 *
 * <p><b>Spans.</b> Each statement may carry the {@link SourceSpan} it was written at: {@code spans} runs alongside
 * {@code statements}, one entry each, {@code null} where a statement has none. They are kept here rather than in
 * each statement so that statements stay plain values. Equality and the hash leave spans out on purpose: a span is
 * where a statement came from, not what it means, and a pass that asks whether a region changed, or whether two
 * statements are the same, is asking about meaning. A pass that builds a new region from an old one keeps the spans
 * of what it keeps; {@link #Region(List)} makes a region with none.
 */
public record Region(List<Statement> statements, List<SourceSpan> spans) {

    public Region {
        statements = List.copyOf(statements);
        if (spans.size() != statements.size()) {
            throw new IllegalArgumentException(
                    spans.size() + " spans for " + statements.size() + " statements; a region has one each");
        }
        spans = Collections.unmodifiableList(new ArrayList<>(spans)); // List.copyOf refuses the nulls
    }

    /** A region whose statements carry no spans. */
    public Region(List<Statement> statements) {
        this(statements, Collections.nCopies(statements.size(), null));
    }

    public static Region of(Statement... statements) {
        return new Region(List.of(statements));
    }

    /** Where the statement at {@code index} was written, or {@code null} if nobody said. */
    public SourceSpan span(int index) {
        return spans.get(index);
    }

    /** Equal when the statements are; spans are left out (see the class comment). */
    @Override
    public boolean equals(Object other) {
        return other instanceof Region region && statements.equals(region.statements);
    }

    @Override
    public int hashCode() {
        return statements.hashCode();
    }
}
