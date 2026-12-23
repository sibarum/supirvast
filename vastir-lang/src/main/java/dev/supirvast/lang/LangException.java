package dev.supirvast.lang;

import dev.supirvast.vastir.core.SourceSpan;

import java.util.List;
import java.util.stream.Collectors;

/** What is wrong with a program: every mistake found, each at its place, with the line it is on. */
public final class LangException extends RuntimeException {

    /** One mistake. */
    public record Diagnostic(SourceSpan at, String message) {

        /** {@code file:line:column: message}, then the line, then a mark under the part of it that is meant. */
        @Override
        public String toString() {
            List<String> lines = at.file().text().lines().toList();
            String head = at + ": " + message;
            if (at.line() > lines.size()) {
                return head;
            }
            String line = lines.get(at.line() - 1);
            int end = at.endLine() == at.line() ? at.endColumn() : line.length() + 1;
            StringBuilder under = new StringBuilder();
            for (int k = 0; k < at.column() - 1 && k < line.length(); k++) {
                under.append(line.charAt(k) == '\t' ? '\t' : ' ');
            }
            return head + "\n    " + line + "\n    " + under + "^".repeat(Math.max(1, end - at.column()));
        }
    }

    private final transient List<Diagnostic> diagnostics;

    LangException(List<Diagnostic> diagnostics) {
        super(diagnostics.stream().map(Diagnostic::toString).collect(Collectors.joining("\n")));
        this.diagnostics = List.copyOf(diagnostics);
    }

    LangException(SourceSpan at, String message) {
        this(List.of(new Diagnostic(at, message)));
    }

    public List<Diagnostic> diagnostics() {
        return diagnostics;
    }
}
