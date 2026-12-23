package dev.supirvast.lang;

import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/** Source text to tokens. */
final class Lexer {

    enum Kind { NAME, KEYWORD, INTEGER, FLOAT, TEXT, SYMBOL, END }

    record Token(Kind kind, String text, SourceSpan at) {
        boolean is(String wanted) {
            return (kind == Kind.SYMBOL || kind == Kind.KEYWORD) && text.equals(wanted);
        }

        @Override
        public String toString() {
            return kind == Kind.END ? "the end of the file" : "'" + text + "'";
        }
    }

    static final Set<String> KEYWORDS = Set.of("fn", "struct", "const", "extern", "test", "let", "var", "if", "else",
            "while", "for", "in", "break", "continue", "return", "discard", "true", "false", "assert", "agree");

    /** Longest first, so that {@code <<=} is never {@code <<} and {@code =}. */
    private static final String[] SYMBOLS = {"<<=", ">>=", "->", "..", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
            "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "+", "-", "*", "/", "%", "<", ">", "=", "!", "~", "&", "|",
            "^", "(", ")", "{", "}", "[", "]", ",", ";", ":", "."};

    private final SourceFile file;
    private final String text;
    private int at;
    private int line = 1;
    private int column = 1;

    private Lexer(SourceFile file) {
        this.file = file;
        this.text = file.text();
    }

    static List<Token> tokens(SourceFile file) {
        Lexer lexer = new Lexer(file);
        List<Token> out = new ArrayList<>();
        do {
            out.add(lexer.next());
        } while (out.getLast().kind() != Kind.END);
        return out;
    }

    private Token next() {
        space();
        int startLine = line;
        int startColumn = column;
        int start = at;
        Kind kind;
        if (at == text.length()) {
            return new Token(Kind.END, "", file.span(line, column, line, column));
        }
        char c = text.charAt(at);
        if (Character.isLetter(c) || c == '_') {
            while (at < text.length() && (Character.isLetterOrDigit(peek(0)) || peek(0) == '_')) {
                step();
            }
            kind = KEYWORDS.contains(text.substring(start, at)) ? Kind.KEYWORD : Kind.NAME;
        } else if (digit(c)) {
            kind = number();
        } else if (c == '"') {
            step();
            int inside = at;
            while (at < text.length() && peek(0) != '"' && peek(0) != '\n') {
                step();
            }
            if (peek(0) != '"') {
                throw new LangException(file.span(startLine, startColumn, line, column), "this text is never closed");
            }
            String value = text.substring(inside, at);
            step();
            return new Token(Kind.TEXT, value, file.span(startLine, startColumn, line, column));
        } else {
            kind = Kind.SYMBOL;
            String symbol = null;
            for (String s : SYMBOLS) {
                if (text.startsWith(s, at)) {
                    symbol = s;
                    break;
                }
            }
            if (symbol == null) {
                throw new LangException(file.span(line, column, line, column + 1), "'" + c + "' means nothing here");
            }
            for (int k = 0; k < symbol.length(); k++) {
                step();
            }
        }
        return new Token(kind, text.substring(start, at), file.span(startLine, startColumn, line, column));
    }

    private Kind number() {
        if (peek(0) == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
            step();
            step();
            while (Character.digit(peek(0), 16) >= 0 || peek(0) == '_') {
                step();
            }
            return Kind.INTEGER;
        }
        Kind kind = Kind.INTEGER;
        digits();
        if (peek(0) == '.' && digit(peek(1))) {  // "0..n" is a range, not a float
            kind = Kind.FLOAT;
            step();
            digits();
        }
        if (peek(0) == 'e' || peek(0) == 'E') {
            int sign = peek(1) == '-' || peek(1) == '+' ? 1 : 0;
            if (digit(peek(1 + sign))) {
                kind = Kind.FLOAT;
                step();
                if (sign == 1) {
                    step();
                }
                digits();
            }
        }
        return kind;
    }

    private void digits() {
        while (digit(peek(0)) || peek(0) == '_') {
            step();
        }
    }

    private void space() {
        while (at < text.length()) {
            if (Character.isWhitespace(peek(0)) || peek(0) == '\uFEFF') {
                step();
            } else if (peek(0) == '/' && peek(1) == '/') {
                while (at < text.length() && peek(0) != '\n') {
                    step();
                }
            } else if (peek(0) == '/' && peek(1) == '*') {
                SourceSpan open = file.span(line, column, line, column + 2);
                step();
                step();
                while (!(peek(0) == '*' && peek(1) == '/')) {
                    if (at >= text.length()) {
                        throw new LangException(open, "this comment is never closed");
                    }
                    step();
                }
                step();
                step();
            } else {
                return;
            }
        }
    }

    private static boolean digit(char c) {
        return c >= '0' && c <= '9';
    }

    private char peek(int ahead) {
        return at + ahead < text.length() ? text.charAt(at + ahead) : '\0';
    }

    private void step() {
        if (text.charAt(at++) == '\n') {
            line++;
            column = 1;
        } else {
            column++;
        }
    }
}
