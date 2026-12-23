package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel.Op;
import dev.supirvast.kernel.Kernel.UnaryOp;
import dev.supirvast.lang.Lexer.Kind;
import dev.supirvast.lang.Lexer.Token;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Tokens to {@link Syntax}, by recursive descent. It stops at the first thing that does not parse. */
final class Parser {

    /** Loosest first. Unlike C's, {@code &}, {@code ^} and {@code |} bind tighter than a comparison. */
    private static final List<Map<String, Op>> LEVELS = List.of(
            Map.of("||", Op.OR),
            Map.of("&&", Op.AND),
            Map.of("==", Op.EQUAL, "!=", Op.NOT_EQUAL, "<", Op.LESS, "<=", Op.LESS_EQUAL, ">", Op.GREATER,
                    ">=", Op.GREATER_EQUAL),
            Map.of("|", Op.BIT_OR),
            Map.of("^", Op.BIT_XOR),
            Map.of("&", Op.BIT_AND),
            Map.of("<<", Op.SHIFT_LEFT, ">>", Op.SHIFT_RIGHT),
            Map.of("+", Op.ADD, "-", Op.SUB),
            Map.of("*", Op.MUL, "/", Op.DIV, "%", Op.MOD));
    private static final int COMPARISONS = 2;

    private static final Map<String, Op> ASSIGNMENTS = Map.of("+=", Op.ADD, "-=", Op.SUB, "*=", Op.MUL, "/=", Op.DIV,
            "%=", Op.MOD, "&=", Op.BIT_AND, "|=", Op.BIT_OR, "^=", Op.BIT_XOR, "<<=", Op.SHIFT_LEFT,
            ">>=", Op.SHIFT_RIGHT);

    private final List<Token> tokens;
    private int at;

    private Parser(List<Token> tokens) {
        this.tokens = tokens;
    }

    static Syntax.File parse(SourceFile file) {
        return new Parser(Lexer.tokens(file)).file();
    }

    private Syntax.File file() {
        List<Syntax.Struct> structs = new ArrayList<>();
        List<Syntax.Constant> constants = new ArrayList<>();
        List<Syntax.Fn> functions = new ArrayList<>();
        List<Syntax.Test> tests = new ArrayList<>();
        while (peek().kind() != Kind.END) {
            switch (peek().kind() == Kind.KEYWORD ? peek().text() : "") {
                case "struct" -> structs.add(struct());
                case "const" -> constants.add(constant());
                case "fn", "extern" -> functions.add(function());
                case "test" -> tests.add(test());
                default -> throw new LangException(peek().at(),
                        "a file holds fn, extern fn, struct, const and test, not " + peek());
            }
        }
        return new Syntax.File(structs, constants, functions, tests);
    }

    private Syntax.Struct struct() {
        SourceSpan from = expect("struct").at();
        String name = name("a struct's name");
        expect("{");
        List<Syntax.Field> fields = fields("}");
        return new Syntax.Struct(name, fields, to(from));
    }

    /** {@code name: type} apart by commas, the last may have one too, up to and with {@code close}. */
    private List<Syntax.Field> fields(String close) {
        List<Syntax.Field> fields = new ArrayList<>();
        while (!take(close)) {
            SourceSpan from = peek().at();
            String name = name("a name");
            expect(":");
            Syntax.TypeName type = type();
            fields.add(new Syntax.Field(name, type, to(from)));
            if (!peek().is(close)) {
                expect(",");
            }
        }
        return fields;
    }

    private Syntax.Constant constant() {
        SourceSpan from = expect("const").at();
        String name = name("a constant's name");
        Syntax.TypeName type = take(":") ? type() : null;
        expect("=");
        Syntax.Expr value = expression();
        expect(";");
        return new Syntax.Constant(name, type, value, to(from));
    }

    private Syntax.Fn function() {
        SourceSpan from = peek().at();
        boolean external = take("extern");
        expect("fn");
        String name = name("a function's name");
        expect("(");
        List<Syntax.Field> parameters = fields(")");
        expect("->");
        Syntax.TypeName returns = type();
        SourceSpan heading = to(from);
        if (external) {
            expect(";");
            return new Syntax.Fn(name, parameters, returns, null, heading);
        }
        return new Syntax.Fn(name, parameters, returns, block(), heading);
    }

    private Syntax.Test test() {
        SourceSpan from = expect("test").at();
        if (peek().kind() != Kind.TEXT) {
            throw new LangException(peek().at(), "a test has a name in quotes, not " + peek());
        }
        String name = next().text();
        List<Syntax.Input> inputs = new ArrayList<>();
        if (take("for")) {
            do {
                SourceSpan start = peek().at();
                String input = name("an input's name");
                expect("in");
                Syntax.Expr low = expression();
                expect("..");
                Syntax.Expr high = expression();
                inputs.add(new Syntax.Input(input, low, high, to(start)));
            } while (take(","));
        }
        Syntax.Expr samples = takeName("samples") ? expression() : null;
        SourceSpan heading = to(from);
        return new Syntax.Test(name, inputs, samples, block(), heading);
    }

    private Syntax.TypeName type() {
        SourceSpan from = peek().at();
        if (take("[")) {
            Syntax.TypeName element = type();
            expect(";");
            Syntax.Expr length = expression();
            expect("]");
            return new Syntax.ArrayOf(element, length, to(from));
        }
        return new Syntax.Named(name("a type"), to(from));
    }

    // --- statements ----------------------------------------------------------------------------------------------

    private List<Syntax.Stmt> block() {
        expect("{");
        List<Syntax.Stmt> out = new ArrayList<>();
        while (!take("}")) {
            out.add(statement());
        }
        return out;
    }

    private Syntax.Stmt statement() {
        SourceSpan from = peek().at();
        if (peek().kind() == Kind.KEYWORD) {
            switch (peek().text()) {
                case "let", "var" -> {
                    boolean mutable = next().text().equals("var");
                    String name = name("a name");
                    Syntax.TypeName type = take(":") ? type() : null;
                    expect("=");
                    Syntax.Expr value = expression();
                    expect(";");
                    return new Syntax.Declare(name, mutable, type, value, to(from));
                }
                case "if" -> {
                    return ifStatement();
                }
                case "while" -> {
                    next();
                    Syntax.Expr condition = expression();
                    SourceSpan heading = to(from);
                    return new Syntax.While(condition, block(), heading);
                }
                case "for" -> {
                    next();
                    String counter = name("a counter's name");
                    expect("in");
                    Syntax.Expr low = expression();
                    expect("..");
                    Syntax.Expr high = expression();
                    SourceSpan heading = to(from);
                    return new Syntax.For(counter, low, high, block(), heading);
                }
                case "break" -> {
                    next();
                    expect(";");
                    return new Syntax.Break(to(from));
                }
                case "continue" -> {
                    next();
                    expect(";");
                    return new Syntax.Continue(to(from));
                }
                case "discard" -> {
                    next();
                    expect(";");
                    return new Syntax.Discard(to(from));
                }
                case "return" -> {
                    next();
                    Syntax.Expr value = expression();
                    expect(";");
                    return new Syntax.Return(value, to(from));
                }
                case "assert" -> {
                    next();
                    Syntax.Expr condition = expression();
                    expect(";");
                    return new Syntax.Assert(condition, to(from));
                }
                case "agree" -> {
                    next();
                    Syntax.Expr value = expression();
                    if (!takeName("within")) {
                        throw new LangException(peek().at(),
                                "say how near the two must be: agree value within 1e-4, not " + peek());
                    }
                    Syntax.Expr within = expression();
                    expect(";");
                    return new Syntax.Agree(value, within, to(from));
                }
                default -> throw new LangException(from, "a statement cannot start with " + peek());
            }
        }
        Syntax.Expr place = unary();
        Op op = null;
        if (!take("=")) {
            op = peek().kind() == Kind.SYMBOL ? ASSIGNMENTS.get(peek().text()) : null;
            if (op == null) {
                throw new LangException(peek().at(), "an assignment is wanted here, = or one like +=, not " + peek());
            }
            next();
        }
        Syntax.Expr value = expression();
        expect(";");
        return new Syntax.Assign(place, op, value, to(from));
    }

    private Syntax.If ifStatement() {
        SourceSpan from = expect("if").at();
        Syntax.Expr condition = expression();
        SourceSpan heading = to(from);
        List<Syntax.Stmt> yes = block();
        List<Syntax.Stmt> no = List.of();
        if (take("else")) {
            no = peek().is("if") ? List.of(ifStatement()) : block();
        }
        return new Syntax.If(condition, yes, no, heading);
    }

    // --- expressions ---------------------------------------------------------------------------------------------

    private Syntax.Expr expression() {
        return binary(0);
    }

    private Syntax.Expr binary(int level) {
        if (level == LEVELS.size()) {
            return unary();
        }
        SourceSpan from = peek().at();
        Syntax.Expr left = binary(level + 1);
        boolean compared = false;
        while (peek().kind() == Kind.SYMBOL && LEVELS.get(level).containsKey(peek().text())) {
            if (compared) {
                throw new LangException(peek().at(), "comparisons do not chain: join two with &&");
            }
            compared = level == COMPARISONS;
            Op op = LEVELS.get(level).get(next().text());
            Syntax.Expr right = binary(level + 1);
            left = new Syntax.Binary(op, left, right, to(from));
        }
        return left;
    }

    private Syntax.Expr unary() {
        SourceSpan from = peek().at();
        UnaryOp op = peek().is("-") ? UnaryOp.NEGATE : peek().is("!") ? UnaryOp.NOT
                : peek().is("~") ? UnaryOp.COMPLEMENT : null;
        if (op == null) {
            return postfix();
        }
        next();
        Syntax.Expr operand = unary();
        return new Syntax.Unary(op, operand, to(from));
    }

    private Syntax.Expr postfix() {
        SourceSpan from = peek().at();
        Syntax.Expr e = primary();
        while (true) {
            if (take(".")) {
                String member = name("a member or lanes");
                e = new Syntax.Dot(e, member, to(from));
            } else if (take("[")) {
                Syntax.Expr index = expression();
                expect("]");
                e = new Syntax.Index(e, index, to(from));
            } else {
                return e;
            }
        }
    }

    private Syntax.Expr primary() {
        Token token = next();
        SourceSpan from = token.at();
        switch (token.kind()) {
            case INTEGER -> {
                String digits = token.text().replace("_", "");
                try {
                    return new Syntax.IntegerLiteral(Long.decode(digits.matches("0+[0-9]+")
                            ? digits.replaceFirst("^0+(?=.)", "") : digits), from);
                } catch (NumberFormatException e) {
                    throw new LangException(from, token + " is not a number that fits");
                }
            }
            case FLOAT -> {
                return new Syntax.FloatLiteral(Double.parseDouble(token.text().replace("_", "")), from);
            }
            case NAME -> {
                return take("(") ? call(token.text(), from) : new Syntax.Name(token.text(), from);
            }
            default -> {
            }
        }
        if (token.is("true") || token.is("false")) {
            return new Syntax.BoolLiteral(token.is("true"), from);
        }
        if (token.is("(")) {
            Syntax.Expr inside = expression();
            expect(")");
            return inside;
        }
        if (token.is("[")) {
            Syntax.Expr first = expression();
            if (take(";")) {
                Syntax.Expr length = expression();
                expect("]");
                return new Syntax.ArrayFill(first, length, to(from));
            }
            List<Syntax.Expr> elements = new ArrayList<>(List.of(first));
            while (take(",") && !peek().is("]")) {
                elements.add(expression());
            }
            expect("]");
            return new Syntax.ArrayLiteral(elements, to(from));
        }
        if (token.is("if")) {
            Syntax.Expr condition = expression();
            expect("{");
            Syntax.Expr yes = expression();
            expect("}");
            expect("else");
            Syntax.Expr no;
            if (peek().is("if")) {
                no = primary();
            } else {
                expect("{");
                no = expression();
                expect("}");
            }
            return new Syntax.Choose(condition, yes, no, to(from));
        }
        throw new LangException(from, "a value is wanted here, not " + token);
    }

    private Syntax.Call call(String name, SourceSpan from) {
        List<String> labels = new ArrayList<>();
        List<Syntax.Expr> arguments = new ArrayList<>();
        while (!take(")")) {
            if (peek().kind() == Kind.NAME && tokens.get(at + 1).is(":")) {
                labels.add(next().text());
                next();
            } else {
                labels.add(null);
            }
            arguments.add(expression());
            if (!peek().is(")")) {
                expect(",");
            }
        }
        return new Syntax.Call(name, labels, arguments, to(from));
    }

    // --- tokens --------------------------------------------------------------------------------------------------

    private Token peek() {
        return tokens.get(at);
    }

    private Token next() {
        Token token = tokens.get(at);
        if (token.kind() != Kind.END) {
            at++;
        }
        return token;
    }

    private boolean take(String wanted) {
        if (peek().is(wanted)) {
            at++;
            return true;
        }
        return false;
    }

    /** A word that is a keyword only where it is looked for. */
    private boolean takeName(String wanted) {
        if (peek().kind() == Kind.NAME && peek().text().equals(wanted)) {
            at++;
            return true;
        }
        return false;
    }

    private Token expect(String wanted) {
        if (!peek().is(wanted)) {
            throw new LangException(peek().at(), "'" + wanted + "' is wanted here, not " + peek());
        }
        return next();
    }

    private String name(String what) {
        if (peek().kind() != Kind.NAME) {
            throw new LangException(peek().at(), what + " is wanted here, not " + peek());
        }
        return next().text();
    }

    /** From {@code from} to the end of the last token taken. */
    private SourceSpan to(SourceSpan from) {
        SourceSpan last = tokens.get(at - 1).at();
        return from.file().span(from.line(), from.column(), last.endLine(), last.endColumn());
    }
}
