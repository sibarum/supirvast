package dev.supirvast.supir;

import dev.supirvast.vastir.core.AtomicOp;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Builtin;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.InterfaceVar;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.PushConstants;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.ShaderStage;
import dev.supirvast.vastir.core.SharedArray;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.SubgroupOp;
import dev.supirvast.vastir.core.Texture;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Parses the flat Supir assembly into a {@code core} {@link CoreModule}. The language is three-address: one
 * operation per line, every intermediate named, operands restricted to <em>atoms</em> (names and literals) so
 * there are no nested expression trees. Structured {@code if}/{@code loop} blocks carry the only control flow.
 * Mnemonics have fixed arity, which is what lets the parser stay line-break-insensitive.
 *
 * <p>This is the read half of the textual-IR pair; {@link Printer} is the write half. Errors are reported as
 * {@link SupirParseException} with the offending token's {@link Span}.
 */
final class Parser {

    private static final Map<String, BinaryOp> BINARY = Map.ofEntries(
            Map.entry("add", BinaryOp.ADD), Map.entry("sub", BinaryOp.SUB), Map.entry("mul", BinaryOp.MUL),
            Map.entry("div", BinaryOp.DIV), Map.entry("mod", BinaryOp.MOD),
            Map.entry("mulhi", BinaryOp.MUL_HIGH), Map.entry("addc", BinaryOp.ADD_CARRY),
            Map.entry("subb", BinaryOp.SUB_BORROW),
            Map.entry("band", BinaryOp.BIT_AND), Map.entry("bor", BinaryOp.BIT_OR),
            Map.entry("bxor", BinaryOp.BIT_XOR), Map.entry("shl", BinaryOp.SHIFT_LEFT),
            Map.entry("shr", BinaryOp.SHIFT_RIGHT), Map.entry("lt", BinaryOp.LESS_THAN),
            Map.entry("gt", BinaryOp.GREATER_THAN), Map.entry("eq", BinaryOp.EQUAL),
            Map.entry("land", BinaryOp.LOGICAL_AND), Map.entry("lor", BinaryOp.LOGICAL_OR));

    private static final Map<String, UnaryOp> UNARY = Map.of(
            "neg", UnaryOp.NEGATE, "bnot", UnaryOp.NOT, "lnot", UnaryOp.LOGICAL_NOT,
            "msb", UnaryOp.HIGHEST_BIT, "lsb", UnaryOp.LOWEST_BIT, "bitcount", UnaryOp.BIT_COUNT);

    /** Math intrinsic mnemonic → (function, operand count). */
    private record MathOp(MathFn fn, int arity) {}

    private static final Map<String, MathOp> MATH = buildMath();

    private final List<Lexer.Token> tokens;
    private final SourceFile file;
    private int index = 0;
    private final Scope moduleScope = new Scope();
    private final CoreModule module = new CoreModule();

    private Parser(List<Lexer.Token> tokens, SourceFile file) {
        this.tokens = tokens;
        this.file = file;
    }

    static CoreModule parse(String source) {
        return parse("<supir>", source);
    }

    static CoreModule parse(String name, String source) {
        return new Parser(new Lexer(source).tokenize(), new SourceFile(name, source)).run();
    }

    private CoreModule run() {
        while (peek().kind() != Lexer.Kind.EOF) {
            topLevel();
        }
        if (module.entryPoints().isEmpty()) {
            throw new SupirParseException(peek().span(), "module declares no entry point "
                    + "(vertex/fragment/compute)");
        }
        return module;
    }

    // --- top level ------------------------------------------------------------------------------------------

    private void topLevel() {
        Lexer.Token t = peek();
        String word = identText(t);
        if (word == null) {
            throw new SupirParseException(t.span(), "expected vertex, fragment, compute, fn, or a "
                    + "resource declaration");
        }
        switch (word) {
            case "vertex", "fragment" -> graphicsEntry(word);
            case "compute" -> computeEntry();
            case "fn" -> {
                Function fn = function();
                moduleScope.defineFunction(fn.name(), fn, t.span());
                module.addFunction(fn);
            }
            case "in", "out", "buffer", "shared", "texture", "cubemap", "push" -> declaration(moduleScope);
            default -> throw new SupirParseException(t.span(), "unknown top-level item '" + word + "'");
        }
    }

    private void graphicsEntry(String stageWord) {
        advance(); // stage keyword
        String name = ident("entry name");
        ShaderStage stage = stageWord.equals("vertex") ? ShaderStage.VERTEX : ShaderStage.FRAGMENT;
        Function fn = new Function(name, new Type.FunctionType(Type.VOID, List.of()),
                block(moduleScope.child()));
        module.addEntryPoint(EntryPoint.of(fn, stage));
    }

    private void computeEntry() {
        advance(); // 'compute'
        String name = ident("entry name");
        expectIdent("local_size");
        expect(Lexer.Kind.LPAREN, "(");
        int x = intLiteral("workgroup X");
        expect(Lexer.Kind.COMMA, ",");
        int y = intLiteral("workgroup Y");
        expect(Lexer.Kind.COMMA, ",");
        int z = intLiteral("workgroup Z");
        expect(Lexer.Kind.RPAREN, ")");
        Function fn = new Function(name, new Type.FunctionType(Type.VOID, List.of()), block(moduleScope.child()));
        module.addEntryPoint(EntryPoint.compute(fn, x, y, z));
    }

    private Function function() {
        advance(); // 'fn'
        String name = ident("function name");
        Scope fnScope = moduleScope.child();
        expect(Lexer.Kind.LPAREN, "(");
        List<Type> paramTypes = new ArrayList<>();
        if (peek().kind() != Lexer.Kind.RPAREN) {
            do {
                Lexer.Token pTok = peek();
                String pName = ident("parameter name");
                expect(Lexer.Kind.COLON, ":");
                Type pType = type();
                fnScope.defineParam(pName, new Expr.Param(paramTypes.size(), pType), pTok.span());
                paramTypes.add(pType);
            } while (accept(Lexer.Kind.COMMA));
        }
        expect(Lexer.Kind.RPAREN, ")");
        expect(Lexer.Kind.ARROW, "->");
        Type returnType = type();
        Region body = block(fnScope);
        return new Function(name, new Type.FunctionType(returnType, paramTypes), body);
    }

    // --- blocks, declarations, statements -------------------------------------------------------------------

    private Region block(Scope scope) {
        expect(Lexer.Kind.LBRACE, "{");
        List<Statement> statements = new ArrayList<>();
        List<SourceSpan> spans = new ArrayList<>();
        while (peek().kind() != Lexer.Kind.RBRACE) {
            if (peek().kind() == Lexer.Kind.EOF) {
                throw new SupirParseException(peek().span(), "unbalanced '{' — missing '}'");
            }
            String word = identText(peek());
            if (word != null && isDecl(word)) {
                declaration(scope);
            } else {
                Span first = peek().span();
                statements.add(statement(scope));
                spans.add(sourceSpan(first.through(tokens.get(index - 1).span())));
            }
        }
        expect(Lexer.Kind.RBRACE, "}");
        return new Region(statements, spans);
    }

    /** A parser span, as the {@link SourceSpan} a statement carries into {@code core}. */
    private SourceSpan sourceSpan(Span span) {
        return file.span(span.startLine(), span.startCol(), span.endLine(), span.endCol());
    }

    private static boolean isDecl(String word) {
        return switch (word) {
            case "in", "out", "buffer", "shared", "texture", "cubemap", "push" -> true;
            default -> false;
        };
    }

    private void declaration(Scope scope) {
        Lexer.Token start = peek();
        String word = identText(start);
        advance();
        switch (word) {
            case "in", "out" -> {
                String name = ident("interface name");
                expect(Lexer.Kind.COLON, ":");
                Type type = type();
                int location = at("loc");
                InterfaceVar var = word.equals("in")
                        ? InterfaceVar.input(name, location, type)
                        : InterfaceVar.output(name, location, type);
                // Not interpolated: "@flat" after the location.
                if (peek().kind() == Lexer.Kind.AT && index + 1 < tokens.size()
                        && "flat".equals(tokens.get(index + 1).text())) {
                    advance();
                    advance();
                    var = var.asFlat();
                }
                scope.defineInterface(name, var, start.span());
            }
            case "buffer" -> {
                String name = ident("buffer name");
                expect(Lexer.Kind.COLON, ":");
                Type element = type();
                // "@set N" before the binding, for a buffer outside set 0.
                int set = peek().kind() == Lexer.Kind.AT && index + 1 < tokens.size()
                        && "set".equals(tokens.get(index + 1).text()) ? at("set") : 0;
                int binding = at("binding");
                scope.defineBuffer(name, new Buffer(name, set, binding, element), start.span());
            }
            case "shared" -> {
                // shared NAME : TYPE [ LENGTH ]
                String name = ident("shared array name");
                expect(Lexer.Kind.COLON, ":");
                Type element = type();
                expect(Lexer.Kind.LBRACKET, "[");
                int length = intLiteral("shared array length");
                expect(Lexer.Kind.RBRACKET, "]");
                try {
                    scope.defineShared(name, new SharedArray(name, element, length), start.span());
                } catch (IllegalArgumentException invalid) {
                    throw new SupirParseException(start.span(), invalid.getMessage());
                }
            }
            case "texture" -> {
                String name = ident("texture name");
                // optional @set N, then @binding N
                int set = 0;
                int binding;
                expect(Lexer.Kind.AT, "@");
                String first = ident("set or binding");
                if (first.equals("set")) {
                    set = intLiteral("descriptor set");
                    binding = at("binding");
                } else if (first.equals("binding")) {
                    binding = intLiteral("binding");
                } else {
                    throw new SupirParseException(start.span(), "expected @set or @binding");
                }
                scope.defineTexture(name, new Texture(name, set, binding), start.span());
            }
            case "cubemap" -> {
                String name = ident("cubemap name");
                int binding = at("binding");
                scope.defineTexture(name, Texture.cube(name, binding), start.span());
            }
            case "push" -> pushConstants(scope, start);
            default -> throw new SupirParseException(start.span(), "not a declaration: " + word);
        }
    }

    private void pushConstants(Scope scope, Lexer.Token start) {
        List<PushConstants.Member> members = new ArrayList<>();
        if (accept(Lexer.Kind.LBRACE)) {
            if (peek().kind() != Lexer.Kind.RBRACE) {
                do {
                    members.add(pushMember());
                } while (accept(Lexer.Kind.COMMA));
            }
            expect(Lexer.Kind.RBRACE, "}");
        } else {
            members.add(pushMember()); // shorthand: push NAME : TYPE
        }
        scope.definePushConstants(new PushConstants(members), start.span());
    }

    private PushConstants.Member pushMember() {
        String name = ident("push-constant member name");
        expect(Lexer.Kind.COLON, ":");
        return new PushConstants.Member(name, type());
    }

    private Statement statement(Scope scope) {
        Lexer.Token t = peek();
        String word = identText(t);
        if (word == null) {
            throw new SupirParseException(t.span(), "expected a statement");
        }
        return switch (word) {
            case "ret" -> {
                advance();
                if (startsAtom()) {
                    yield new Statement.Return(atom(scope));
                }
                yield new Statement.ReturnVoid();
            }
            case "discard" -> {
                advance();
                yield new Statement.Discard();
            }
            case "store_result" -> {
                advance();
                yield new Statement.StoreResult(atom(scope));
            }
            case "if" -> ifStatement(scope);
            case "loop" -> loopStatement(scope);
            case "barrier" -> {
                advance();
                yield new Statement.Barrier();
            }
            case "atomic" -> {
                advance();
                yield atomic(scope, null, null, null);
            }
            default -> assignment(scope);
        };
    }

    private static final Map<String, AtomicOp> ATOMIC = Map.of(
            "add", AtomicOp.ADD, "sub", AtomicOp.SUB, "min", AtomicOp.MIN, "max", AtomicOp.MAX,
            "and", AtomicOp.AND, "or", AtomicOp.OR, "xor", AtomicOp.XOR, "exchange", AtomicOp.EXCHANGE);

    /**
     * After {@code atomic}: {@code <op> buf[index], value}, or {@code cmpxchg buf[index], expected, desired},
     * where {@code buf} is a buffer or a shared array. {@code previousName} is the left-hand side when there is
     * one — reassigned if it is already a local, declared with the element type if not — and is bound only
     * after the operands are read, so an operand naming it means the variable from before.
     */
    private Statement atomic(Scope scope, String previousName, Lexer.Token previousAt, Type declared) {
        Lexer.Token opToken = peek();
        String opWord = ident("an atomic operation");
        boolean compareExchange = opWord.equals("cmpxchg");
        AtomicOp op = ATOMIC.get(opWord);
        if (!compareExchange && op == null) {
            throw new SupirParseException(opToken.span(), "unknown atomic operation '" + opWord + "'");
        }
        Lexer.Token bufferToken = peek();
        String bufferName = ident("a buffer");
        Buffer buffer = scope.buffer(bufferName);
        SharedArray array = buffer == null ? scope.shared(bufferName) : null;
        if (buffer == null && array == null) {
            throw new SupirParseException(bufferToken.span(), "undefined buffer '" + bufferName + "'");
        }
        Type element = buffer != null ? buffer.element() : array.element();
        expect(Lexer.Kind.LBRACKET, "[");
        Expr idx = atom(scope);
        expect(Lexer.Kind.RBRACKET, "]");
        expect(Lexer.Kind.COMMA, ",");
        Expr first = atom(scope);
        Expr second = null;
        if (compareExchange) {
            expect(Lexer.Kind.COMMA, ",");
            second = atom(scope);
            if (previousName == null) {
                throw new SupirParseException(opToken.span(), "atomic cmpxchg needs a variable for its outcome");
            }
        }

        LocalVar previous = null;
        if (previousName != null) {
            previous = scope.local(previousName);
            if (previous == null) {
                previous = new LocalVar(previousName, declared != null ? declared : element);
                scope.defineLocal(previousName, previous, previousAt.span());
            }
        }
        try {
            if (array != null) {
                return compareExchange
                        ? new Statement.SharedAtomicCompareExchange(previous, array, idx, first, second)
                        : new Statement.SharedAtomicUpdate(previous, op, array, idx, first);
            }
            return compareExchange
                    ? new Statement.AtomicCompareExchange(previous, buffer, idx, first, second)
                    : new Statement.AtomicUpdate(previous, op, buffer, idx, first);
        } catch (IllegalArgumentException invalid) {
            throw new SupirParseException(opToken.span(), invalid.getMessage());
        }
    }

    private boolean atAtomic() {
        return atWord("atomic");
    }

    private boolean atWord(String keyword) {
        String word = identText(peek());
        if (word != null && word.equals(keyword)) {
            advance();
            return true;
        }
        return false;
    }

    private static final Map<String, SubgroupOp> SUBGROUP_OP = Map.of(
            "add", SubgroupOp.ADD, "mul", SubgroupOp.MUL, "min", SubgroupOp.MIN, "max", SubgroupOp.MAX,
            "and", SubgroupOp.AND, "or", SubgroupOp.OR, "xor", SubgroupOp.XOR);

    /**
     * After {@code subgroup}: {@code reduce|inclusive|exclusive OP, VALUE}, {@code shuffle index|xor|up|down,
     * VALUE, LANE} or {@code vote all|any|all_equal, VALUE}. The result {@code name} is reassigned if it is
     * already a local and declared otherwise, bound only after the operands are read — as for an atomic.
     */
    private Statement subgroup(Scope scope, String name, Lexer.Token at, Type declared) {
        Lexer.Token kindToken = peek();
        String kind = ident("reduce, inclusive, exclusive, shuffle or vote");
        Lexer.Token modeToken = peek();
        String mode = ident("a subgroup operation");
        expect(Lexer.Kind.COMMA, ",");
        Expr value = atom(scope);
        try {
            return switch (kind) {
                case "reduce", "inclusive", "exclusive" -> {
                    SubgroupOp op = SUBGROUP_OP.get(mode);
                    if (op == null) {
                        throw new SupirParseException(modeToken.span(), "unknown subgroup operation '" + mode + "'");
                    }
                    Statement.SubgroupArithmetic.Scan scan = switch (kind) {
                        case "reduce" -> Statement.SubgroupArithmetic.Scan.REDUCE;
                        case "inclusive" -> Statement.SubgroupArithmetic.Scan.INCLUSIVE;
                        default -> Statement.SubgroupArithmetic.Scan.EXCLUSIVE;
                    };
                    yield new Statement.SubgroupArithmetic(result(scope, name, at, declared, value.type()), op, scan,
                            value);
                }
                case "shuffle" -> {
                    Statement.SubgroupShuffle.Kind shuffle = switch (mode) {
                        case "index" -> Statement.SubgroupShuffle.Kind.INDEX;
                        case "xor" -> Statement.SubgroupShuffle.Kind.XOR;
                        case "up" -> Statement.SubgroupShuffle.Kind.UP;
                        case "down" -> Statement.SubgroupShuffle.Kind.DOWN;
                        default -> throw new SupirParseException(modeToken.span(), "unknown shuffle '" + mode + "'");
                    };
                    expect(Lexer.Kind.COMMA, ",");
                    Expr lane = atom(scope);
                    yield new Statement.SubgroupShuffle(result(scope, name, at, declared, value.type()), shuffle,
                            value, lane);
                }
                case "vote" -> {
                    Statement.SubgroupVote.Kind vote = switch (mode) {
                        case "all" -> Statement.SubgroupVote.Kind.ALL;
                        case "any" -> Statement.SubgroupVote.Kind.ANY;
                        case "all_equal" -> Statement.SubgroupVote.Kind.ALL_EQUAL;
                        default -> throw new SupirParseException(modeToken.span(), "unknown vote '" + mode + "'");
                    };
                    yield new Statement.SubgroupVote(result(scope, name, at, declared, Type.BOOL), vote, value);
                }
                default -> throw new SupirParseException(kindToken.span(), "unknown subgroup form '" + kind + "'");
            };
        } catch (IllegalArgumentException invalid) {
            throw new SupirParseException(kindToken.span(), invalid.getMessage());
        }
    }

    /** The local a subgroup operation assigns: the existing one of that name, or a new one of {@code type}. */
    private LocalVar result(Scope scope, String name, Lexer.Token at, Type declared, Type type) {
        LocalVar existing = scope.local(name);
        if (existing != null) {
            return existing;
        }
        LocalVar fresh = new LocalVar(name, declared != null ? declared : type);
        scope.defineLocal(name, fresh, at.span());
        return fresh;
    }

    /** {@code Position = …} / {@code outVar = …} / {@code buf[i] = …} / {@code name[: type] = …}. */
    private Statement assignment(Scope scope) {
        Lexer.Token lhs = peek();
        String name = ident("a statement");

        // buffer or shared-array store: name[index] = value
        if (accept(Lexer.Kind.LBRACKET)) {
            Buffer buffer = scope.buffer(name);
            SharedArray array = buffer == null ? scope.shared(name) : null;
            if (buffer == null && array == null) {
                throw new SupirParseException(lhs.span(), "undefined buffer '" + name + "'");
            }
            Expr idx = atom(scope);
            expect(Lexer.Kind.RBRACKET, "]");
            expect(Lexer.Kind.EQUALS, "=");
            return buffer != null
                    ? new Statement.BufferStore(buffer, idx, rhs(scope))
                    : new Statement.SharedStore(array, idx, rhs(scope));
        }

        // typed local declaration: name : type = value
        if (accept(Lexer.Kind.COLON)) {
            Type declared = type();
            expect(Lexer.Kind.EQUALS, "=");
            if (atAtomic()) {
                return atomic(scope, name, lhs, declared);
            }
            if (atWord("subgroup")) {
                return subgroup(scope, name, lhs, declared);
            }
            Expr value = rhs(scope);
            LocalVar var = new LocalVar(name, declared);
            scope.defineLocal(name, var, lhs.span());
            return new Statement.DeclareVar(var, value);
        }

        expect(Lexer.Kind.EQUALS, "=");
        if (atAtomic()) {
            return atomic(scope, name, lhs, null);
        }
        if (atWord("subgroup")) {
            return subgroup(scope, name, lhs, null);
        }

        Builtin builtin = builtinOrNull(name);
        if (builtin != null) {
            return new Statement.BuiltinWrite(builtin, rhs(scope));
        }
        InterfaceVar iface = scope.iface(name);
        if (iface != null) {
            if (iface.direction() == InterfaceVar.Direction.INPUT) {
                throw new SupirParseException(lhs.span(), "cannot write to input '" + name + "'");
            }
            return new Statement.InterfaceWrite(iface, rhs(scope));
        }
        // local: reassignment if already declared, otherwise a fresh declaration (type inferred from value)
        Expr value = rhs(scope);
        LocalVar existing = scope.local(name);
        if (existing != null) {
            return new Statement.Assign(existing, value);
        }
        LocalVar var = new LocalVar(name, value.type());
        scope.defineLocal(name, var, lhs.span());
        return new Statement.DeclareVar(var, value);
    }

    private Statement ifStatement(Scope scope) {
        advance(); // 'if'
        Expr cond = condition(scope);
        Region thenRegion = block(scope.child());
        Region elseRegion = new Region(List.of());
        if (identText(peek()) != null && identText(peek()).equals("else")) {
            advance();
            elseRegion = block(scope.child());
        }
        return new Statement.If(cond, thenRegion, elseRegion);
    }

    private Statement loopStatement(Scope scope) {
        advance(); // 'loop'
        expectIdent("while");
        Expr cond = condition(scope);
        Region body = block(scope.child());
        return new Statement.While(cond, body);
    }

    /**
     * An {@code if}/{@code while} condition: a single inline atom or operation with atom operands. Kept inline
     * (not hoisted to a prior temp) so a loop condition is re-evaluated each iteration, matching
     * {@link Statement.While}'s single-expression semantics.
     */
    private Expr condition(Scope scope) {
        return rhs(scope);
    }

    // --- right-hand sides: an operation, or a bare atom -----------------------------------------------------

    private Expr rhs(Scope scope) {
        Lexer.Token t = peek();
        String word = identText(t);
        if (word != null && isOperation(word)) {
            return operation(scope);
        }
        return atom(scope);
    }

    private boolean isOperation(String word) {
        return BINARY.containsKey(word) || UNARY.containsKey(word) || MATH.containsKey(word)
                || scalarType(word) != null
                || switch (word) {
                    case "convert", "bitcast", "extract", "mtimes", "sample", "call", "select",
                         "vec", "vec2", "vec3", "vec4", "pc" -> true;
                    default -> false;
                };
    }

    private Expr operation(Scope scope) {
        Lexer.Token t = peek();
        String op = identText(t);
        advance();

        BinaryOp binary = BINARY.get(op);
        if (binary != null) {
            Expr a = atom(scope);
            expect(Lexer.Kind.COMMA, ",");
            Expr b = atom(scope);
            try {
                return new Expr.Binary(binary, a, b);
            } catch (IllegalArgumentException e) { // operand types the operation does not take
                throw new SupirParseException(t.span(), e.getMessage());
            }
        }
        UnaryOp unary = UNARY.get(op);
        if (unary != null) {
            Expr operand = atom(scope);
            try {
                return new Expr.Unary(unary, operand);
            } catch (IllegalArgumentException e) { // an operand type the operation does not take
                throw new SupirParseException(t.span(), e.getMessage());
            }
        }
        MathOp math = MATH.get(op);
        if (math != null) {
            List<Expr> args = operands(scope, math.arity());
            return mathCall(math.fn(), args, t.span());
        }
        Type scalar = scalarType(op);
        if (scalar != null) {
            // polymorphic: `f32 1.0` is a constant, `f32 x` is a conversion
            if (startsLiteral()) {
                return scalarConstant(scalar);
            }
            return new Expr.Convert(atom(scope), scalar);
        }
        return switch (op) {
            case "convert" -> {
                Expr a = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                yield new Expr.Convert(a, type());
            }
            case "bitcast" -> {
                Expr a = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                yield new Expr.Bitcast(a, type());
            }
            case "extract" -> {
                Expr v = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                yield new Expr.VectorExtract(v, intLiteral("component index"));
            }
            case "mtimes" -> {
                Expr m = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                yield new Expr.MatrixTimesVector(m, atom(scope));
            }
            case "select" -> {
                Expr condition = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                Expr ifTrue = atom(scope);
                expect(Lexer.Kind.COMMA, ",");
                Expr ifFalse = atom(scope);
                Expr select;
                try {
                    select = new Expr.Select(condition, ifTrue, ifFalse);
                } catch (IllegalArgumentException e) {
                    throw new SupirParseException(t.span(), e.getMessage());
                }
                yield select;
            }
            case "sample" -> {
                Lexer.Token texTok = peek();
                String texName = ident("texture name");
                Texture texture = scope.texture(texName);
                if (texture == null) {
                    throw new SupirParseException(texTok.span(), "undefined texture '" + texName + "'");
                }
                expect(Lexer.Kind.COMMA, ",");
                Expr uv = atom(scope);
                // An explicit level: ", lod <atom>". Looked at two tokens ahead, since a sample can be an argument.
                if (peek().kind() == Lexer.Kind.COMMA && index + 1 < tokens.size()
                        && "lod".equals(tokens.get(index + 1).text())) {
                    advance();
                    advance();
                    yield new Expr.SampleTexture(texture, uv, atom(scope));
                }
                yield new Expr.SampleTexture(texture, uv);
            }
            case "call" -> call(scope);
            case "vec" -> vecGeneral(scope);
            case "vec2" -> vecShorthand(scope, 2);
            case "vec3" -> vecShorthand(scope, 3);
            case "vec4" -> vecShorthand(scope, 4);
            case "pc" -> pushConstantRead(scope);
            default -> throw new SupirParseException(t.span(), "unknown operation '" + op + "'");
        };
    }

    private Expr call(Scope scope) {
        Lexer.Token nameTok = peek();
        String name = ident("function name");
        Function callee = scope.function(name);
        if (callee == null) {
            throw new SupirParseException(nameTok.span(), "call to undefined function '" + name + "'");
        }
        int arity = callee.signature().parameterTypes().size();
        List<Expr> args = new ArrayList<>();
        for (int i = 0; i < arity; i++) {
            expect(Lexer.Kind.COMMA, ",");
            args.add(atom(scope));
        }
        return new Expr.Call(callee, args);
    }

    private Expr vecGeneral(Scope scope) {
        expect(Lexer.Kind.LANGLE, "<");
        Type element = type();
        expect(Lexer.Kind.COMMA, ",");
        int count = intLiteral("component count");
        expect(Lexer.Kind.RANGLE, ">");
        return new Expr.VectorConstruct(new Type.Vector(element, count), operands(scope, count));
    }

    private Expr vecShorthand(Scope scope, int count) {
        Type element = Type.float32();
        if (accept(Lexer.Kind.LANGLE)) {
            element = type();
            expect(Lexer.Kind.RANGLE, ">");
        }
        return new Expr.VectorConstruct(new Type.Vector(element, count), operands(scope, count));
    }

    private Expr pushConstantRead(Scope scope) {
        Lexer.Token tok = peek();
        String member = ident("push-constant member");
        int idx = scope.pushConstantMember(member);
        if (idx < 0) {
            throw new SupirParseException(tok.span(), "unknown push-constant member '" + member + "'");
        }
        return new Expr.PushConstantRead(scope.pushConstants(), idx);
    }

    /** Reads {@code count} comma-separated atom operands. */
    private List<Expr> operands(Scope scope, int count) {
        List<Expr> args = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            if (i > 0) {
                expect(Lexer.Kind.COMMA, ",");
            }
            args.add(atom(scope));
        }
        return args;
    }

    // --- atoms ----------------------------------------------------------------------------------------------

    private boolean startsAtom() {
        return switch (peek().kind()) {
            case INT, FLOAT, IDENT -> true;
            default -> false;
        };
    }

    private boolean startsLiteral() {
        return peek().kind() == Lexer.Kind.INT || peek().kind() == Lexer.Kind.FLOAT;
    }

    private Expr atom(Scope scope) {
        Lexer.Token t = peek();
        switch (t.kind()) {
            case INT -> {
                advance();
                return new Expr.ConstInt(Type.int32(), t.intValue());
            }
            case FLOAT -> {
                advance();
                return new Expr.ConstFloat(Type.float32(), t.floatValue());
            }
            case IDENT -> {
                return nameAtom(scope, t);
            }
            default -> throw new SupirParseException(t.span(), "expected a value");
        }
    }

    private Expr nameAtom(Scope scope, Lexer.Token t) {
        String name = t.text();
        advance();

        // buffer or shared-array load: name[index]
        if (peek().kind() == Lexer.Kind.LBRACKET) {
            Buffer buffer = scope.buffer(name);
            SharedArray array = buffer == null ? scope.shared(name) : null;
            if (buffer == null && array == null) {
                throw new SupirParseException(t.span(), "undefined buffer '" + name + "'");
            }
            advance(); // '['
            Expr idx = atom(scope);
            expect(Lexer.Kind.RBRACKET, "]");
            return buffer != null ? new Expr.BufferLoad(buffer, idx) : new Expr.SharedLoad(array, idx);
        }

        switch (name) {
            case "true" -> { return new Expr.ConstBool(true); }
            case "false" -> { return new Expr.ConstBool(false); }
            case "invocation_id" -> { return new Expr.InvocationId(); }
            case "local_invocation_id" -> { return new Expr.LocalInvocationId(); }
            case "workgroup_id" -> { return new Expr.WorkgroupId(); }
            case "invocation_count" -> { return new Expr.InvocationCount(); }
            case "subgroup_invocation_id" -> { return new Expr.SubgroupInvocationId(); }
            case "subgroup_size" -> { return new Expr.SubgroupSize(); }
            default -> { /* fall through to lookups */ }
        }
        Builtin builtin = builtinOrNull(name);
        if (builtin != null) {
            return new Expr.BuiltinRead(builtin);
        }
        Expr.Param param = scope.param(name);
        if (param != null) {
            return param;
        }
        LocalVar local = scope.local(name);
        if (local != null) {
            return new Expr.Read(local);
        }
        InterfaceVar iface = scope.iface(name);
        if (iface != null) {
            return new Expr.InterfaceRead(iface);
        }
        int pcMember = scope.pushConstantMember(name);
        if (pcMember >= 0) {
            return new Expr.PushConstantRead(scope.pushConstants(), pcMember);
        }
        throw new SupirParseException(t.span(), "undefined name '" + name + "'");
    }

    // --- types ----------------------------------------------------------------------------------------------

    private Type type() {
        Lexer.Token t = peek();
        String word = identText(t);
        if (word == null) {
            throw new SupirParseException(t.span(), "expected a type");
        }
        advance();
        Type scalar = scalarType(word);
        if (scalar != null) {
            return scalar;
        }
        return switch (word) {
            case "void" -> Type.VOID;
            case "bool" -> Type.BOOL;
            case "vec2" -> vectorType(2);
            case "vec3" -> vectorType(3);
            case "vec4" -> vectorType(4);
            case "vec" -> {
                expect(Lexer.Kind.LANGLE, "<");
                Type element = type();
                expect(Lexer.Kind.COMMA, ",");
                int count = intLiteral("vector count");
                expect(Lexer.Kind.RANGLE, ">");
                yield new Type.Vector(element, count);
            }
            case "mat2" -> squareMatrix(2);
            case "mat3" -> squareMatrix(3);
            case "mat4" -> squareMatrix(4);
            case "mat" -> {
                expect(Lexer.Kind.LANGLE, "<");
                int columns = intLiteral("matrix columns");
                expect(Lexer.Kind.COMMA, ",");
                Type column = type();
                expect(Lexer.Kind.RANGLE, ">");
                if (!(column instanceof Type.Vector v)) {
                    throw new SupirParseException(t.span(), "matrix column type must be a vector");
                }
                yield new Type.Matrix(v, columns);
            }
            default -> throw new SupirParseException(t.span(), "unknown type '" + word + "'");
        };
    }

    /** A {@code vecN} shorthand whose element type is f32 unless an explicit {@code <scalar>} follows. */
    private Type vectorType(int count) {
        Type element = Type.float32();
        if (accept(Lexer.Kind.LANGLE)) {
            element = type();
            expect(Lexer.Kind.RANGLE, ">");
        }
        return new Type.Vector(element, count);
    }

    private Type squareMatrix(int n) {
        return new Type.Matrix(new Type.Vector(Type.float32(), n), n);
    }

    private static Type scalarType(String name) {
        return switch (name) {
            case "i8" -> new Type.Int(8, true);
            case "i16" -> new Type.Int(16, true);
            case "i32" -> Type.int32();
            case "i64" -> Type.int64();
            case "u8" -> new Type.Int(8, false);
            case "u16" -> new Type.Int(16, false);
            case "u32" -> Type.uint32();
            case "u64" -> Type.uint64();
            case "f16" -> new Type.Float(16);
            case "f32" -> Type.float32();
            case "f64" -> Type.float64();
            default -> null;
        };
    }

    private Expr scalarConstant(Type scalar) {
        Lexer.Token t = peek();
        if (scalar instanceof Type.Int intType) {
            if (t.kind() != Lexer.Kind.INT) {
                throw new SupirParseException(t.span(), "integer literal expected for integer type");
            }
            advance();
            return new Expr.ConstInt(intType, t.intValue());
        }
        Type.Float floatType = (Type.Float) scalar;
        double value = t.kind() == Lexer.Kind.INT ? (double) t.intValue() : t.floatValue();
        advance();
        return new Expr.ConstFloat(floatType, value);
    }

    private static Builtin builtinOrNull(String name) {
        return switch (name) {
            case "Position" -> Builtin.POSITION;
            case "VertexIndex" -> Builtin.VERTEX_INDEX;
            case "FragDepth" -> Builtin.FRAG_DEPTH;
            default -> null;
        };
    }

    private Expr mathCall(MathFn fn, List<Expr> args, Span span) {
        Type result = switch (fn) {
            case DOT, LENGTH, DISTANCE -> {
                if (!(args.getFirst().type() instanceof Type.Vector v)) {
                    throw new SupirParseException(span, fn + " expects a vector argument");
                }
                yield v.component();
            }
            default -> args.getFirst().type();
        };
        return new Expr.MathCall(fn, result, args);
    }

    // --- token helpers --------------------------------------------------------------------------------------

    /** Parses {@code @NAME N} and returns N, requiring the tag word to equal {@code expectedTag}. */
    private int at(String expectedTag) {
        expect(Lexer.Kind.AT, "@");
        Lexer.Token tagTok = peek();
        String tag = ident(expectedTag);
        if (!tag.equals(expectedTag)) {
            throw new SupirParseException(tagTok.span(), "expected @" + expectedTag + ", found @" + tag);
        }
        return intLiteral(expectedTag);
    }

    private Lexer.Token peek() {
        return tokens.get(index);
    }

    private void advance() {
        if (index < tokens.size() - 1) {
            index++;
        }
    }

    private boolean accept(Lexer.Kind kind) {
        if (peek().kind() == kind) {
            advance();
            return true;
        }
        return false;
    }

    private void expect(Lexer.Kind kind, String what) {
        if (peek().kind() != kind) {
            throw new SupirParseException(peek().span(), "expected '" + what + "'");
        }
        advance();
    }

    private void expectIdent(String word) {
        Lexer.Token t = peek();
        if (!word.equals(identText(t))) {
            throw new SupirParseException(t.span(), "expected '" + word + "'");
        }
        advance();
    }

    private String ident(String what) {
        Lexer.Token t = peek();
        if (t.kind() != Lexer.Kind.IDENT) {
            throw new SupirParseException(t.span(), "expected " + what);
        }
        advance();
        return t.text();
    }

    private int intLiteral(String what) {
        Lexer.Token t = peek();
        if (t.kind() != Lexer.Kind.INT) {
            throw new SupirParseException(t.span(), "expected an integer " + what);
        }
        advance();
        return Math.toIntExact(t.intValue());
    }

    private static String identText(Lexer.Token t) {
        return t.kind() == Lexer.Kind.IDENT ? t.text() : null;
    }

    private static Map<String, MathOp> buildMath() {
        Map<String, MathOp> m = new java.util.HashMap<>();
        // arity 1
        for (String name : List.of("length", "normalize", "abs", "sign", "sqrt", "inverse_sqrt", "exp", "log",
                "exp2", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "radians", "degrees", "sinh",
                "cosh", "tanh", "asinh", "acosh", "atanh", "round", "round_even", "trunc", "floor", "ceil",
                "fract")) {
            m.put(name, new MathOp(mathFn(name), 1));
        }
        // arity 2
        for (String name : List.of("dot", "distance", "cross", "reflect", "pow", "min", "max", "atan2",
                "step")) {
            m.put(name, new MathOp(mathFn(name), 2));
        }
        // arity 3
        for (String name : List.of("clamp", "mix", "smoothstep", "fma", "face_forward", "refract")) {
            m.put(name, new MathOp(mathFn(name), 3));
        }
        return Map.copyOf(m);
    }

    private static MathFn mathFn(String mnemonic) {
        return MathFn.valueOf(mnemonic.toUpperCase(java.util.Locale.ROOT));
    }
}
