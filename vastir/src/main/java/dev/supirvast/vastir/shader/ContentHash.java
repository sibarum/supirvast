package dev.supirvast.vastir.shader;

import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SharedArray;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.SpirvTarget;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HexFormat;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * A digest of a module's code, for naming what is compiled from it: {@code "world.frag." + ContentHash.of(module(),
 * target())}. A source named so is never served SPIR-V compiled from other code, and nobody has a revision to remember to
 * move.
 *
 * <p>Two modules that say the same thing have one hash, whoever built them and whenever: variables, functions and shared
 * arrays count by the order they are met in, not by which object they are, and where a statement was written
 * ({@link dev.supirvast.vastir.core.SourceSpan}) is left out, so a comment changes nothing. It costs a walk over the module,
 * far less than lowering it.
 */
public final class ContentHash {

    /** Moved when the same module comes to be lowered to something that means otherwise. */
    private static final int LOWERING = 1;

    private final MessageDigest digest;
    private final Map<Object, Integer> met = new IdentityHashMap<>();
    private final Deque<Function> called = new ArrayDeque<>();

    private ContentHash() {
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("every Java has SHA-256", e);
        }
    }

    /** 16 hex digits for {@code module} lowered without limits. */
    public static String of(CoreModule module) {
        return of(module, SpirvTarget.unconstrained());
    }

    /** 16 hex digits for {@code module} lowered against {@code target}. */
    public static String of(CoreModule module, SpirvTarget target) {
        ContentHash h = new ContentHash();
        h.add(LOWERING);
        h.add(target.addressingModel());
        h.add(target.memoryModel());
        h.add(target.maxWorkgroupMemoryBytes());
        h.add(sorted(target.allowedCapabilities()));
        h.add(sorted(target.allowedFeatures()));
        for (EntryPoint e : module.entryPoints()) {
            h.node("entry", e.stage(), e.workgroupSize().toString(), e.function());
        }
        module.functions().forEach(h::add);
        while (!h.called.isEmpty()) {
            Function f = h.called.poll();
            h.node("function", f.name(), f.signature().toString(), f.body());
        }
        return HexFormat.of().formatHex(h.digest.digest(), 0, 8);
    }

    /** A set in an order of its own, since a set's is nobody's promise; null where everything is allowed. */
    private static String sorted(Set<? extends Enum<?>> allowed) {
        return allowed == null ? null : allowed.stream().map(Enum::name).sorted().toList().toString();
    }

    private void node(String what, Object... parts) {
        add(what);
        add(parts.length);
        for (Object part : parts) {
            add(part);
        }
    }

    private void add(Object part) {
        switch (part) {
            case null -> add("null");
            case Expr e -> expr(e);
            case Statement s -> statement(s);
            case Region r -> node("region", r.statements());
            case List<?> list -> node("list", list.toArray());
            case Function f -> {
                if (!met.containsKey(f)) {
                    called.add(f);
                }
                add(number(f));
            }
            case LocalVar v -> {
                boolean first = !met.containsKey(v);
                add(number(v));
                if (first) {
                    add(v.type().toString());
                }
            }
            case SharedArray a -> {
                boolean first = !met.containsKey(a);
                add(number(a));
                if (first) {
                    node("shared", a.element().toString(), a.length());
                }
            }
            // Numbers, names, enums, types and the records of buffers, textures and stage variables, all of which
            // print as what they are. A length first, so that no two run together.
            default -> {
                byte[] text = part.toString().getBytes(StandardCharsets.UTF_8);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    digest.update((byte) (text.length >>> shift));
                }
                digest.update(text);
            }
        }
    }

    private Integer number(Object thing) {
        return met.computeIfAbsent(thing, t -> met.size());
    }

    private void expr(Expr expr) {
        switch (expr) {
            case Expr.ConstInt e -> node("int", e.type().toString(), e.value());
            case Expr.ConstFloat e -> node("float", e.type().toString(), e.value());
            case Expr.ConstBool e -> node("bool", e.value());
            case Expr.Read e -> node("read", e.variable());
            case Expr.InvocationId ignored -> node("invocation");
            case Expr.LocalInvocationId ignored -> node("local");
            case Expr.WorkgroupId ignored -> node("workgroup");
            case Expr.InvocationCount ignored -> node("count");
            case Expr.SubgroupInvocationId ignored -> node("lane");
            case Expr.SubgroupSize ignored -> node("lanes");
            case Expr.SharedLoad e -> node("sharedLoad", e.array(), e.index());
            case Expr.BufferLoad e -> node("load", e.buffer().toString(), e.index());
            case Expr.BuiltinRead e -> node("builtin", e.builtin());
            case Expr.InterfaceRead e -> node("input", e.variable().toString());
            case Expr.Binary e -> node("binary", e.op(), e.lhs(), e.rhs());
            case Expr.Bitcast e -> node("bitcast", e.type().toString(), e.operand());
            case Expr.Convert e -> node("convert", e.type().toString(), e.operand());
            case Expr.Unary e -> node("unary", e.op(), e.operand());
            case Expr.Select e -> node("select", e.condition(), e.ifTrue(), e.ifFalse());
            case Expr.VectorConstruct e -> node("vector", e.type().toString(), e.components());
            case Expr.VectorExtract e -> node("lane", e.index(), e.vector());
            case Expr.Composite e -> node("composite", e.type().toString(), e.parts());
            case Expr.Extract e -> node("extract", e.index(), e.composite());
            case Expr.Zero e -> node("zero", e.type().toString());
            case Expr.ReadElement e -> node("readElement", e.variable(), e.path());
            case Expr.Param e -> node("param", e.index(), e.type().toString());
            case Expr.Call e -> node("call", e.callee(), e.arguments());
            case Expr.PushConstantRead e -> node("push", e.block().toString(), e.member());
            case Expr.MatrixTimesVector e -> node("transform", e.matrix(), e.vector());
            case Expr.SampleTexture e -> node("sample", e.texture().toString(), e.uv(), e.lod());
            case Expr.MathCall e -> node("math", e.fn(), e.type().toString(), e.args());
        }
    }

    private void statement(Statement statement) {
        switch (statement) {
            case Statement.ReturnVoid ignored -> node("end");
            case Statement.Return s -> node("return", s.value());
            case Statement.Discard ignored -> node("discard");
            case Statement.StoreResult s -> node("result", s.value());
            case Statement.BufferStore s -> node("store", s.buffer().toString(), s.index(), s.value());
            case Statement.BuiltinWrite s -> node("write", s.builtin(), s.value());
            case Statement.InterfaceWrite s -> node("output", s.variable().toString(), s.value());
            case Statement.DeclareVar s -> node("declare", s.variable(), s.initializer());
            case Statement.Assign s -> node("assign", s.variable(), s.value());
            case Statement.AssignElement s -> node("assignElement", s.variable(), s.path(), s.value());
            case Statement.If s -> node("if", s.condition(), s.thenRegion(), s.elseRegion());
            case Statement.While s -> node("while", s.condition(), s.body());
            case Statement.AtomicUpdate s ->
                    node("atomic", s.previous(), s.op(), s.buffer().toString(), s.index(), s.value());
            case Statement.AtomicCompareExchange s ->
                    node("exchange", s.previous(), s.buffer().toString(), s.index(), s.expected(), s.desired());
            case Statement.SharedStore s -> node("sharedStore", s.array(), s.index(), s.value());
            case Statement.Barrier ignored -> node("barrier");
            case Statement.SharedAtomicUpdate s ->
                    node("sharedAtomic", s.previous(), s.op(), s.array(), s.index(), s.value());
            case Statement.SharedAtomicCompareExchange s ->
                    node("sharedExchange", s.previous(), s.array(), s.index(), s.expected(), s.desired());
            case Statement.SubgroupArithmetic s -> node("subgroup", s.result(), s.op(), s.scan(), s.value());
            case Statement.SubgroupShuffle s -> node("shuffle", s.result(), s.kind(), s.value(), s.lane());
            case Statement.SubgroupVote s -> node("vote", s.result(), s.kind(), s.value());
        }
    }
}
