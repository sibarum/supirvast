package dev.supirvast.vast;

import com.oracle.truffle.api.CallTarget;
import com.oracle.truffle.api.RootCallTarget;
import com.oracle.truffle.api.nodes.Node;
import com.oracle.truffle.api.source.SourceSection;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Executes core functions on the CPU via the generated Truffle AST and checks the computed results. */
class CoreToTruffleTest {

    private static final Type.Int I32 = Type.int32();

    private static Object run(Function function) {
        CallTarget target = new CoreToTruffle().lower(function);
        return target.call();
    }

    private static Function returning(String name, Expr value) {
        return new Function(name, new Type.FunctionType(value.type(), List.of()),
                Region.of(new Statement.Return(value)));
    }

    private static Expr i(long value) {
        return new Expr.ConstInt(I32, value);
    }

    /** Each statement node says where its statement was written; one with no span says nothing. */
    @Test
    void statementNodesCarryTheirSpansAsSourceSections() {
        String text = "x = 0\nif 3 < 5 {\n  x = 10\n}\nreturn x\n";
        SourceFile file = new SourceFile("branch.vast", text);
        LocalVar x = new LocalVar("x", I32);
        Function f = new Function("branch", new Type.FunctionType(I32, List.of()), new Region(List.of(
                new Statement.DeclareVar(x, i(0)),
                new Statement.If(new Expr.Binary(BinaryOp.LESS_THAN, i(3), i(5)),
                        new Region(List.of(new Statement.Assign(x, i(10))), List.of(file.span(3, 3, 3, 9))),
                        Region.of()),
                new Statement.Return(new Expr.Read(x))),
                Arrays.asList(file.span(1, 1, 1, 6), file.span(2, 1, 4, 2), null)));
        RootCallTarget target = (RootCallTarget) new CoreToTruffle().lower(f);

        List<String> sections = new ArrayList<>();
        List<Node> unspanned = new ArrayList<>();
        target.getRootNode().accept(node -> {
            if (isStatement(node)) {
                SourceSection section = node.getSourceSection();
                if (section == null) {
                    unspanned.add(node);
                } else {
                    assertEquals("branch.vast", section.getSource().getName());
                    sections.add(section.getStartLine() + ":" + section.getStartColumn() + " "
                            + section.getCharacters());
                }
            }
            return true;
        });
        assertEquals(List.of("1:1 x = 0", "2:1 if 3 < 5 {\n  x = 10\n}", "3:3 x = 10"), sections);
        assertEquals(1, unspanned.size(), "the return, which has no span");
        assertEquals(10, target.call());
    }

    /** Statement nodes are the ones a region lowers to; expression nodes hang under them. */
    private static boolean isStatement(Node node) {
        for (Class<?> c = node.getClass(); c != null; c = c.getSuperclass()) {
            if (c.getSimpleName().equals("StatementNode")) {
                return true;
            }
        }
        return false;
    }

    @Test
    void evaluatesArithmeticExpressions() {
        // (2 + 3) * 4
        Expr expr = new Expr.Binary(BinaryOp.MUL, new Expr.Binary(BinaryOp.ADD, i(2), i(3)), i(4));
        assertEquals(20, run(returning("arith", expr)));
    }

    @Test
    void selectsBranchAtRuntime() {
        // int x; if (3 < 5) x = 10; else x = 20; return x;
        LocalVar x = new LocalVar("x", I32);
        Function f = new Function("branch", new Type.FunctionType(I32, List.of()), Region.of(
                new Statement.DeclareVar(x, i(0)),
                new Statement.If(new Expr.Binary(BinaryOp.LESS_THAN, i(3), i(5)),
                        Region.of(new Statement.Assign(x, i(10))),
                        Region.of(new Statement.Assign(x, i(20)))),
                new Statement.Return(new Expr.Read(x))));
        assertEquals(10, run(f));
    }

    @Test
    void callsAnotherFunction() {
        // int add(int x, int y) { return x + y; }   int compute() { return add(20, 25); }  ==> 45
        Function add = new Function("add", new Type.FunctionType(I32, List.of(I32, I32)),
                Region.of(new Statement.Return(
                        new Expr.Binary(BinaryOp.ADD, new Expr.Param(0, I32), new Expr.Param(1, I32)))));
        Function compute = new Function("compute", new Type.FunctionType(I32, List.of()),
                Region.of(new Statement.Return(new Expr.Call(add, List.of(i(20), i(25))))));
        assertEquals(45, new CoreToTruffle().lowerModule(List.of(add, compute), compute).call());
    }

    /** A kernel's functions reach its buffers however deep the call, whatever their own parameters are. */
    @Test
    void functionsAKernelCallsReadAndWriteItsBuffers() {
        Buffer in = new Buffer("in", 0);
        Buffer out = new Buffer("out", 1);
        // int at(int k) { return in[k]; }
        Expr k = new Expr.Param(0, I32);
        Function at = new Function("at", new Type.FunctionType(I32, List.of(I32)),
                Region.of(new Statement.Return(new Expr.BufferLoad(in, k))));
        // int put(int k, int scale, int plus) { out[k] = at(k) * scale + plus; return at(k); }
        Function put = new Function("put", new Type.FunctionType(I32, List.of(I32, I32, I32)), Region.of(
                new Statement.BufferStore(out, k, new Expr.Binary(BinaryOp.ADD,
                        new Expr.Binary(BinaryOp.MUL, new Expr.Call(at, List.of(k)), new Expr.Param(1, I32)),
                        new Expr.Param(2, I32))),
                new Statement.Return(new Expr.Call(at, List.of(k)))));
        // void main() { out[gid + 3] = put(gid, 10, 7); }
        Expr gid = new Expr.InvocationId();
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), Region.of(
                new Statement.BufferStore(out, new Expr.Binary(BinaryOp.ADD, gid, i(3)),
                        new Expr.Call(put, List.of(gid, i(10), i(7)))),
                new Statement.ReturnVoid()));

        CallTarget kernel = new CoreToTruffle().lowerKernel(main, List.of(put, at), List.of(in, out));
        int[][] buffers = {{4, 5, 6}, new int[6]};
        for (int n = 0; n < 3; n++) {
            kernel.call(n, buffers);
        }
        assertArrayEquals(new int[]{47, 57, 67, 4, 5, 6}, buffers[1]);
    }

    /** Frame argument 0 is a called function's first parameter, not the invocation: refused, not misread. */
    @Test
    void aCalledFunctionDoesNotSeeTheInvocationId() {
        Function own = returning("own", new Expr.InvocationId());
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()),
                Region.of(new Statement.ReturnVoid()));
        assertThrows(UnsupportedOperationException.class,
                () -> new CoreToTruffle().lowerKernel(main, List.of(own), List.of(new Buffer("b", 0))));
    }

    @Test
    void runsLoopToComputeSum() {
        // int acc=0, i=0; while (i < 10) { acc = acc + i; i = i + 1; } return acc;  ==> 45
        LocalVar acc = new LocalVar("acc", I32);
        LocalVar i = new LocalVar("i", I32);
        Region loop = Region.of(
                new Statement.Assign(acc, new Expr.Binary(BinaryOp.ADD, new Expr.Read(acc), new Expr.Read(i))),
                new Statement.Assign(i, new Expr.Binary(BinaryOp.ADD, new Expr.Read(i), i(1))));
        Function f = new Function("sum", new Type.FunctionType(I32, List.of()), Region.of(
                new Statement.DeclareVar(acc, i(0)),
                new Statement.DeclareVar(i, i(0)),
                new Statement.While(new Expr.Binary(BinaryOp.LESS_THAN, new Expr.Read(i), i(10)), loop),
                new Statement.Return(new Expr.Read(acc))));
        assertEquals(45, run(f));
    }
}
