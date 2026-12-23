package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel.Op;
import dev.supirvast.kernel.Kernel.UnaryOp;
import dev.supirvast.vastir.core.SourceSpan;

import java.util.List;

/** What was written, before anyone has asked what it means: the parser's output and the checker's input. */
final class Syntax {

    private Syntax() {
    }

    record File(List<Struct> structs, List<Constant> constants, List<Fn> functions, List<Test> tests) {
    }

    sealed interface TypeName {
        SourceSpan at();
    }

    record Named(String name, SourceSpan at) implements TypeName {
    }

    record ArrayOf(TypeName element, Expr length, SourceSpan at) implements TypeName {
    }

    record Field(String name, TypeName type, SourceSpan at) {
    }

    record Struct(String name, List<Field> fields, SourceSpan at) {
    }

    record Constant(String name, TypeName type, Expr value, SourceSpan at) {
    }

    /** {@code body} is null for an {@code extern} one. */
    record Fn(String name, List<Field> parameters, TypeName returns, List<Stmt> body, SourceSpan at) {
    }

    record Input(String name, Expr low, Expr high, SourceSpan at) {
    }

    record Test(String name, List<Input> inputs, Expr samples, List<Stmt> body, SourceSpan at) {
    }

    sealed interface Expr {
        SourceSpan at();
    }

    record IntegerLiteral(long value, SourceSpan at) implements Expr {
    }

    record FloatLiteral(double value, SourceSpan at) implements Expr {
    }

    record BoolLiteral(boolean value, SourceSpan at) implements Expr {
    }

    record Name(String name, SourceSpan at) implements Expr {
    }

    record Unary(UnaryOp op, Expr operand, SourceSpan at) implements Expr {
    }

    record Binary(Op op, Expr left, Expr right, SourceSpan at) implements Expr {
    }

    record Dot(Expr of, String member, SourceSpan at) implements Expr {
    }

    record Index(Expr of, Expr index, SourceSpan at) implements Expr {
    }

    /** {@code labels} holds a name or null for each argument: a struct is made with its members named. */
    record Call(String name, List<String> labels, List<Expr> arguments, SourceSpan at) implements Expr {
    }

    record ArrayLiteral(List<Expr> elements, SourceSpan at) implements Expr {
    }

    record ArrayFill(Expr value, Expr length, SourceSpan at) implements Expr {
    }

    record Choose(Expr condition, Expr yes, Expr no, SourceSpan at) implements Expr {
    }

    sealed interface Stmt {
        SourceSpan at();
    }

    record Declare(String name, boolean mutable, TypeName type, Expr value, SourceSpan at) implements Stmt {
    }

    record Assign(Expr place, Op op, Expr value, SourceSpan at) implements Stmt {
    }

    record If(Expr condition, List<Stmt> yes, List<Stmt> no, SourceSpan at) implements Stmt {
    }

    record While(Expr condition, List<Stmt> body, SourceSpan at) implements Stmt {
    }

    record For(String counter, Expr from, Expr to, List<Stmt> body, SourceSpan at) implements Stmt {
    }

    record Break(SourceSpan at) implements Stmt {
    }

    record Continue(SourceSpan at) implements Stmt {
    }

    record Return(Expr value, SourceSpan at) implements Stmt {
    }

    record Discard(SourceSpan at) implements Stmt {
    }

    record Assert(Expr condition, SourceSpan at) implements Stmt {
    }

    record Agree(Expr value, Expr within, SourceSpan at) implements Stmt {
    }
}
