package dev.supirvast.lang;

import dev.supirvast.kernel.Kernel;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.type.Type;

/**
 * What is already settled about scalars, worked out now: in {@code f32} and in 32-bit integers, as it would be at run
 * time. What it cannot settle, or what would come to no number, it leaves as it is.
 */
final class Fold {

    private Fold() {
    }

    static Kernel.Expr unary(Kernel.Unary e) {
        if (!(e.operand() instanceof Kernel.Const c)) {
            return e;
        }
        return switch (e.op()) {
            case NEGATE -> c.value() instanceof Long n
                    // One written out is not an i32 yet, and -2147483648 is one only with its minus.
                    ? new Kernel.Const(c.type().equals(Checker.LOOSE) ? -n : (long) -(int) (long) n, c.type(), e.at())
                    : number(-(float) (double) (Double) c.value(), e.at(), e);
            case NOT -> new Kernel.Const(!(Boolean) c.value(), Type.BOOL, e.at());
            case COMPLEMENT -> integer(~(int) (long) (Long) c.value(), c.type(), e.at());
        };
    }

    static Kernel.Expr binary(Kernel.Binary e) {
        if (!(e.left() instanceof Kernel.Const l) || !(e.right() instanceof Kernel.Const r)) {
            return e;
        }
        SourceSpan at = e.at();
        if (l.value() instanceof Boolean a && r.value() instanceof Boolean b) {
            return switch (e.op()) {
                case AND -> new Kernel.Const(a && b, Type.BOOL, at);
                case OR -> new Kernel.Const(a || b, Type.BOOL, at);
                case EQUAL -> new Kernel.Const(a.equals(b), Type.BOOL, at);
                case NOT_EQUAL -> new Kernel.Const(!a.equals(b), Type.BOOL, at);
                default -> e;
            };
        }
        if (l.value() instanceof Double x && r.value() instanceof Double y) {
            float a = (float) (double) x;
            float b = (float) (double) y;
            return switch (e.op()) {
                case ADD -> number(a + b, at, e);
                case SUB -> number(a - b, at, e);
                case MUL -> number(a * b, at, e);
                case DIV -> number(a / b, at, e);
                case MOD -> number(a % b, at, e);
                default -> compared(e, Float.compare(a, b), a == b);
            };
        }
        int a = (int) (long) (Long) l.value();
        int b = (int) (long) (Long) r.value();
        boolean signed = ((Type.Int) l.type()).signed();
        return switch (e.op()) {
            case ADD -> integer(a + b, l.type(), at);
            case SUB -> integer(a - b, l.type(), at);
            case MUL -> integer(a * b, l.type(), at);
            case DIV -> b == 0 ? e : integer(signed ? a / b : Integer.divideUnsigned(a, b), l.type(), at);
            case MOD -> b == 0 ? e : integer(signed ? a % b : Integer.remainderUnsigned(a, b), l.type(), at);
            case BIT_AND -> integer(a & b, l.type(), at);
            case BIT_OR -> integer(a | b, l.type(), at);
            case BIT_XOR -> integer(a ^ b, l.type(), at);
            case SHIFT_LEFT -> integer(a << b, l.type(), at);
            case SHIFT_RIGHT -> integer(signed ? a >> b : a >>> b, l.type(), at);
            default -> compared(e, signed ? Integer.compare(a, b) : Integer.compareUnsigned(a, b), a == b);
        };
    }

    private static Kernel.Expr compared(Kernel.Binary e, int order, boolean equal) {
        boolean result = switch (e.op()) {
            case LESS -> order < 0 && !equal;
            case LESS_EQUAL -> order < 0 || equal;
            case GREATER -> order > 0 && !equal;
            case GREATER_EQUAL -> order > 0 || equal;
            case EQUAL -> equal;
            case NOT_EQUAL -> !equal;
            default -> throw new IllegalStateException(e.op().toString());
        };
        return new Kernel.Const(result, Type.BOOL, e.at());
    }

    static Kernel.Expr cast(Kernel.Cast e) {
        if (!(e.value() instanceof Kernel.Const c)) {
            return e;
        }
        if (c.value() instanceof Boolean b) {
            return e.type().equals(Checker.F32) ? new Kernel.Const(b ? 1.0 : 0.0, Checker.F32, e.at())
                    : new Kernel.Const(b ? 1L : 0L, e.type(), e.at());
        }
        if (c.value() instanceof Long n) {
            return e.type().equals(Checker.F32) ? number((float) (long) n, e.at(), e)
                    : integer((int) (long) n, e.type(), e.at());
        }
        double d = (Double) c.value();
        double least = e.type().equals(Checker.U32) ? 0 : Integer.MIN_VALUE;
        double most = e.type().equals(Checker.U32) ? 4294967295.0 : Integer.MAX_VALUE;
        return d >= least && d <= most ? integer((int) (long) d, e.type(), e.at()) : e;
    }

    static Kernel.Expr math(Kernel.Math e) {
        double[] v = new double[e.arguments().size()];
        for (int k = 0; k < v.length; k++) {
            if (!(e.arguments().get(k) instanceof Kernel.Const c && c.value() instanceof Double d)) {
                return e;
            }
            v[k] = (float) (double) d;
        }
        Double result = switch (e.fn()) {
            case ABS -> Math.abs(v[0]);
            case SQRT -> Math.sqrt(v[0]);
            case FLOOR -> Math.floor(v[0]);
            case CEIL -> Math.ceil(v[0]);
            case SIN -> Math.sin(v[0]);
            case COS -> Math.cos(v[0]);
            case TAN -> Math.tan(v[0]);
            case ACOS -> Math.acos(v[0]);
            case ASIN -> Math.asin(v[0]);
            case EXP -> Math.exp(v[0]);
            case LOG -> Math.log(v[0]);
            case EXP2 -> Math.pow(2, v[0]);
            case LOG2 -> Math.log(v[0]) / Math.log(2);
            case RADIANS -> Math.toRadians(v[0]);
            case DEGREES -> Math.toDegrees(v[0]);
            case MIN -> Math.min(v[0], v[1]);
            case MAX -> Math.max(v[0], v[1]);
            case POW -> Math.pow(v[0], v[1]);
            default -> null;
        };
        return result == null ? e : number((float) (double) result, e.at(), e);
    }

    private static Kernel.Expr number(float value, SourceSpan at, Kernel.Expr otherwise) {
        return Float.isFinite(value) ? new Kernel.Const((double) value, Checker.F32, at) : otherwise;
    }

    private static Kernel.Const integer(int value, Type type, SourceSpan at) {
        return new Kernel.Const(((Type.Int) type).signed() ? (long) value : value & 0xFFFFFFFFL, type, at);
    }
}
