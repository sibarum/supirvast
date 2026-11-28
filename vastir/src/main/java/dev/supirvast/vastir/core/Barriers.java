package dev.supirvast.vastir.core;

/**
 * Where a {@link Statement.Barrier} may stand, decided from the IR's structure.
 *
 * <p>Every invocation of a workgroup must reach the same barriers the same number of times. On the GPU a
 * barrier some invocations skip is undefined behaviour — typically a hang, sometimes a wrong answer. On the
 * CPU, which runs a workgroup phase by phase, it has no meaning at all: there is no phase boundary that only
 * some invocations cross. So a barrier may only sit in <em>uniform</em> control flow, which {@link Uniformity}
 * decides, conservatively, before either backend builds anything.
 *
 * <p>Conservative in the usual direction: a barrier this rejects may be one that would in fact have been
 * reached by everyone, and the fix is to compute the condition from uniform values. Nothing it accepts can
 * diverge, because {@code core} has no {@code break}, no {@code continue} and no {@code goto} — the structure
 * the lowering sees is the control flow that runs.
 *
 * <p>A subgroup operation ({@link Statement.SubgroupArithmetic}, {@link Statement.SubgroupShuffle},
 * {@link Statement.SubgroupVote}) is a barrier for all of this. It combines every lane's value, so every lane
 * must reach it: a lane that skipped it would leave a hole in a reduction and a shuffle reading from nowhere,
 * and on the CPU it is a phase boundary exactly as a barrier is. So it stands only where a barrier may, and a
 * kernel with one runs whole workgroups. Uniform over the workgroup is stronger than a subgroup needs, and
 * cheaper to prove than the difference is worth.
 */
public final class Barriers {

    private Barriers() {
    }

    /** Whether {@code statement} is itself a collective point: a barrier or a subgroup operation. */
    public static boolean isCollective(Statement statement) {
        return switch (statement) {
            case Statement.Barrier ignored -> true;
            case Statement.SubgroupArithmetic ignored -> true;
            case Statement.SubgroupShuffle ignored -> true;
            case Statement.SubgroupVote ignored -> true;
            default -> false;
        };
    }

    /** Whether {@code region} contains a barrier or subgroup operation, at any depth. */
    public static boolean contains(Region region) {
        for (Statement statement : region.statements()) {
            if (contains(statement)) {
                return true;
            }
        }
        return false;
    }

    /** Whether {@code statement} is a barrier or subgroup operation, or contains one. */
    public static boolean contains(Statement statement) {
        return switch (statement) {
            case Statement.If f -> contains(f.thenRegion()) || contains(f.elseRegion());
            case Statement.While w -> contains(w.body());
            default -> isCollective(statement);
        };
    }

    /**
     * Checks that every barrier and subgroup operation in {@code function} is in uniform control flow.
     *
     * @throws IllegalArgumentException naming the first that is not, in the order the text has them, and why
     */
    public static void check(Function function) {
        if (!contains(function.body())) {
            return;
        }
        Uniformity uniformity = Uniformity.of(function);
        Statement offender = firstOutsideUniformControl(function.body(), uniformity);
        if (offender == null) {
            return;
        }
        Uniformity.Control control = uniformity.control(offender);
        String what = offender instanceof Statement.Barrier ? "a barrier" : "a subgroup operation";
        String why = control.afterReturn()
                ? "it follows a return that only some invocations may take"
                : "it is under the condition " + control.condition() + ", which can differ between invocations of "
                        + "a workgroup";
        throw new IllegalArgumentException(what + " in '" + function.name() + "' is not in uniform control flow: "
                + why + ". Every invocation of a workgroup must reach the same barriers and subgroup operations, so "
                + "one can only be under conditions computed from uniform values (constants, the workgroup id, the "
                + "invocation count, the subgroup size, push constants, and variables assigned only from those)");
    }

    private static Statement firstOutsideUniformControl(Region region, Uniformity uniformity) {
        for (Statement statement : region.statements()) {
            Statement found = switch (statement) {
                case Statement.If f -> {
                    Statement inThen = firstOutsideUniformControl(f.thenRegion(), uniformity);
                    yield inThen != null ? inThen : firstOutsideUniformControl(f.elseRegion(), uniformity);
                }
                case Statement.While w -> firstOutsideUniformControl(w.body(), uniformity);
                default -> isCollective(statement) && !uniformity.uniformControl(statement) ? statement : null;
            };
            if (found != null) {
                return found;
            }
        }
        return null;
    }
}
