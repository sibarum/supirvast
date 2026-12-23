package dev.supirvast.vast;

import com.oracle.truffle.api.nodes.ControlFlowException;

/**
 * What a call to a {@link CoreToTruffle} target ends with when the code ran {@code Statement.Discard}: there is no
 * fragment on the CPU to throw away, so the caller hears of it and decides. It passes through every function called.
 */
public final class Discarded extends ControlFlowException {

    static final Discarded INSTANCE = new Discarded();

    private Discarded() {
    }
}
