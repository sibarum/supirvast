package dev.supirvast.vastir.core;

import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.List;

import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.v;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Spans on {@link Region}: carried alongside the statements, and never part of what a region means. */
class SpanTest {

    private static final SourceFile FILE = new SourceFile("k.vast", "a\nb\nc\n");
    private static final Buffer OUT = new Buffer("out", 0, Type.int32());

    @Test
    void equalityLeavesSpansOut() {
        Statement store = new Statement.BufferStore(OUT, i(0), i(1));
        Region spanned = new Region(List.of(store), List.of(FILE.span(1, 1, 1, 2)));
        Region elsewhere = new Region(List.of(store), List.of(FILE.span(3, 1, 3, 2)));
        Region bare = Region.of(store);

        assertEquals(spanned, elsewhere);
        assertEquals(spanned, bare);
        assertEquals(spanned.hashCode(), bare.hashCode());
        assertNotEquals(spanned, Region.of(new Statement.BufferStore(OUT, i(0), i(2))));
    }

    @Test
    void aRegionHasOneSpanPerStatementAndNoneByDefault() {
        Region bare = Region.of(new Statement.ReturnVoid());
        assertNull(bare.span(0));
        assertThrows(IllegalArgumentException.class,
                () -> new Region(List.of(new Statement.ReturnVoid()), List.of()));
        Region partly = new Region(List.of(new Statement.ReturnVoid(), new Statement.ReturnVoid()),
                Arrays.asList(null, FILE.span(2, 1, 2, 2)));
        assertNull(partly.span(0));
        assertEquals(2, partly.span(1).line());
    }

    @Test
    void aSpanEndsNoEarlierThanItStarts() {
        assertThrows(IllegalArgumentException.class, () -> FILE.span(2, 3, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> FILE.span(0, 1, 1, 1));
        assertEquals("k.vast:2:3", FILE.span(2, 3, 2, 3).toString());
    }

    @Test
    void bodyGivesEachStatementTheSpanInForceAndBranchesInheritIt() {
        SourceSpan first = FILE.span(1, 1, 1, 2);
        SourceSpan second = FILE.span(2, 1, 2, 2);
        Body b = new Body();
        LocalVar x = b.at(first).let("x", i(1));
        b.at(second).when(Body.lt(v(x), i(2)), t -> t.store(OUT, i(0), v(x)));
        b.at(null).store(OUT, i(1), v(x));
        Region region = b.region();

        assertSame(first, region.span(0));
        assertSame(second, region.span(1));
        assertNull(region.span(2));
        Statement.If branch = (Statement.If) region.statements().get(1);
        assertSame(second, branch.thenRegion().span(0));
    }
}
