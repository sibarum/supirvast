package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vast.CpuKernel;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigLowering;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.LimbLowering;
import dev.supirvast.vastir.type.Type;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.stream.IntStream;

/**
 * A kernel over big integers that finds its own width. It is written once, for a width it is told, and lowered at
 * several: a batch runs at the narrowest, the items that did not fit run again at the next, and so on, so most items
 * pay for no more width than they need and every answer is exact.
 *
 * <pre>{@code
 * TieredKernel square = new TieredKernel(accelerator, 1, 0, 1,
 *         t -> t.output(0, mul(t.input(0), t.input(0))), List.of(128, 256, 512), 2048);
 * BigInteger[] answers = square.run(new BigInteger[][] {{x}, {y}, {z}}).outputs(0);
 * }</pre>
 *
 * <p>The tiers are registered with the {@link Accelerator}, so they run on the GPU if there is one. An item that
 * outgrows the last of them runs on the CPU, the same kernel lowered at twice the width, then twice that, up to a
 * ceiling. Those are lowered when first needed and kept.
 *
 * <p>Running again is safe because a kernel here only reads its inputs and writes its own item's outputs, and an item's
 * outputs are taken only from a run in which everything it computed fitted.
 *
 * <p>Threads are as the accelerator's: make one on any thread, run and close it on the owning one.
 */
public final class TieredKernel implements AutoCloseable {

    /** Writes the kernel at one width; called once for each. */
    @FunctionalInterface
    public interface Author {
        void write(Tier tier);
    }

    /** How many items ran at a width, and where. */
    public record Attempt(int bits, int items, KernelHandle.Backend backend) {}

    /**
     * @param values   each item's outputs; null for an item that did not fit the ceiling
     * @param bits     the width that gave each item's outputs; 0 for an item that did not fit the ceiling
     * @param attempts every width run, narrowest first: what to choose the tiers by
     */
    public record Result(BigInteger[][] values, int[] bits, List<Attempt> attempts) {

        /** Output {@code k} of every item. */
        public BigInteger[] outputs(int k) {
            return Arrays.stream(values).map(item -> item == null ? null : item[k]).toArray(BigInteger[]::new);
        }

        /** Whether every item has an answer. */
        public boolean complete() {
            return Arrays.stream(bits).allMatch(b -> b > 0);
        }
    }

    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer KEPT = new Buffer("kept", 1);
    private static final Buffer IN = new Buffer("in", 2);
    private static final Buffer WORDS = new Buffer("words", 3);

    private final Accelerator accelerator;
    private final int inputs;
    private final int words;
    private final int outputs;
    private final Author author;
    private final int ceiling;
    private final TreeMap<Integer, KernelHandle> tiers = new TreeMap<>();
    private final Map<Integer, CpuKernel> beyond = new TreeMap<>();

    /**
     * @param inputs  how many big integers each item reads, at least one
     * @param words   how many i32s each item reads beside them: a count, a shift
     * @param outputs how many big integers each item writes, at least one
     * @param tiers   the widths in bits to lower now, for the GPU if there is one
     * @param ceiling the widest to try on the CPU for what outgrows them; their widest, for none
     * @throws IllegalStateException if a tier cannot be lowered
     */
    public TieredKernel(Accelerator accelerator, int inputs, int words, int outputs, Author author,
                        List<Integer> tiers, int ceiling) {
        if (inputs < 1 || words < 0 || outputs < 1 || tiers.isEmpty()) {
            throw new IllegalArgumentException("a tiered kernel needs an input, an output and a tier");
        }
        if (tiers.stream().anyMatch(bits -> bits < 1 || bits > ceiling)) {
            throw new IllegalArgumentException("tiers " + tiers + " are not within 1.." + ceiling);
        }
        this.accelerator = accelerator;
        this.inputs = inputs;
        this.words = words;
        this.outputs = outputs;
        this.author = author;
        this.ceiling = ceiling;
        try {
            for (int bits : tiers) {
                this.tiers.put(bits, accelerator.register(new KernelSpec(kernel(bits), columns())).orElseThrow());
            }
        } catch (RuntimeException e) {
            close();
            throw e;
        }
    }

    /** Runs every item; {@code in[item]} is its big integers, for a kernel that reads no words. */
    public Result run(BigInteger[][] in) {
        return run(in, new int[in.length][0]);
    }

    /** Runs every item; {@code in[item]} is its big integers and {@code ints[item]} its words. */
    public Result run(BigInteger[][] in, int[][] ints) {
        if (in.length != ints.length) {
            throw new IllegalArgumentException(in.length + " items of big integers, " + ints.length + " of words");
        }
        for (int item = 0; item < in.length; item++) {
            if (in[item].length != inputs || ints[item].length != words) {
                throw new IllegalArgumentException("item " + item + " has " + in[item].length + " big integers and "
                        + ints[item].length + " words, not " + inputs + " and " + words);
            }
        }
        Result result = new Result(new BigInteger[in.length][], new int[in.length], new ArrayList<>());
        for (Map.Entry<Integer, KernelHandle> tier : tiers.entrySet()) {
            KernelHandle handle = tier.getValue();
            attempt(tier.getKey(), handle.preferredBackend(), handle::run, in, ints, result);
        }
        int bits = tiers.lastKey();
        while (bits < ceiling && !result.complete()) {
            bits = (int) Math.min(2L * bits, ceiling);
            int width = bits;
            attempt(width, KernelHandle.Backend.CPU, (columns, n) -> {
                beyond.computeIfAbsent(width, this::lowerForCpu).dispatch(columns, n);
                return columns;
            }, in, ints, result);
        }
        return new Result(result.values(), result.bits(), List.copyOf(result.attempts()));
    }

    /** Releases the tiers' pipelines. The accelerator stays open. */
    @Override
    public void close() {
        tiers.values().forEach(KernelHandle::close);
    }

    private interface Runner {
        int[][] run(int[][] columns, int n);
    }

    /** Runs what has no answer yet, and whose inputs are within the width, at that width. */
    private void attempt(int bits, KernelHandle.Backend backend, Runner runner, BigInteger[][] in, int[][] ints,
                         Result result) {
        BigType type = new BigType(bits);
        int[] items = IntStream.range(0, in.length)
                .filter(item -> result.bits()[item] == 0 && Arrays.stream(in[item]).allMatch(type::holds)).toArray();
        int n = items.length;
        if (n == 0) {
            return;
        }
        // Each word of each number together for all the items, as Tier's loads and stores have them.
        // Converted on every core: on one it costs several times what the run does.
        int size = type.words();
        List<int[]> columns = new ArrayList<>(List.of(new int[Math.multiplyExact(n, outputs * size)], new int[n],
                new int[Math.multiplyExact(n, inputs * size)]));
        IntStream.range(0, n).parallel().forEach(i -> {
            for (int k = 0; k < inputs; k++) {
                scatter(type.encode(in[items[i]][k]), columns.get(2), k * size, i, n);
            }
        });
        if (words > 0) {
            int[] column = new int[n * words];
            IntStream.range(0, n).parallel().forEach(i -> {
                scatter(ints[items[i]], column, 0, i, n);
            });
            columns.add(column);
        }
        int[][] done = runner.run(columns.toArray(int[][]::new), n);
        result.attempts().add(new Attempt(bits, n, backend));
        IntStream.range(0, n).parallel().forEach(i -> {
            if (done[1][i] == 0) {
                return;
            }
            BigInteger[] values = new BigInteger[outputs];
            for (int k = 0; k < outputs; k++) {
                int[] number = new int[size];
                for (int w = 0; w < size; w++) {
                    number[w] = done[0][(k * size + w) * n + i];
                }
                values[k] = type.decode(number);
            }
            result.values()[items[i]] = values;
            result.bits()[items[i]] = bits;
        });
    }

    private static void scatter(int[] from, int[] to, int row, int item, int n) {
        for (int w = 0; w < from.length; w++) {
            to[(row + w) * n + item] = from[w];
        }
    }

    private Function kernel(int bits) {
        Tier tier = new Tier(bits);
        author.write(tier);
        return tier.finish();
    }

    private List<KernelColumn> columns() {
        List<KernelColumn> columns = new ArrayList<>(List.of(KernelColumn.output(OUT.name(), OUT.binding()),
                KernelColumn.output(KEPT.name(), KEPT.binding()), KernelColumn.input(IN.name(), IN.binding())));
        if (words > 0) {
            columns.add(KernelColumn.input(WORDS.name(), WORDS.binding()));
        }
        return columns;
    }

    private CpuKernel lowerForCpu(int bits) {
        List<Buffer> buffers = words > 0 ? List.of(OUT, KEPT, IN, WORDS) : List.of(OUT, KEPT, IN);
        return new CoreToTruffle().lowerDispatch(kernel(bits), buffers, KernelSpec.DEFAULT_WORKGROUP_SIZE,
                KernelSpec.DEFAULT_SUBGROUP_SIZE);
    }

    /** The kernel being written at one width: its item's inputs, where its outputs go, and the width. */
    public final class Tier {

        private final int bits;
        private final Body body = new Body();
        private final BigLowering big = new LimbLowering();
        private final BigExpr[] in = new BigExpr[inputs];
        private final boolean[] written = new boolean[outputs];

        private Tier(int bits) {
            this.bits = bits;
            big.guard(body);
            for (int k = 0; k < inputs; k++) {
                BigType type = new BigType(bits);
                in[k] = BigExpr.v(big.let(body, "in" + k, new BigExpr.Load(IN, row(k * type.words()),
                        new Expr.InvocationCount(), type)));
            }
        }

        /** The width: what a number kept in a loop is held to, by {@link #fit}. */
        public int bits() {
            return bits;
        }

        public Body body() {
            return body;
        }

        public BigLowering big() {
            return big;
        }

        /** The item's big integer {@code k}, of this width. */
        public BigExpr input(int k) {
            return in[k];
        }

        /** The item's word {@code k}. */
        public Expr word(int k) {
            if (k < 0 || k >= words) {
                throw new IndexOutOfBoundsException("word " + k + " of " + words);
            }
            return new Expr.BufferLoad(WORDS, row(k));
        }

        /** {@code value} held to this width. If it is wider the item runs again at the next. */
        public BigExpr fit(BigExpr value) {
            return BigExpr.fit(value, bits);
        }

        /**
         * Whether everything so far has fitted. A loop that a comparison of big integers ends must end on this too:
         * an item that did not fit is to run again, and until then its numbers may be anything.
         */
        public Expr fitted(Body at) {
            return big.fitted(at);
        }

        /** Writes the item's output {@code k}, held to this width. At the top level of the kernel, once each. */
        public void output(int k, BigExpr value) {
            if (written[k]) {
                throw new IllegalStateException("output " + k + " is already written");
            }
            written[k] = true;
            BigType type = new BigType(bits);
            BigExpr held = value.type().bits() > bits ? fit(value) : value;
            big.store(body, OUT, row(k * type.words()), new Expr.InvocationCount(), type, held);
        }

        private Function finish() {
            for (int k = 0; k < outputs; k++) {
                if (!written[k]) {
                    throw new IllegalStateException("output " + k + " is never written");
                }
            }
            body.store(KEPT, new Expr.InvocationId(),
                    new Expr.Select(big.fitted(body), Body.i(1), Body.i(0)));
            return new Function("main", new Type.FunctionType(Type.VOID, List.of()), body.finish());
        }

        private static Expr row(int row) {
            Expr item = new Expr.InvocationId();
            return row == 0 ? item : Body.add(item, Body.mul(new Expr.InvocationCount(), Body.i(row)));
        }
    }
}
