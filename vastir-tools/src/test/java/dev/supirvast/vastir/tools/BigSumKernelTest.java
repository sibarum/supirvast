package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.exact.BigExpr;
import dev.supirvast.vastir.exact.BigLowering;
import dev.supirvast.vastir.exact.BigType;
import dev.supirvast.vastir.exact.BigVar;
import dev.supirvast.vastir.exact.LimbLowering;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static dev.supirvast.vastir.build.Body.add;
import static dev.supirvast.vastir.build.Body.div;
import static dev.supirvast.vastir.build.Body.eq;
import static dev.supirvast.vastir.build.Body.i;
import static dev.supirvast.vastir.build.Body.lt;
import static dev.supirvast.vastir.build.Body.mod;
import static dev.supirvast.vastir.build.Body.mul;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Big integers summed over a subgroup, and from that over a batch: CPU == GPU == {@link BigInteger}. */
class BigSumKernelTest {

    private static final int SUBGROUP = KernelSpec.DEFAULT_SUBGROUP_SIZE;
    private static final Buffer OUT = new Buffer("out", 0);
    private static final Buffer FITTED = new Buffer("fitted", 1);
    private static final Buffer IN = new Buffer("in", 2);
    private static final Expr ID = new Expr.InvocationId();
    private static final Expr COUNT = new Expr.InvocationCount();

    /** Every lane gets its subgroup's sum, whatever the width does to the digits, for the lanes there are and for more. */
    @ParameterizedTest
    @CsvSource({"1,32", "20,32", "26,32", "27,32", "31,32", "32,32", "58,32", "59,32", "64,32", "200,32", "511,32",
            "1023,32", "64,33", "95,100", "200,4096", "15,65536", "16,65536", "255,65536"})
    void everyLaneGetsItsSubgroupsSum(int bits, int lanes) {
        BigType type = new BigType(bits);
        BigType[] wide = new BigType[1];
        List<BigInteger> numbers = new ArrayList<>();
        Random random = new Random(bits);
        BigInteger most = BigInteger.ONE.shiftLeft(bits).subtract(BigInteger.ONE);
        for (int group = 0; group < 12; group++) {
            for (int lane = 0; lane < SUBGROUP; lane++) {
                BigInteger any = new BigInteger(bits, random);
                numbers.add(switch (group) { // the most there can be, either way, and carries that run the whole width
                    case 0 -> most;
                    case 1 -> most.negate();
                    case 2 -> lane % 2 == 0 ? most : most.negate();
                    case 3 -> BigInteger.ONE.negate();
                    case 4 -> lane == 7 ? BigInteger.ONE.negate() : BigInteger.ZERO;
                    case 5 -> lane == 7 ? BigInteger.ONE : lane == 9 ? most : BigInteger.ZERO;
                    default -> random.nextBoolean() ? any : any.negate();
                });
            }
        }
        numbers.subList(numbers.size() - 5, numbers.size()).clear(); // a last subgroup not full
        int n = numbers.size();

        Function kernel = kernel((body, big) -> {
            BigVar total = big.sum(body, "total", held(body, big, type), lanes);
            wide[0] = total.type();
            body.when(lt(ID, COUNT), then -> big.store(then, OUT, ID, COUNT, total.type(), BigExpr.v(total)));
        });
        int[][] columns = {new int[n * wide[0].words()], new int[n], encode(numbers, type)};
        for (int[][] result : runEach(kernel, columns, n)) {
            for (int item = 0; item < n; item++) {
                int base = item / SUBGROUP * SUBGROUP;
                BigInteger expected = numbers.subList(base, Math.min(base + SUBGROUP, n)).stream()
                        .reduce(BigInteger.ZERO, BigInteger::add);
                assertEquals(expected, decode(result[0], wide[0], item, n), "item " + item);
                assertEquals(1, result[1][item], "fitted, item " + item);
            }
        }
    }

    /** One lane's number that does not fit spoils the sum for all its subgroup, and for no other. */
    @Test
    void aLaneThatDoesNotFitSpoilsItsSubgroupOnly() {
        BigType type = new BigType(100);
        int n = 4 * SUBGROUP;
        List<BigInteger> numbers = new ArrayList<>();
        for (int item = 0; item < n; item++) {
            numbers.add(BigInteger.ONE.shiftLeft(item == SUBGROUP + 5 || item == 3 * SUBGROUP ? 70 : 69));
        }
        for (boolean before : new boolean[] {false, true}) { // in the summed value itself, or ahead of it
            Function kernel = kernel((body, big) -> {
                BigExpr fit = BigExpr.fit(held(body, big, type), 70);
                big.sum(body, "total", before ? BigExpr.v(big.let(body, "x", fit)) : fit, SUBGROUP);
            });
            for (int[][] result : runEach(kernel, new int[][] {new int[n], new int[n], encode(numbers, type)}, n)) {
                for (int item = 0; item < n; item++) {
                    assertEquals(item / SUBGROUP % 2 == 0 ? 1 : 0, result[1][item], "item " + item);
                }
            }
        }
    }

    /** A sum told of fewer lanes than there are says that it is not right. */
    @Test
    void moreLanesThanStatedDoNotFit() {
        BigType type = new BigType(40);
        int n = SUBGROUP;
        Function kernel = kernel((body, big) -> big.sum(body, "total", held(body, big, type), SUBGROUP - 1));
        int[][] columns = {new int[n], new int[n], encode(java.util.Collections.nCopies(n, BigInteger.ONE), type)};
        for (int[][] result : runEach(kernel, columns, n)) {
            assertEquals(0, result[1][0]);
        }
        assertThrows(IllegalArgumentException.class, () -> kernel((body, big) ->
                big.sum(body, "total", BigExpr.constant(1), 0)));
        assertThrows(IllegalArgumentException.class, () -> kernel((body, big) ->
                big.sum(body, "total", BigExpr.constant(1), 65537)));
    }

    /**
     * A dot product over a batch: each subgroup's products to one subtotal, and those to fewer, until there is one. The
     * subtotals stay where they are made, at each subgroup's number, and the bound grows by what each pass can add.
     */
    @ParameterizedTest
    @CsvSource({"1,64", "32,64", "33,200", "5000,255"})
    void aDotProductIsSummedInPasses(int n, int bits) {
        BigType type = new BigType(bits);
        Random random = new Random(n);
        List<BigInteger> numbers = new ArrayList<>(); // the first factors, then the second
        for (int k = 0; k < 2 * n; k++) {
            BigInteger any = new BigInteger(bits, random);
            numbers.add(random.nextInt(3) > 0 ? any : any.negate());
        }
        BigInteger expected = BigInteger.ZERO;
        for (int k = 0; k < n; k++) {
            expected = expected.add(numbers.get(k).multiply(numbers.get(n + k)));
        }
        for (boolean gpu : new boolean[] {false, true}) {
            BigType[] wide = new BigType[1];
            Function products = kernel((body, big) -> {
                int words = type.words();
                BigVar term = big.let(body, "term", new BigType(2 * bits), BigExpr.constant(0));
                Expr stride = mul(COUNT, i(2));
                body.when(lt(ID, COUNT), then -> big.set(then, term, BigExpr.mul(
                        new BigExpr.Load(IN, ID, stride, type), new BigExpr.Load(IN, add(ID, COUNT), stride, type))));
                wide[0] = subtotal(body, big, BigExpr.v(term));
            });
            int left = n;
            int[] column = run(products, new int[][] {new int[n * wide[0].words()], new int[n], encode(numbers, type)}, n,
                    gpu)[0];
            while (left > 1) {
                BigType from = wide[0];
                int stride = left;
                int next = (left + SUBGROUP - 1) / SUBGROUP;
                Function again = kernel((body, big) -> wide[0] = subtotal(body, big, held(body, big, from)));
                // The subtotals are the first of each row: close the rows up for the next pass.
                int[] closed = new int[next * from.words()];
                for (int w = 0; w < from.words(); w++) {
                    System.arraycopy(column, w * stride, closed, w * next, next);
                }
                left = next;
                if (left > 1) {
                    column = run(again, new int[][] {new int[left * wide[0].words()], new int[left], closed}, left, gpu)[0];
                } else {
                    wide[0] = from;
                    column = closed;
                }
            }
            assertEquals(expected, decode(column, wide[0], 0, 1), gpu ? "GPU" : "CPU");
        }
    }

    /** The subgroup's sum, stored by its first lane at the subgroup's own number. */
    private static BigType subtotal(Body body, BigLowering big, BigExpr value) {
        BigVar total = big.sum(body, "total", value, SUBGROUP);
        body.when(eq(mod(ID, i(SUBGROUP)), i(0)), then -> then.when(lt(ID, COUNT), first ->
                big.store(first, OUT, div(ID, i(SUBGROUP)), COUNT, total.type(), BigExpr.v(total))));
        return total.type();
    }

    // --- kernels ---------------------------------------------------------------------------------------------------

    private interface Author {
        void write(Body body, BigLowering big);
    }

    /** A guarded kernel, which says of each item at its end whether all fitted. */
    private static Function kernel(Author author) {
        Body body = new Body();
        BigLowering big = new LimbLowering();
        big.guard(body);
        author.write(body, big);
        Expr fitted = big.fitted(body);
        body.when(lt(ID, COUNT), then -> then.store(FITTED, ID, new Expr.Select(fitted, i(1), i(0))));
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), body.finish());
    }

    /** The item's number, or 0 past the end of the batch. */
    private static BigExpr held(Body body, BigLowering big, BigType type) {
        BigVar x = big.let(body, "held", type, BigExpr.constant(0));
        body.when(lt(ID, COUNT), then -> big.set(then, x, new BigExpr.Load(IN, ID, COUNT, type)));
        return BigExpr.v(x);
    }

    private static List<int[][]> runEach(Function kernel, int[][] columns, int n) {
        return List.of(run(kernel, columns, n, false), run(kernel, columns, n, true));
    }

    /** On the CPU, or on the GPU where there is one. */
    private static int[][] run(Function kernel, int[][] columns, int n, boolean gpu) {
        int[][] data = {columns[0].clone(), columns[1].clone(), columns[2].clone()};
        if (gpu) {
            try (Accelerator accelerator = new Accelerator()) {
                KernelHandle handle = accelerator.register(new KernelSpec(kernel, List.of(KernelColumn.output("out", 0),
                        KernelColumn.output("fitted", 1), KernelColumn.input("in", 2)))).orElseThrow();
                if (handle.preferredBackend() == KernelHandle.Backend.GPU) {
                    return handle.run(data, n);
                }
                assertFalse(Boolean.getBoolean("supirvast.requireGpu"), "not run on a GPU, and one is required");
            }
        }
        new CoreToTruffle().lowerDispatch(kernel, List.of(OUT, FITTED, IN), KernelSpec.DEFAULT_WORKGROUP_SIZE, SUBGROUP)
                .dispatch(data, n);
        return data;
    }

    private static int[] encode(List<BigInteger> numbers, BigType type) {
        int[] column = new int[numbers.size() * type.words()];
        for (int item = 0; item < numbers.size(); item++) {
            int[] words = type.encode(numbers.get(item));
            for (int w = 0; w < words.length; w++) {
                column[w * numbers.size() + item] = words[w];
            }
        }
        return column;
    }

    private static BigInteger decode(int[] column, BigType type, int item, int n) {
        int[] words = new int[type.words()];
        for (int w = 0; w < words.length; w++) {
            words[w] = column[w * n + item];
        }
        return type.decode(words);
    }
}
