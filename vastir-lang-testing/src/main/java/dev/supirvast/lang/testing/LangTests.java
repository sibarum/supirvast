package dev.supirvast.lang.testing;

import com.oracle.truffle.api.CallTarget;
import dev.supirvast.kernel.Kernel;
import dev.supirvast.kernel.Legalize;
import dev.supirvast.lang.LangException;
import dev.supirvast.lang.Unit;
import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vastir.build.Body;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.tools.NativeTools;
import dev.supirvast.vastir.tools.VulkanCompute;
import dev.supirvast.vastir.type.Type;
import org.junit.jupiter.api.DynamicTest;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

/**
 * Runs the {@code test} blocks of a file, each on the CPU through vast and, where there is a device, on the GPU as SPIR-V
 * that spirv-val has passed: every {@code assert} holds on both, and what each {@code agree} names is as near on the two
 * as it says. In a JUnit test class:
 *
 * <pre>{@code
 * @TestFactory
 * Stream<DynamicTest> brdf() {
 *     return LangTests.of(Lang.load(Brdf.class, "brdf.svl"));
 * }
 * }</pre>
 *
 * <p>The samples of a test are drawn from its name, so a run repeats and a failure can be run again.
 */
public final class LangTests {

    private static final Type.Float F32 = Type.float32();
    private static final Buffer OUT = new Buffer("out", 0, F32);
    private static final Buffer INPUTS = new Buffer("inputs", 1, F32);

    /** Whether there is a device: without one, the CPU alone has been tested, and each test says so. */
    public static final boolean GPU = new VulkanCompute().isAvailable();

    private LangTests() {
    }

    /** A JUnit test for each test in {@code unit}'s file. */
    public static Stream<DynamicTest> of(Unit unit) {
        return unit.tests().stream().map(t -> DynamicTest.dynamicTest(t.test().name(), () -> run(t)));
    }

    /**
     * Runs one.
     *
     * @throws AssertionError saying where it failed, on which backend, with what inputs
     */
    public static void run(Unit.TestCase test) {
        List<Kernel.Input> inputs = test.test().inputs();
        int samples = test.test().samples();
        int width = inputs.stream().mapToInt(in -> in.low().size()).sum();
        int[] words = draw(test.test(), Math.max(1, width));

        Function code = test.code().function();
        int slots = ((Type.Array) code.signature().returnType()).length();
        List<Function> functions = new ArrayList<>(test.functions());
        functions.add(code);
        Function main = main(code, inputs, width, slots);

        CallTarget cpu = new CoreToTruffle().lowerKernel(main, functions, List.of(OUT, INPUTS));
        int[][] buffers = {new int[samples * slots], words};
        for (int k = 0; k < samples; k++) {
            cpu.call(k, buffers);
        }
        float[] onCpu = floats(buffers[0]);
        claims(test, "the CPU", onCpu, slots, words, width);

        CoreModule module = new CoreModule();
        functions.forEach(module::addFunction);
        byte[] spirv = new CoreToSpirv().lower(module.addEntryPoint(EntryPoint.compute(main, 1, 1, 1))).toByteArray();
        NativeTools tools = new NativeTools();
        if (tools.isAvailable()) {
            NativeTools.ValidationResult valid = tools.validate(spirv);
            if (!valid.valid()) {
                throw new AssertionError(test.test().at() + ": spirv-val refused this test\n" + valid.output());
            }
        }
        if (!GPU) {
            System.out.printf("[%s] \"%s\": CPU only, there is no device%n", test.test().at().file(),
                    test.test().name());
            return;
        }
        int[][] fresh = {new int[samples * slots], words};
        float[] onGpu = floats(new VulkanCompute().executeKernel(spirv, "main", fresh, samples)[0]);
        claims(test, "the GPU", onGpu, slots, words, width);
        agreements(test, onCpu, onGpu, slots, words, width);
    }

    /** {@code out[i] = test(inputs[i])}, number by number. */
    private static Function main(Function code, List<Kernel.Input> inputs, int width, int slots) {
        Body b = new Body();
        List<Expr> arguments = new ArrayList<>();
        int at = 0;
        for (Kernel.Input in : inputs) {
            Type type = in.variable().type();
            List<Expr> lanes = new ArrayList<>();
            for (int k = 0; k < in.low().size(); k++) {
                Expr word = Body.load(INPUTS, Body.add(Body.mul(new Expr.InvocationId(), Body.i(width)),
                        Body.i(at++)));
                lanes.add(type instanceof Type.Int ? new Expr.Bitcast(word, type) : word);
            }
            arguments.add(type instanceof Type.Vector v ? new Expr.VectorConstruct(v, lanes) : lanes.getFirst());
        }
        LocalVar result = b.let("result", new Expr.Call(code, arguments));
        for (int k = 0; k < slots; k++) {
            b.store(OUT, Body.add(Body.mul(new Expr.InvocationId(), Body.i(slots)), Body.i(k)),
                    Body.element(result, Body.i(k)));
        }
        List<Statement> body = new ArrayList<>(b.region().statements());
        body.add(new Statement.ReturnVoid());
        return new Function("main", new Type.FunctionType(Type.VOID, List.of()), new Region(body));
    }

    /** The inputs of every sample, as the bits of 32-bit words. */
    private static int[] draw(Kernel.Test test, int width) {
        Random random = new Random(test.name().hashCode());
        int[] words = new int[test.samples() * width];
        int at = 0;
        for (int s = 0; s < test.samples(); s++) {
            for (Kernel.Input in : test.inputs()) {
                boolean whole = in.variable().type() instanceof Type.Int;
                for (int k = 0; k < in.low().size(); k++) {
                    double low = in.low().get(k);
                    double high = in.high().get(k);
                    double x = low + random.nextDouble() * (high - low);
                    if (whole) {
                        words[at++] = (int) (long) Math.floor(x);
                    } else {
                        float f = (float) x;
                        words[at++] = Float.floatToRawIntBits(f < high ? f : Math.nextDown((float) high));
                    }
                }
            }
        }
        return words;
    }

    private static void claims(Unit.TestCase test, String where, float[] out, int slots, int[] words, int width) {
        int failures = 0;
        int first = -1;
        for (int k = 0; k < test.test().samples(); k++) {
            if (out[k * slots + Legalize.FAILED] != 0) {
                failures++;
                first = first < 0 ? k : first;
            }
        }
        if (failures == 0) {
            return;
        }
        Legalize.Claim claim = test.code().asserts().get((int) out[first * slots + Legalize.FAILED] - 1);
        String sides = claim.sides() ? ": " + out[first * slots + Legalize.LEFT] + " against "
                + out[first * slots + Legalize.RIGHT] : "";
        throw failure(claim.at(), "this does not hold on " + where + sides
                + in(test, first, failures, words, width));
    }

    private static void agreements(Unit.TestCase test, float[] cpu, float[] gpu, int slots, int[] words, int width) {
        for (Legalize.Agreement a : test.code().agreements()) {
            double worst = 0;
            int failures = 0;
            int sample = 0;
            int slot = 0;
            for (int s = 0; s < test.test().samples(); s++) {
                boolean failed = false;
                for (int k = 0; k < a.names().size(); k++) {
                    int at = s * slots + a.from() + k;
                    double apart = cpu[at] == gpu[at] || Float.isNaN(cpu[at]) && Float.isNaN(gpu[at]) ? 0
                            : Math.abs((double) cpu[at] - gpu[at]);
                    if (Double.isNaN(apart)) {
                        apart = Double.POSITIVE_INFINITY; // one is a number and the other is not
                    }
                    failed |= apart > a.within();
                    if (apart > worst) {
                        worst = apart;
                        sample = s;
                        slot = k;
                    }
                }
                failures += failed ? 1 : 0;
            }
            if (failures > 0) {
                int at = sample * slots + a.from() + slot;
                throw failure(a.at(), "the CPU and the GPU do not agree within " + a.within() + ": "
                        + (a.names().get(slot).isEmpty() ? "" : a.names().get(slot) + " is ") + cpu[at] + " and "
                        + gpu[at] + in(test, sample, failures, words, width));
            }
            System.out.printf("[%s] \"%s\": CPU and GPU within %.3g over %d%n", a.at(), test.test().name(), worst,
                    test.test().samples());
        }
    }

    private static String in(Unit.TestCase test, int sample, int failures, int[] words, int width) {
        if (test.test().inputs().isEmpty()) {
            return "";
        }
        StringBuilder out = new StringBuilder(", in " + failures + " of " + test.test().samples()
                + " samples, one with ");
        int at = sample * width;
        String apart = "";
        for (Kernel.Input input : test.test().inputs()) {
            out.append(apart).append(input.variable().name()).append(" = ");
            Type type = input.variable().type();
            int lanes = input.low().size();
            List<String> values = new ArrayList<>();
            for (int k = 0; k < lanes; k++) {
                int word = words[at++];
                values.add(type instanceof Type.Int i ? i.signed() ? Integer.toString(word)
                        : Integer.toUnsignedString(word) : Float.toString(Float.intBitsToFloat(word)));
            }
            out.append(lanes == 1 ? values.getFirst() : "vec" + lanes + "(" + String.join(", ", values) + ")");
            apart = ", ";
        }
        return out.toString();
    }

    private static AssertionError failure(SourceSpan at, String message) {
        return new AssertionError(new LangException.Diagnostic(at, message).toString());
    }

    private static float[] floats(int[] words) {
        float[] out = new float[words.length];
        for (int k = 0; k < words.length; k++) {
            out[k] = Float.intBitsToFloat(words[k]);
        }
        return out;
    }
}
