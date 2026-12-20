package dev.supirvast.vastir.tools;

import dev.supirvast.vast.CoreToTruffle;
import dev.supirvast.vast.CpuKernel;
import dev.supirvast.vastir.core.Barriers;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.Subgroups;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.lower.CapabilityException;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.lower.DeviceFeature;
import dev.supirvast.vastir.lower.SpirvTarget;
import dev.supirvast.vastir.spirv.Capability;
import dev.supirvast.vastir.tools.NativeTools.ValidationResult;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

/**
 * The high-level orchestration front door of supir-vast — the one object a front end holds to run
 * data-parallel kernels, language-neutral and reusable by any Truffle (or plain-Java) caller. It hides the
 * whole pipeline behind two verbs:
 *
 * <ul>
 *   <li>{@link #register} — validate a {@link KernelSpec}, lower it to SPIR-V (and to a CPU Truffle target),
 *       gate the SPIR-V through {@code spirv-val}, <em>preload</em> a resident GPU pipeline when a device is
 *       present, and return a runnable {@link KernelHandle} <em>or</em> a {@link Rejection} witness. The
 *       lowering <em>is</em> the proof of lowerability.</li>
 *   <li>{@link KernelHandle#run} — execute over data, dispatching against the preloaded pipeline on the GPU
 *       when present and falling back to the proven-equivalent CPU path otherwise; the choice is invisible
 *       because the two agree.</li>
 * </ul>
 *
 * <p>The GPU context (instance/device/queue) and each kernel's pipeline are built once and held, so repeated
 * runs re-marshal only data. An {@code Accelerator} owns those native resources and must be {@link #close()
 * closed} (it is {@link AutoCloseable}); without a GPU it holds nothing and closing is a no-op.
 *
 * <p>Validation is treated as living requirements: lowering failures and {@code spirv-val} rejections become
 * concrete witnesses at registration, input/ABI mismatches fail closed at {@link KernelHandle#run}, and
 * equivalence is checkable on demand via {@link KernelHandle#verify}.
 *
 * <h2>Threads</h2>
 *
 * <p>{@link #register} and {@link #allocate} may be called from any thread, several at once, while the owning
 * thread goes on dispatching. They are where setting up costs: a registration lowers the kernel twice, runs
 * {@code spirv-val} as a process and has the driver compile a pipeline, and a program of a few dozen kernels
 * takes long enough that a window drawing on the owning thread visibly stops. So an application builds its
 * kernels and buffers on a worker, hands the handles to the owning thread, and pays only for what has to be
 * there: {@link #clear clearing} the buffers, {@link #sequence recording} the dispatches and submitting them.
 *
 * <p>Everything else is the owning thread's — the context's, for an accelerator {@linkplain #on lent} one:
 * sequences, dispatches, runs, reads, writes, {@link #finish}, {@link #release} and {@link #close}. A handle or
 * buffer made on a worker is the owning thread's once handed over, and must be handed over before any of those.
 */
public final class Accelerator implements AutoCloseable {

    /**
     * What this host can do — queried, not assumed, so integration is discoverable.
     *
     * @param maxWorkgroupMemoryBytes the device's {@code maxComputeSharedMemorySize}; 0 without a device
     * @param deviceFeatures          the device features no capability distinguishes; empty without a device
     * @param deviceName              the GPU the context runs on, as its driver names it; null without one
     * @param deviceType              {@code discrete}, {@code integrated}, ...; null without a device
     */
    public record Capabilities(boolean gpuAvailable, boolean validationAvailable,
            Set<Capability> deviceCapabilities, long maxWorkgroupMemoryBytes, Set<DeviceFeature> deviceFeatures,
            String deviceName, String deviceType) {}

    /**
     * One for the process: the tools are extracted from the jar to a directory on first use, and one for each
     * accelerator would extract them again for every accelerator made — every simulation started, say.
     */
    private static final NativeTools TOOLS = new NativeTools();

    // Registered and allocated into from any thread; see the class. A handle is its own identity.
    private final Map<KernelHandle, GpuContext.ResidentKernel> pipelines = new ConcurrentHashMap<>();
    private final List<ResidentBuffer> residentBuffers = Collections.synchronizedList(new ArrayList<>());
    private final List<DispatchSequence> sequences = new ArrayList<>();
    private final SpirvTarget budget;   // optional caller-imposed capability restriction (#2)
    private final Object opening = new Object();   // the probe and the context are made once, by whoever asks first
    private volatile Boolean gpuAvailable;  // probed once (probing builds a Vulkan instance — not free)
    private volatile GpuContext context;    // opened lazily on first GPU need, held for this Accelerator's life
    private boolean ownsContext = true; // false when the context was lent: whoever made it closes it

    /** An accelerator with no capability restriction — emit whatever a kernel requires. */
    public Accelerator() {
        this(SpirvTarget.unconstrained());
    }

    /**
     * An accelerator that runs on a context somebody else made — typically one on an application's own device,
     * so that the buffers it computes into are ones a picture of them can read without a copy. The GPU is taken
     * as present, since it is the one the context is on.
     *
     * <p><b>The context is left open</b> by {@link #close()}, which releases only what this accelerator made:
     * its pipelines, its resident buffers and its sequences, after waiting for the context's work. Close the
     * accelerator first, then the context, as they were made. The same owning-thread rule applies as ever, and it
     * is the context's thread: whatever else submits to the device's queue does so from there.
     */
    public static Accelerator on(GpuContext context) {
        return on(context, SpirvTarget.unconstrained());
    }

    /**
     * An accelerator on a device of its own, chosen by {@code selector} as {@code -Dsupirvast.gpu} would choose
     * one ({@code discrete}, {@code integrated}, or part of a device's name) but for this accelerator alone: so one
     * process can compute on the integrated GPU while it draws on the discrete one. It opens the device now, and
     * closes it with itself.
     *
     * @throws IllegalStateException if no compute device matches, naming the devices there are
     */
    public static Accelerator onDevice(String selector) {
        Accelerator accelerator = new Accelerator(SpirvTarget.unconstrained());
        accelerator.context = GpuContext.open(selector);
        accelerator.gpuAvailable = true;
        return accelerator;
    }

    /** As {@link #on(GpuContext)}, refusing any capability outside {@code budget}. */
    public static Accelerator on(GpuContext context, SpirvTarget budget) {
        Accelerator accelerator = new Accelerator(budget);
        accelerator.context = context;
        accelerator.ownsContext = false;
        accelerator.gpuAvailable = true;
        return accelerator;
    }

    /**
     * An accelerator that refuses to generate any capability outside {@code budget} — even where the device
     * would support it (portability / ahead-of-time targeting). Kernels needing more are rejected with a witness.
     */
    public Accelerator(SpirvTarget budget) {
        this.budget = budget;
    }

    /**
     * Validates and lowers a kernel, returning a runnable handle on success or a {@link Rejection} witness on
     * failure. On success with a GPU present, the kernel's pipeline is preloaded. Never throws for an
     * unacceptable kernel — the failure is data the caller can render.
     *
     * <p>Any thread may register, at once with others and with the owning thread's work; see the class.
     */
    public Registration register(KernelSpec spec) {
        Rejection abiError = checkAbi(spec.columns());
        if (abiError != null) {
            return abiError;
        }

        // The GPU lowers a guarded copy when workgroups are wider than one; the CPU lowers the kernel as given,
        // since it runs exactly n invocations and has no tail to stop. A kernel with a barrier is the
        // exception on both: the tail cannot return before a barrier the rest of its workgroup must reach, so
        // it runs whole workgroups everywhere and bounds itself with Expr.InvocationCount.
        int size = spec.workgroupSize();
        // A kernel whose meaning depends on its subgroups gets exactly the spec's, or no GPU at all.
        boolean subgroups = Subgroups.uses(spec.kernel().body());
        if (subgroups && size % spec.subgroupSize() != 0) {
            return new Rejection("workgroup is not a whole number of subgroups", "a workgroup of " + size
                    + " cannot hold full subgroups of " + spec.subgroupSize() + ", which a kernel with subgroup "
                    + "operations needs on both backends");
        }
        boolean guard = size > 1 && !Barriers.contains(spec.kernel().body());
        Function gpuKernel = guard ? guarded(spec.kernel()) : spec.kernel();
        CoreModule coreModule = new CoreModule().addEntryPoint(EntryPoint.compute(gpuKernel, size, 1, 1));
        boolean gpu = gpuAvailable();
        // Effective target = the caller's budget, narrowed to what this device supports when we have one.
        SpirvTarget target = gpu ? deviceConstrained(context()) : budget;
        byte[] spirv;
        boolean preloadable;
        try {
            spirv = new CoreToSpirv().lower(coreModule, target).toByteArray();
            // A size the device cannot be held to is a limit of the device, like a capability it lacks.
            preloadable = gpu && (!subgroups || context().supportsSubgroupSize(spec.subgroupSize()));
        } catch (CapabilityException withinDeviceAndBudget) {
            if (!gpu) {
                return new Rejection("requires a capability outside the target budget",
                        withinDeviceAndBudget.getMessage());
            }
            // device ∩ budget rejected it. Is it the budget (hard refuse) or only the device (the kernel is
            // fine — register CPU-only so run() transparently falls back to the proven-equal CPU path)?
            try {
                spirv = new CoreToSpirv().lower(coreModule, budget).toByteArray();
                preloadable = false;
            } catch (CapabilityException outsideBudget) {
                return new Rejection("requires a capability outside the target budget", outsideBudget.getMessage());
            } catch (RuntimeException e) {
                return new Rejection("not lowerable to SPIR-V", String.valueOf(e.getMessage()));
            }
        } catch (RuntimeException e) {
            return new Rejection("not lowerable to SPIR-V", String.valueOf(e.getMessage()));
        }

        if (TOOLS.isAvailable()) {
            ValidationResult validation = TOOLS.validate(spirv);
            if (!validation.valid()) {
                return new Rejection("spirv-val rejected the kernel", validation.output());
            }
        }

        CpuKernel cpuTarget;
        try {
            List<Buffer> buffers = spec.columns().stream()
                    .map(c -> new Buffer(c.name(), c.binding(), c.type()))
                    .toList();
            cpuTarget = new CoreToTruffle().lowerDispatch(spec.kernel(), buffers, size, spec.subgroupSize());
        } catch (RuntimeException e) {
            return new Rejection("not lowerable to the CPU backend", String.valueOf(e.getMessage()));
        }

        KernelHandle handle = new KernelHandle(this, spec, spirv, cpuTarget);
        if (preloadable) {
            try {
                pipelines.put(handle, context().build(spirv, spec.entryPoint(), spec.columns().size(), size,
                        subgroups ? spec.subgroupSize() : 0));
            } catch (RuntimeException e) {
                return new Rejection("GPU pipeline build failed", String.valueOf(e.getMessage()));
            }
        }
        return handle;
    }

    /** What this host can do right now, including the device's supported SPIR-V capabilities. */
    public Capabilities capabilities() {
        Set<Capability> device = gpuAvailable() ? context().capabilities() : Set.of();
        long workgroupMemory = gpuAvailable() ? context().maxWorkgroupMemoryBytes() : 0;
        Set<DeviceFeature> features = gpuAvailable() ? context().features() : Set.of();
        String name = gpuAvailable() ? context().deviceName() : null;
        String type = gpuAvailable() ? context().deviceType() : null;
        return new Capabilities(gpuAvailable(), TOOLS.isAvailable(), device, workgroupMemory, features, name, type);
    }

    /**
     * A {@link ResidentBuffer} of {@code elements} elements of {@code element}: device-local memory when a GPU
     * is present, a host array the CPU backend runs over in place when not. Its contents are undefined on the
     * device and zero on the host until written or {@linkplain #clear cleared}. Closed by {@link #close} if the
     * caller has not.
     *
     * <p>Any thread may allocate, at once with others and with the owning thread's work; see the class.
     */
    public ResidentBuffer allocate(Type element, int elements) {
        if (!isSupportedColumnType(element)) {
            throw new IllegalArgumentException("unsupported element type for a resident buffer: " + element);
        }
        if (elements < 1) {
            throw new IllegalArgumentException("a resident buffer needs at least one element, got " + elements);
        }
        ResidentBuffer buffer = gpuAvailable()
                ? ResidentBuffer.onDevice(context(), element, elements)
                : ResidentBuffer.onHost(element, elements);
        residentBuffers.add(buffer);
        return buffer;
    }

    /**
     * As {@link #allocate}, for the few words the host reads after every run: on a GPU, in memory the host can see
     * and mapped while the buffer lives, so {@link ResidentBuffer#peek} reads what the last finished run wrote with no
     * submission of its own. A kernel on a discrete GPU reaches it across the bus, so it is for counts and flags,
     * not state. The same holds the other way: what the host fills before every run, {@link ResidentBuffer#poke}
     * writes where it is, where a {@link ResidentBuffer#write} would stage, submit and wait.
     */
    public ResidentBuffer allocateReadout(Type element, int elements) {
        if (!isSupportedColumnType(element)) {
            throw new IllegalArgumentException("unsupported element type for a resident buffer: " + element);
        }
        if (elements < 1) {
            throw new IllegalArgumentException("a resident buffer needs at least one element, got " + elements);
        }
        ResidentBuffer buffer = gpuAvailable()
                ? ResidentBuffer.mapped(context(), element, elements)
                : ResidentBuffer.onHost(element, elements);
        residentBuffers.add(buffer);
        return buffer;
    }

    /**
     * A {@link ResidentBuffer} over a {@code VkBuffer} something else made on this accelerator's device, such as a
     * slot of a window's feed that a simulation writes its step into: dispatched against, read and written as one
     * {@linkplain #allocate allocated} here, but still the maker's. Closing it, or this accelerator, forgets it and
     * leaves the buffer, which the maker frees once nothing here uses it: a timeline a run here signals is the usual
     * way to say so ({@link #borrowTimeline}). See {@link GpuContext#borrowBuffer} for what the buffer must be.
     *
     * @param elements how many elements of it are used here, from its start: at most its size
     * @throws IllegalStateException with no GPU: a host array has no device buffer to stand for
     */
    public ResidentBuffer borrow(Type element, int elements, long vkBuffer) {
        if (!isSupportedColumnType(element)) {
            throw new IllegalArgumentException("unsupported element type for a resident buffer: " + element);
        }
        if (elements < 1) {
            throw new IllegalArgumentException("a resident buffer needs at least one element, got " + elements);
        }
        if (!gpuAvailable()) {
            throw new IllegalStateException("no GPU, so no device buffer to borrow");
        }
        ResidentBuffer buffer = ResidentBuffer.borrowed(context(), element, elements, vkBuffer);
        residentBuffers.add(buffer);
        return buffer;
    }

    /**
     * Sets every element of every one of {@code buffers} to zero: on the device, all of them in one submission
     * that writes the memory where it is, which a {@link ResidentBuffer#write write} of zeros would stage on the
     * host and copy over, a buffer at a time. What a newly allocated program's buffers need before a kernel that
     * counts on starting from nothing reads them. Ordered after every dispatch submitted before it.
     */
    public void clear(List<ResidentBuffer> buffers) {
        List<GpuContext.DeviceBuffer> onDevice = new ArrayList<>();
        for (ResidentBuffer buffer : buffers) {
            if (buffer.onDevice()) {
                onDevice.add(buffer.device());
            } else {
                java.util.Arrays.fill(buffer.hostArray(), 0);
            }
        }
        if (!onDevice.isEmpty()) {
            context().clear(onDevice);
        }
    }

    /**
     * Starts a {@link DispatchSequence}: resident dispatches recorded once and run as one submission. Add the
     * steps with {@link DispatchSequence.Builder#dispatch}, in the order they are to run, then {@code build()}.
     */
    public DispatchSequence.Builder sequence() {
        return new DispatchSequence.Builder(this);
    }

    /**
     * A timeline semaphore on this accelerator's device, at {@code initial}: what a {@link DispatchSequence#run(List,
     * List) run} waits for or signals, to be ordered against work on another queue of the same device.
     *
     * @throws IllegalStateException with no GPU, or on a device made without timeline semaphores
     */
    public GpuContext.Timeline timeline(long initial) {
        if (!gpuAvailable()) {
            throw new IllegalStateException("no GPU, so no timeline semaphore");
        }
        return context().timeline(initial);
    }

    /**
     * A timeline semaphore something else made on this accelerator's device, for a {@link DispatchSequence#run(List,
     * List) run} here to signal or wait for: a window's feed, say, whose slot a run here writes and whose timeline it
     * signals when the slot is done. Still the maker's: closing it forgets it ({@link GpuContext#borrowTimeline}).
     *
     * @throws IllegalStateException with no GPU, or on a device made without timeline semaphores
     */
    public GpuContext.Timeline borrowTimeline(long semaphore) {
        if (!gpuAvailable()) {
            throw new IllegalStateException("no GPU, so no timeline semaphore");
        }
        return context().borrowTimeline(semaphore);
    }

    /** Records {@code steps} into one command buffer when all of them can run on the GPU; see the class. */
    DispatchSequence buildSequence(List<DispatchSequence.Step> steps) {
        for (DispatchSequence.Step step : steps) {
            if (step.handle().owner() != this) {
                throw new IllegalArgumentException("a sequence's kernels must be registered with its accelerator");
            }
        }
        boolean allOnGpu = gpuAvailable() && steps.stream().allMatch(s -> hasPipeline(s.handle())
                && s.buffers().stream().allMatch(ResidentBuffer::onDevice));
        GpuContext.RecordedSequence recorded = null;
        if (allOnGpu) {
            List<GpuContext.Step> gpuSteps = new ArrayList<>();
            for (DispatchSequence.Step step : steps) {
                GpuContext.DeviceBuffer[] devices = step.buffers().stream()
                        .map(ResidentBuffer::device).toArray(GpuContext.DeviceBuffer[]::new);
                gpuSteps.add(new GpuContext.Step(pipelines.get(step.handle()), devices, step.invocations()));
            }
            recorded = context().record(gpuSteps);
        }
        DispatchSequence sequence = new DispatchSequence(this, steps, recorded);
        sequences.add(sequence);
        return sequence;
    }

    /** Submits a recorded sequence's run; called by {@link DispatchSequence#run}. Returns without waiting. */
    Completion submitSequence(GpuContext.RecordedSequence recorded, List<GpuContext.Point> waits,
                              List<GpuContext.Point> signals) {
        GpuContext opened = context();
        return new Completion(opened, opened.submit(recorded, waits, signals));
    }

    /** Stops tracking a sequence its caller has closed. */
    void forget(DispatchSequence sequence) {
        sequences.remove(sequence);
    }

    /**
     * Blocks until every resident dispatch and sequence run submitted so far has finished. A no-op when nothing
     * has used the GPU.
     *
     * <p>What a caller needs before something else reads what the kernels wrote: a picture that draws from a
     * {@linkplain ResidentBuffer#vkBuffer() resident buffer} on the same device calls this first, because the
     * wait is the dependency between the compute work and the draw. A host {@link ResidentBuffer#read read}
     * waits too, but only as the cost of copying the whole buffer back — which is exactly what sharing the
     * device is for avoiding.
     */
    public void finish() {
        if (context != null) {
            context.finish();
        }
    }

    /** Releases resident buffers, pipelines and the context. Safe to call when no GPU was ever used. */
    @Override
    public void close() {
        if (context != null) {
            context.finish();   // nothing may be destroyed under a dispatch still running
        }
        // Before the buffers and pipelines they record.
        new ArrayList<>(sequences).forEach(DispatchSequence::close);
        residentBuffers.forEach(ResidentBuffer::close);
        residentBuffers.clear();
        pipelines.values().forEach(GpuContext.ResidentKernel::close);
        pipelines.clear();
        if (context != null) {
            if (ownsContext) {
                context.close();
            }
            context = null;
        }
    }

    /**
     * Releases the resident GPU pipeline for a single {@code handle} — its shader module, pipeline,
     * layouts and descriptor pool — reclaiming that device memory without tearing down the context or
     * any other kernel. Returns whether a pipeline was actually held ({@code false} for a CPU-only
     * handle, or one already released). After release the handle is <em>degraded, not dead</em>:
     * {@link KernelHandle#run} still works, falling back to the proven-equivalent CPU path; call
     * {@link #register} again to get a resident GPU pipeline back.
     *
     * <p>Like {@link #register} and {@link KernelHandle#run}, this touches the context's native state
     * and must be called on the accelerator's owning thread, and not while a run of {@code handle} is in
     * flight (the pipeline it is executing would be destroyed underneath it).
     */
    public boolean release(KernelHandle handle) {
        GpuContext.ResidentKernel pipeline = pipelines.remove(handle);
        if (pipeline == null) {
            return false;
        }
        context().finish();   // a resident dispatch of this kernel may still be executing its pipeline
        pipeline.close();
        return true;
    }

    // --- internals -------------------------------------------------------------------------------------

    /** Dispatches {@code handle}'s preloaded pipeline against the columns; called by {@link KernelHandle}. */
    int[][] dispatchGpu(KernelHandle handle, int[][] columns, int n) {
        GpuContext.ResidentKernel pipeline = pipelines.get(handle);
        if (pipeline == null) {
            throw new IllegalStateException("no GPU pipeline for this kernel (not preloaded)");
        }
        return context().dispatch(pipeline, columns, n);
    }

    /** Submits {@code handle}'s preloaded pipeline without waiting; called by {@link KernelHandle#submitAsync}. */
    Submission submitGpu(KernelHandle handle, int[][] columns, int n) {
        GpuContext.ResidentKernel pipeline = pipelines.get(handle);
        if (pipeline == null) {
            throw new IllegalStateException("no GPU pipeline for this kernel (not preloaded)");
        }
        return context().submitAsync(pipeline, columns, n);
    }

    /** Submits {@code handle}'s pipeline against resident device buffers; called by {@link KernelHandle#dispatch}. */
    void dispatchResident(KernelHandle handle, GpuContext.DeviceBuffer[] buffers, int n) {
        GpuContext.ResidentKernel pipeline = pipelines.get(handle);
        if (pipeline == null) {
            throw new IllegalStateException("no GPU pipeline for this kernel (not preloaded)");
        }
        context().dispatchResident(pipeline, buffers, n);
    }

    /** Awaits a {@link #submitGpu} submission and reads its results; called by {@link KernelHandle#await}. */
    int[][] awaitGpu(Submission submission) {
        return context().await(submission);
    }

    boolean hasPipeline(KernelHandle handle) {
        return pipelines.containsKey(handle);
    }

    /** The caller's budget, intersected with what the device actually supports. */
    private SpirvTarget deviceConstrained(GpuContext device) {
        Set<Capability> deviceCapabilities = device.capabilities();
        Set<Capability> budgetCaps = budget.allowedCapabilities();
        Set<Capability> effective = budgetCaps == null
                ? deviceCapabilities
                : budgetCaps.stream().filter(deviceCapabilities::contains).collect(Collectors.toSet());
        Set<DeviceFeature> features = device.features().stream().filter(budget::allows).collect(Collectors.toSet());
        return SpirvTarget.restrictedTo(effective)
                .withWorkgroupMemoryLimit(Math.min(budget.maxWorkgroupMemoryBytes(), device.maxWorkgroupMemoryBytes()))
                .withFeatures(features);
    }

    boolean gpuAvailable() {
        Boolean cached = gpuAvailable;
        if (cached == null) {
            synchronized (opening) {
                cached = gpuAvailable;
                if (cached == null) {
                    cached = GpuContext.isAvailable();
                    gpuAvailable = cached;
                }
            }
        }
        return cached;
    }

    private GpuContext context() {
        GpuContext opened = context;
        if (opened == null) {
            // Two workers registering at once must not each open a device, and leak one.
            synchronized (opening) {
                opened = context;
                if (opened == null) {
                    opened = GpuContext.open();
                    context = opened;
                }
            }
        }
        return opened;
    }

    /**
     * {@code kernel} with a first statement returning from every invocation at or past the requested count,
     * which a dispatch rounded up to whole workgroups adds. The count is {@link Expr.InvocationCount}, a push
     * constant, so one pipeline serves every {@code n}; {@link GpuContext} declares the range and sets it per
     * dispatch. A kernel handed to this class cannot already own a push constant block — the CPU backend has
     * no push constants, so such a kernel is rejected before it gets here.
     */
    private static Function guarded(Function kernel) {
        Statement stopTheTail = new Statement.If(
                new Expr.Unary(UnaryOp.LOGICAL_NOT,
                        new Expr.Binary(BinaryOp.LESS_THAN, new Expr.InvocationId(), new Expr.InvocationCount())),
                Region.of(new Statement.ReturnVoid()),
                Region.of());
        List<Statement> body = new ArrayList<>();
        body.add(stopTheTail);
        body.addAll(kernel.body().statements());
        List<SourceSpan> spans = new ArrayList<>();
        spans.add(null); // the guard was written here, not in the kernel's source
        spans.addAll(kernel.body().spans());
        return new Function(kernel.name(), kernel.signature(), new Region(body, spans));
    }

    /** Columns must be bound 0..n-1 (binding == slot == int[][] index) with at least one output. */
    private static Rejection checkAbi(List<KernelColumn> columns) {
        if (columns.isEmpty()) {
            return new Rejection("empty kernel interface", "a kernel needs at least one column");
        }
        boolean anyOutput = false;
        for (int i = 0; i < columns.size(); i++) {
            KernelColumn column = columns.get(i);
            if (column.binding() != i) {
                return new Rejection("non-contiguous column bindings",
                        "column '" + column.name() + "' is at position " + i + " but binds " + column.binding()
                                + "; bindings must be 0..n-1 in order");
            }
            if (!isSupportedColumnType(column.type())) {
                return new Rejection("unsupported column element type",
                        "column '" + column.name() + "' is " + column.type() + "; the columnar marshalling "
                                + "currently carries 32- and 64-bit scalars (i32/u32/f32/i64/u64/f64)");
            }
            anyOutput |= column.isOutput();
        }
        if (!anyOutput) {
            return new Rejection("no output column", "a kernel must write at least one output column");
        }
        return null;
    }

    /** Scalar column element types the columnar wire carries: 32- and 64-bit ints and floats. */
    private static boolean isSupportedColumnType(Type type) {
        if (type instanceof Type.Int i) {
            return i.width() == 32 || i.width() == 64;
        }
        return type instanceof Type.Float f && (f.width() == 32 || f.width() == 64);
    }
}

