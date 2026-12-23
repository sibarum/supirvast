package dev.supirvast.vastir.lower;

import dev.supirvast.vastir.binary.Instruction;
import dev.supirvast.vastir.binary.SpirvModule;
import dev.supirvast.vastir.core.AtomicOp;
import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Barriers;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Builtin;
import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.PushConstants;
import dev.supirvast.vastir.core.Texture;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.InterfaceVar;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.ShaderStage;
import dev.supirvast.vastir.core.SharedArray;
import dev.supirvast.vastir.core.SourceFile;
import dev.supirvast.vastir.core.SourceSpan;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.core.SubgroupOp;
import dev.supirvast.vastir.core.UnaryOp;
import dev.supirvast.vastir.spirv.AddressingModel;
import dev.supirvast.vastir.spirv.BuiltIn;
import dev.supirvast.vastir.spirv.Capability;
import dev.supirvast.vastir.spirv.Decoration;
import dev.supirvast.vastir.spirv.ExecutionMode;
import dev.supirvast.vastir.spirv.ExecutionModel;
import dev.supirvast.vastir.spirv.FunctionControl;
import dev.supirvast.vastir.spirv.GroupOperation;
import dev.supirvast.vastir.spirv.LoopControl;
import dev.supirvast.vastir.spirv.MemoryModel;
import dev.supirvast.vastir.spirv.MemorySemantics;
import dev.supirvast.vastir.spirv.Op;
import dev.supirvast.vastir.spirv.Scope;
import dev.supirvast.vastir.spirv.SelectionControl;
import dev.supirvast.vastir.spirv.SourceLanguage;
import dev.supirvast.vastir.spirv.Dim;
import dev.supirvast.vastir.spirv.ImageFormat;
import dev.supirvast.vastir.spirv.StorageClass;
import dev.supirvast.vastir.type.Type;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Lowers the core IR to a {@link SpirvModule}.
 *
 * <p>Builds the module as ordered logical sections (capabilities, memory model, entry points, execution
 * modes, annotations, types/constants/globals, functions) and concatenates them at the end. That ordering is
 * mandatory in SPIR-V — in particular annotations (decorations) must precede the type/variable definitions
 * they target, which they forward-reference by id. Types and constants are deduplicated by structural
 * equality; function-local {@code OpVariable}s are hoisted to the entry block; {@code if}/{@code while} become
 * {@code OpSelectionMerge}/{@code OpLoopMerge}; a {@code StoreResult} adds an output storage buffer (SSBO).
 */
public final class CoreToSpirv {

    /**
     * The push-constant block an {@link Expr.InvocationCount} reads: one {@code int} at offset 0, which is
     * exactly the 4-byte range {@code GpuContext} declares on every compute pipeline and sets per dispatch.
     */
    private static final PushConstants INVOCATION_COUNT = PushConstants.of("invocations", Type.int32());

    /** Workgroup scope, for barriers and atomics on workgroup memory. */
    private static final int WORKGROUP_SCOPE = Scope.Workgroup.value();

    /** Subgroup scope, which every {@code OpGroupNonUniform*} instruction names. */
    private static final int SUBGROUP_SCOPE = Scope.Subgroup.value();

    /**
     * What a {@link Statement.Barrier} orders: every write before it, to workgroup <em>and</em> buffer memory,
     * before every read after it — see the barrier's documentation for why buffers are included.
     */
    private static final int BARRIER_SEMANTICS = MemorySemantics.AcquireRelease.value()
            | MemorySemantics.WorkgroupMemory.value() | MemorySemantics.UniformMemory.value();

    /** Lowers with no capability restriction (emit whatever the kernel requires). */
    public SpirvModule lower(CoreModule module) {
        return lower(module, SpirvTarget.unconstrained());
    }

    /**
     * Lowers within {@code target}'s capability budget. The minimal capabilities the kernel requires are
     * derived from its types; if any falls outside the budget, lowering fails with a witness naming the
     * offending capabilities (so the orchestrator can reject the kernel rather than emit something the target
     * can't run).
     */
    public SpirvModule lower(CoreModule module, SpirvTarget target) {
        try (sibarum.probe.Zone z = sibarum.probe.Probe.zone(sibarum.probe.Lane.SHADER, "lower to spirv")) {
            return lowerModule(module, target);
        }
    }

    /** The body of {@link #lower(CoreModule, SpirvTarget)}, split out so the probe span wraps all of it. */
    private SpirvModule lowerModule(CoreModule module, SpirvTarget target) {
        Builder b = new Builder();

        Map<Function, Integer> functionIds = new LinkedHashMap<>();
        for (Function function : module.functions()) {
            functionIds.put(function, b.allocateId());
        }

        OutputBuffer output = usesStoreResult(module) ? new OutputBuffer(b) : null;
        List<Buffer> buffers = collectBuffers(module);
        KernelUsage usage = collectKernelUsage(module);
        InterfaceUsage iface = collectInterface(module);
        checkWorkgroupUsage(module, usage, target);
        checkInterfaceAgrees(iface);
        checkIntegerInputsFlat(module, iface);
        KernelResources kernel = (!buffers.isEmpty() || !usage.builtins().isEmpty())
                ? new KernelResources(b, buffers, usage.builtins(), storedBindings(module)) : null;
        WorkgroupResources workgroup = usage.sharedArrays().isEmpty()
                ? null : new WorkgroupResources(b, usage.sharedArrays());
        InterfaceResources interfaceResources = iface.isEmpty()
                ? null : new InterfaceResources(b, iface.builtins(), iface.variables());
        TextureResources textures = iface.textures().isEmpty()
                ? null : new TextureResources(b, iface.textures());
        PushConstants pushBlock = iface.pushConstants();
        if (usage.invocationCount()) {
            if (pushBlock != null) {
                throw new IllegalArgumentException("a module that reads the invocation count cannot declare push "
                        + "constants of its own: the count is carried in the push-constant block");
            }
            pushBlock = INVOCATION_COUNT;
        }
        PushConstantResources pushConstants = pushBlock == null ? null : new PushConstantResources(b, pushBlock);

        b.emit(b.capabilities, Op.OpCapability).enumValue(Capability.Shader.value());
        b.emit(b.memoryModel, Op.OpMemoryModel)
                .enumValue(target.addressingModel())
                .enumValue(target.memoryModel());

        emitEntryPoints(module, b, functionIds, output, kernel, workgroup, interfaceResources, textures,
                pushConstants);
        emitExecutionModes(module, b, functionIds, iface.builtins().contains(Builtin.FRAG_DEPTH));

        TypeTable types = new TypeTable(b);
        ConstantTable constants = new ConstantTable(b, types);
        types.lengths(constants);
        if (output != null) {
            output.declare(b, types, constants);
        }
        if (kernel != null) {
            kernel.declare(b, types, constants);
        }
        if (workgroup != null) {
            workgroup.declare(b, types, constants);
        }
        if (interfaceResources != null) {
            interfaceResources.declare(b, types);
        }
        if (textures != null) {
            textures.declare(b, types);
        }
        if (pushConstants != null) {
            pushConstants.declare(b, types, constants);
        }
        prepareGlobals(module, types, constants);

        for (Function function : module.functions()) {
            new FunctionLowering(b, types, constants, output, kernel, workgroup, interfaceResources, textures,
                    pushConstants, functionIds)
                    .emit(function, functionIds.get(function));
        }

        // Capabilities the kernel actually requires (derived from declared types); emit them now (they sort to
        // the top of the module via the capabilities section). A required capability outside the target's
        // budget fails the lowering with a witness — the caller decides what to do (e.g. reject, fall back).
        List<Capability> required = new ArrayList<>();
        if (types.usesInt8()) {
            required.add(Capability.Int8);
        }
        if (types.usesInt16()) {
            required.add(Capability.Int16);
        }
        if (types.usesInt64()) {
            required.add(Capability.Int64);
        }
        if (types.usesFloat64()) {
            required.add(Capability.Float64);
        }
        required.addAll(usage.subgroupCapabilities());
        Set<Capability> atomics = new LinkedHashSet<>();
        Set<DeviceFeature> features = new LinkedHashSet<>();
        for (Function function : module.functions()) {
            floatAtomicCapabilities(function.body(), atomics, features);
        }
        required.addAll(atomics);
        List<Capability> disallowed = required.stream().filter(c -> !target.allows(c)).toList();
        if (!disallowed.isEmpty()) {
            throw new CapabilityException("kernel requires capabilities outside the target profile: " + disallowed);
        }
        List<DeviceFeature> withheld = features.stream().filter(f -> !target.allows(f)).toList();
        if (!withheld.isEmpty()) {
            throw new CapabilityException("kernel requires device features outside the target profile: " + withheld);
        }
        for (Capability capability : required) {
            b.emit(b.capabilities, Op.OpCapability).enumValue(capability.value());
        }
        for (Capability capability : atomics) {
            b.emit(b.extensions, Op.OpExtension).string(extensionFor(capability));
        }
        return b.finish();
    }

    /**
     * The capabilities a module's float atomics need. Integer atomics on a storage buffer are core
     * {@code Shader}; float add and float min/max are each an extension, which a device may lack — so they go
     * through the target budget like every other optional capability, and a device without them gets the
     * kernel registered CPU-only rather than a pipeline that fails to build. Float exchange is core.
     *
     * <p>Each also needs the {@link DeviceFeature} for the memory it points to, since the capability is the
     * same for buffers and workgroup memory and the device's license is not. On workgroup memory float
     * exchange needs one too.
     */
    private void floatAtomicCapabilities(Region region, Set<Capability> out, Set<DeviceFeature> features) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.AtomicUpdate s -> {
                    if (s.buffer().element() instanceof Type.Float) {
                        switch (s.op()) {
                            case ADD -> {
                                out.add(Capability.AtomicFloat32AddEXT);
                                features.add(DeviceFeature.BUFFER_FLOAT32_ATOMIC_ADD);
                            }
                            case MIN, MAX -> {
                                out.add(Capability.AtomicFloat32MinMaxEXT);
                                features.add(DeviceFeature.BUFFER_FLOAT32_ATOMIC_MIN_MAX);
                            }
                            default -> { }
                        }
                    }
                }
                case Statement.SharedAtomicUpdate s -> {
                    if (s.array().element() instanceof Type.Float) {
                        switch (s.op()) {
                            case ADD -> {
                                out.add(Capability.AtomicFloat32AddEXT);
                                features.add(DeviceFeature.SHARED_FLOAT32_ATOMIC_ADD);
                            }
                            case MIN, MAX -> {
                                out.add(Capability.AtomicFloat32MinMaxEXT);
                                features.add(DeviceFeature.SHARED_FLOAT32_ATOMIC_MIN_MAX);
                            }
                            case EXCHANGE -> features.add(DeviceFeature.SHARED_FLOAT32_ATOMICS);
                            default -> { }
                        }
                    }
                }
                case Statement.If f -> {
                    floatAtomicCapabilities(f.thenRegion(), out, features);
                    floatAtomicCapabilities(f.elseRegion(), out, features);
                }
                case Statement.While w -> floatAtomicCapabilities(w.body(), out, features);
                default -> { }
            }
        }
    }

    private static String extensionFor(Capability capability) {
        return switch (capability) {
            case AtomicFloat32AddEXT -> "SPV_EXT_shader_atomic_float_add";
            case AtomicFloat32MinMaxEXT -> "SPV_EXT_shader_atomic_float_min_max";
            default -> throw new IllegalArgumentException("no extension recorded for " + capability);
        };
    }

    private void emitEntryPoints(CoreModule module, Builder b, Map<Function, Integer> functionIds,
            OutputBuffer output, KernelResources kernel, WorkgroupResources workgroup,
            InterfaceResources interfaceResources, TextureResources textures, PushConstantResources pushConstants) {
        for (EntryPoint entryPoint : module.entryPoints()) {
            Instruction instruction = b.emit(b.entryPoints, Op.OpEntryPoint)
                    .enumValue(executionModel(entryPoint.stage()))
                    .id(functionIds.get(entryPoint.function()))
                    .string(entryPoint.function().name());
            // SPIR-V >= 1.4 requires every module-scope variable used by the entry point in its interface.
            if (output != null) {
                instruction.id(output.variableId());
            }
            if (kernel != null) {
                for (int interfaceVar : kernel.interfaceVariables()) {
                    instruction.id(interfaceVar);
                }
            }
            if (workgroup != null) {
                for (int interfaceVar : workgroup.interfaceVariables()) {
                    instruction.id(interfaceVar);
                }
            }
            if (interfaceResources != null) {
                for (int interfaceVar : interfaceResources.interfaceVariables()) {
                    instruction.id(interfaceVar);
                }
            }
            if (textures != null) {
                for (int textureVar : textures.interfaceVariables()) {
                    instruction.id(textureVar);
                }
            }
            if (pushConstants != null) {
                instruction.id(pushConstants.variableId());
            }
        }
    }

    /**
     * @param replacesDepth whether the module writes {@link Builtin#FRAG_DEPTH}, which every fragment entry
     *                      point must then declare {@code DepthReplacing} for. Module-wide rather than per
     *                      entry point, the same coarseness {@link #collectKernelUsage} has: the interface scan
     *                      walks every function without attributing it to the entry point that reaches it,
     *                      and over-declaring costs a fragment shader its early-z where under-declaring is
     *                      undefined behaviour. A module with two fragment entry points, one of which writes
     *                      depth, is the case that pays for that — and no such module exists yet.
     */
    private void emitExecutionModes(CoreModule module, Builder b, Map<Function, Integer> functionIds,
                                    boolean replacesDepth) {
        for (EntryPoint entryPoint : module.entryPoints()) {
            int functionId = functionIds.get(entryPoint.function());
            switch (entryPoint.stage()) {
                case COMPUTE -> {
                    EntryPoint.WorkgroupSize wg =
                            entryPoint.workgroupSize().orElse(new EntryPoint.WorkgroupSize(1, 1, 1));
                    b.emit(b.executionModes, Op.OpExecutionMode)
                            .id(functionId)
                            .enumValue(ExecutionMode.LocalSize.value())
                            .literal(wg.x()).literal(wg.y()).literal(wg.z());
                }
                case FRAGMENT -> {
                    b.emit(b.executionModes, Op.OpExecutionMode)
                            .id(functionId)
                            .enumValue(ExecutionMode.OriginUpperLeft.value());
                    if (replacesDepth) {
                        // Required, not advisory: a shader that stores to the FragDepth variable without this
                        // mode is invalid SPIR-V. The mode is also the whole cost of the feature — it tells the
                        // implementation the depth test cannot be settled before the shader runs, so early-z
                        // for this pipeline is gone.
                        b.emit(b.executionModes, Op.OpExecutionMode)
                                .id(functionId)
                                .enumValue(ExecutionMode.DepthReplacing.value());
                    }
                }
                case VERTEX -> { /* no execution mode required */ }
            }
        }
    }

    /**
     * A fragment stage's integer input must be {@link InterfaceVar#flat}: there is no interpolating an integer, and
     * Vulkan refuses the shader. Said here, naming the variable, rather than as a validator's message about a
     * decoration nobody wrote.
     */
    private static void checkIntegerInputsFlat(CoreModule module, InterfaceUsage iface) {
        boolean fragment = module.entryPoints().stream().anyMatch(e -> e.stage() == ShaderStage.FRAGMENT);
        if (!fragment) {
            return;
        }
        for (InterfaceVar variable : iface.variables()) {
            Type scalar = variable.type() instanceof Type.Vector v ? v.component() : variable.type();
            if (variable.direction() == InterfaceVar.Direction.INPUT && scalar instanceof Type.Int
                    && !variable.flat()) {
                throw new IllegalArgumentException("fragment input '" + variable.name() + "' is an integer and "
                        + "must be flat: declare it with InterfaceVar.asFlat(), in both stages");
            }
        }
    }

    private boolean usesStoreResult(CoreModule module) {
        for (Function function : module.functions()) {
            if (regionUsesStoreResult(function.body())) {
                return true;
            }
        }
        return false;
    }

    private boolean regionUsesStoreResult(Region region) {
        for (Statement statement : region.statements()) {
            boolean found = switch (statement) {
                case Statement.StoreResult ignored -> true;
                case Statement.If f -> regionUsesStoreResult(f.thenRegion()) || regionUsesStoreResult(f.elseRegion());
                case Statement.While w -> regionUsesStoreResult(w.body());
                default -> false;
            };
            if (found) {
                return true;
            }
        }
        return false;
    }

    /**
     * Records {@code buffer} at its binding, refusing a different buffer already there. Two declarations of one
     * binding happen when a shader is assembled from parts written apart; keeping the first would read the second's
     * data with the first's element type, and nothing downstream would say so.
     */
    private static void putBuffer(Map<Integer, Buffer> out, Buffer buffer) {
        Buffer previous = out.putIfAbsent(buffer.binding(), buffer);
        if (previous != null && !previous.equals(buffer)) {
            throw new IllegalArgumentException("binding " + buffer.binding() + " is declared twice, differently: "
                    + previous + " and " + buffer);
        }
    }

    /** As {@link #putBuffer}, for the module's interface variables (by direction and location) and textures. */
    private static void checkInterfaceAgrees(InterfaceUsage iface) {
        Map<String, InterfaceVar> variables = new LinkedHashMap<>();
        for (InterfaceVar v : iface.variables()) {
            InterfaceVar previous = variables.putIfAbsent(v.direction() + " " + v.location(), v);
            if (previous != null) {
                throw new IllegalArgumentException(v.direction().name().toLowerCase(java.util.Locale.ROOT)
                        + " location " + v.location() + " is declared twice, differently: " + previous + " and " + v);
            }
        }
        Map<String, Texture> textures = new LinkedHashMap<>();
        for (Texture t : iface.textures()) {
            Texture previous = textures.putIfAbsent(t.set() + "/" + t.binding(), t);
            if (previous != null) {
                throw new IllegalArgumentException("set " + t.set() + " binding " + t.binding()
                        + " is declared twice, differently: " + previous + " and " + t);
            }
        }
    }

    private List<Buffer> collectBuffers(CoreModule module) {
        Map<Integer, Buffer> byBinding = new LinkedHashMap<>();
        for (Function function : module.functions()) {
            collectBuffers(function.body(), byBinding);
        }
        return List.copyOf(byBinding.values());
    }

    /**
     * The bindings some statement in the module stores to — so every other buffer is provably read-only and
     * can be decorated {@code NonWritable}.
     *
     * <p>Derived rather than declared. A flag on {@link Buffer} would work and would be one more thing a
     * caller can get wrong in the direction that matters: marking a buffer read-only and then writing to it
     * is a promise to the driver the shader breaks, and nothing in the toolchain currently catches it —
     * {@code spirv-val} does not object, and the kernel still computes the right answer until some
     * implementation decides to act on what it was told. Here the decoration <em>is</em> the code, so the two
     * cannot disagree.
     *
     * <p>Exact, not conservative: {@link Statement.BufferStore} names its {@link Buffer} by value, so there is
     * no aliasing to be careful about, and a store can only appear as a statement — never inside an
     * expression — so this walks regions and does not descend into operands.
     *
     * <p>An atomic writes too, whatever else it does. Missing one here would decorate the buffer an atomic
     * targets {@code NonWritable}, which is the broken promise described above.
     */
    private Set<Integer> storedBindings(CoreModule module) {
        Set<Integer> stored = new LinkedHashSet<>();
        for (Function function : module.functions()) {
            storedBindings(function.body(), stored);
        }
        return stored;
    }

    private void storedBindings(Region region, Set<Integer> stored) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.BufferStore s -> stored.add(s.buffer().binding());
                case Statement.AtomicUpdate s -> stored.add(s.buffer().binding());
                case Statement.AtomicCompareExchange s -> stored.add(s.buffer().binding());
                case Statement.If f -> {
                    storedBindings(f.thenRegion(), stored);
                    storedBindings(f.elseRegion(), stored);
                }
                case Statement.While w -> storedBindings(w.body(), stored);
                default -> { }
            }
        }
    }

    private void collectBuffers(Region region, Map<Integer, Buffer> out) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.BufferStore s -> {
                    putBuffer(out, s.buffer());
                    collectBuffers(s.index(), out);
                    collectBuffers(s.value(), out);
                }
                case Statement.AtomicUpdate s -> {
                    putBuffer(out, s.buffer());
                    collectBuffers(s.index(), out);
                    collectBuffers(s.value(), out);
                }
                case Statement.AtomicCompareExchange s -> {
                    putBuffer(out, s.buffer());
                    collectBuffers(s.index(), out);
                    collectBuffers(s.expected(), out);
                    collectBuffers(s.desired(), out);
                }
                case Statement.SharedStore s -> {
                    collectBuffers(s.index(), out);
                    collectBuffers(s.value(), out);
                }
                case Statement.SharedAtomicUpdate s -> {
                    collectBuffers(s.index(), out);
                    collectBuffers(s.value(), out);
                }
                case Statement.SharedAtomicCompareExchange s -> {
                    collectBuffers(s.index(), out);
                    collectBuffers(s.expected(), out);
                    collectBuffers(s.desired(), out);
                }
                case Statement.Barrier ignored -> { }
                case Statement.SubgroupArithmetic s -> collectBuffers(s.value(), out);
                case Statement.SubgroupShuffle s -> {
                    collectBuffers(s.value(), out);
                    collectBuffers(s.lane(), out);
                }
                case Statement.SubgroupVote s -> collectBuffers(s.value(), out);
                case Statement.Return r -> collectBuffers(r.value(), out);
                case Statement.StoreResult s -> collectBuffers(s.value(), out);
                case Statement.BuiltinWrite s -> collectBuffers(s.value(), out);
                case Statement.InterfaceWrite s -> collectBuffers(s.value(), out);
                case Statement.DeclareVar d -> collectBuffers(d.initializer(), out);
                case Statement.Assign a -> collectBuffers(a.value(), out);
                case Statement.AssignElement a -> {
                    a.path().forEach(p -> collectBuffers(p, out));
                    collectBuffers(a.value(), out);
                }
                case Statement.If f -> {
                    collectBuffers(f.condition(), out);
                    collectBuffers(f.thenRegion(), out);
                    collectBuffers(f.elseRegion(), out);
                }
                case Statement.While w -> {
                    collectBuffers(w.condition(), out);
                    collectBuffers(w.body(), out);
                }
                case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
            }
        }
    }

    private void collectBuffers(Expr expr, Map<Integer, Buffer> out) {
        switch (expr) {
            case Expr.BufferLoad l -> {
                putBuffer(out, l.buffer());
                collectBuffers(l.index(), out);
            }
            case Expr.SharedLoad l -> collectBuffers(l.index(), out);
            case Expr.Binary b -> {
                collectBuffers(b.lhs(), out);
                collectBuffers(b.rhs(), out);
            }
            case Expr.VectorConstruct vc -> vc.components().forEach(c -> collectBuffers(c, out));
            case Expr.VectorExtract ve -> collectBuffers(ve.vector(), out);
            case Expr.Composite c -> c.parts().forEach(p -> collectBuffers(p, out));
            case Expr.Extract x -> collectBuffers(x.composite(), out);
            case Expr.ReadElement r -> r.path().forEach(p -> collectBuffers(p, out));
            case Expr.Zero ignored -> { }
            case Expr.Bitcast bc -> collectBuffers(bc.operand(), out);
            case Expr.Convert cv -> collectBuffers(cv.operand(), out);
            case Expr.Unary u -> collectBuffers(u.operand(), out);
            case Expr.Select sel -> {
                collectBuffers(sel.condition(), out);
                collectBuffers(sel.ifTrue(), out);
                collectBuffers(sel.ifFalse(), out);
            }
            case Expr.Call c -> c.arguments().forEach(a -> collectBuffers(a, out));
            case Expr.MathCall mc -> mc.args().forEach(a -> collectBuffers(a, out));
            case Expr.SampleTexture s -> s.operands().forEach(a -> collectBuffers(a, out));
            case Expr.PushConstantRead ignored -> { }
            case Expr.MatrixTimesVector m -> {
                collectBuffers(m.matrix(), out);
                collectBuffers(m.vector(), out);
            }
            case Expr.ConstInt ignored -> { }
            case Expr.ConstFloat ignored -> { }
            case Expr.ConstBool ignored -> { }
            case Expr.Read ignored -> { }
            case Expr.InvocationId ignored -> { }
            case Expr.LocalInvocationId ignored -> { }
            case Expr.WorkgroupId ignored -> { }
            case Expr.InvocationCount ignored -> { }
            case Expr.SubgroupInvocationId ignored -> { }
            case Expr.SubgroupSize ignored -> { }
            case Expr.BuiltinRead ignored -> { }
            case Expr.InterfaceRead ignored -> { }
            case Expr.Param ignored -> { }
        }
    }

    /**
     * The compute-only features a module uses: the invocation-index built-ins (in the order their variables
     * are declared), its shared arrays, whether it reads the invocation count, whether it has a barrier, and
     * the {@code GroupNonUniform*} capabilities its subgroup operations and indices need.
     */
    private record KernelUsage(List<BuiltIn> builtins, List<SharedArray> sharedArrays, boolean invocationCount,
            boolean barrier, Set<Capability> subgroupCapabilities) {
        boolean workgroup() {
            return barrier || !sharedArrays.isEmpty() || builtins.contains(BuiltIn.LocalInvocationId)
                    || builtins.contains(BuiltIn.WorkgroupId) || !subgroupCapabilities.isEmpty();
        }
    }

    /** Mutable accumulator threaded through the kernel-usage scan. */
    private static final class KernelScan {
        final Set<BuiltIn> builtins = new LinkedHashSet<>();
        final Set<SharedArray> sharedArrays = new LinkedHashSet<>();   // SharedArray equality is identity
        final Set<Capability> subgroup = new LinkedHashSet<>();
        boolean invocationCount;
        boolean barrier;

        void subgroup(Capability kind) {
            subgroup.add(Capability.GroupNonUniform);   // every subgroup instruction and builtin needs it
            subgroup.add(kind);
        }
    }

    private KernelUsage collectKernelUsage(CoreModule module) {
        KernelScan scan = new KernelScan();
        for (Function function : module.functions()) {
            scanKernel(function.body(), scan);
        }
        return new KernelUsage(List.copyOf(scan.builtins), List.copyOf(scan.sharedArrays), scan.invocationCount,
                scan.barrier, Set.copyOf(scan.subgroup));
    }

    private void scanKernel(Region region, KernelScan scan) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.BufferStore s -> { scanKernel(s.index(), scan); scanKernel(s.value(), scan); }
                case Statement.AtomicUpdate s -> { scanKernel(s.index(), scan); scanKernel(s.value(), scan); }
                case Statement.AtomicCompareExchange s -> { scanKernel(s.index(), scan); scanKernel(s.expected(), scan); scanKernel(s.desired(), scan); }
                case Statement.SharedStore s -> { scan.sharedArrays.add(s.array()); scanKernel(s.index(), scan); scanKernel(s.value(), scan); }
                case Statement.SharedAtomicUpdate s -> { scan.sharedArrays.add(s.array()); scanKernel(s.index(), scan); scanKernel(s.value(), scan); }
                case Statement.SharedAtomicCompareExchange s -> { scan.sharedArrays.add(s.array()); scanKernel(s.index(), scan); scanKernel(s.expected(), scan); scanKernel(s.desired(), scan); }
                case Statement.Barrier ignored -> scan.barrier = true;
                case Statement.SubgroupArithmetic s -> {
                    scan.subgroup(Capability.GroupNonUniformArithmetic);
                    scanKernel(s.value(), scan);
                }
                case Statement.SubgroupShuffle s -> {
                    scan.subgroup(s.kind() == Statement.SubgroupShuffle.Kind.UP
                            || s.kind() == Statement.SubgroupShuffle.Kind.DOWN
                            ? Capability.GroupNonUniformShuffleRelative : Capability.GroupNonUniformShuffle);
                    scanKernel(s.value(), scan);
                    scanKernel(s.lane(), scan);
                }
                case Statement.SubgroupVote s -> {
                    scan.subgroup(Capability.GroupNonUniformVote);
                    scanKernel(s.value(), scan);
                }
                case Statement.Return r -> scanKernel(r.value(), scan);
                case Statement.StoreResult s -> scanKernel(s.value(), scan);
                case Statement.BuiltinWrite s -> scanKernel(s.value(), scan);
                case Statement.InterfaceWrite s -> scanKernel(s.value(), scan);
                case Statement.DeclareVar d -> scanKernel(d.initializer(), scan);
                case Statement.Assign a -> scanKernel(a.value(), scan);
                case Statement.AssignElement a -> {
                    a.path().forEach(p -> scanKernel(p, scan));
                    scanKernel(a.value(), scan);
                }
                case Statement.If f -> { scanKernel(f.condition(), scan); scanKernel(f.thenRegion(), scan); scanKernel(f.elseRegion(), scan); }
                case Statement.While w -> { scanKernel(w.condition(), scan); scanKernel(w.body(), scan); }
                case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
            }
        }
    }

    private void scanKernel(Expr expr, KernelScan scan) {
        switch (expr) {
            case Expr.InvocationId ignored -> scan.builtins.add(BuiltIn.GlobalInvocationId);
            case Expr.LocalInvocationId ignored -> scan.builtins.add(BuiltIn.LocalInvocationId);
            case Expr.WorkgroupId ignored -> scan.builtins.add(BuiltIn.WorkgroupId);
            case Expr.InvocationCount ignored -> scan.invocationCount = true;
            case Expr.SubgroupInvocationId ignored -> {
                scan.builtins.add(BuiltIn.SubgroupLocalInvocationId);
                scan.subgroup(Capability.GroupNonUniform);
            }
            case Expr.SubgroupSize ignored -> {
                scan.builtins.add(BuiltIn.SubgroupSize);
                scan.subgroup(Capability.GroupNonUniform);
            }
            case Expr.SharedLoad l -> { scan.sharedArrays.add(l.array()); scanKernel(l.index(), scan); }
            case Expr.BufferLoad l -> scanKernel(l.index(), scan);
            case Expr.Binary b -> { scanKernel(b.lhs(), scan); scanKernel(b.rhs(), scan); }
            case Expr.VectorConstruct vc -> vc.components().forEach(c -> scanKernel(c, scan));
            case Expr.VectorExtract ve -> scanKernel(ve.vector(), scan);
            case Expr.Composite c -> c.parts().forEach(p -> scanKernel(p, scan));
            case Expr.Extract x -> scanKernel(x.composite(), scan);
            case Expr.ReadElement r -> r.path().forEach(p -> scanKernel(p, scan));
            case Expr.Zero ignored -> { }
            case Expr.Bitcast bc -> scanKernel(bc.operand(), scan);
            case Expr.Convert cv -> scanKernel(cv.operand(), scan);
            case Expr.Unary u -> scanKernel(u.operand(), scan);
            case Expr.Select sel -> {
                scanKernel(sel.condition(), scan);
                scanKernel(sel.ifTrue(), scan);
                scanKernel(sel.ifFalse(), scan);
            }
            case Expr.Call c -> c.arguments().forEach(a -> scanKernel(a, scan));
            case Expr.MathCall mc -> mc.args().forEach(a -> scanKernel(a, scan));
            case Expr.SampleTexture s -> s.operands().forEach(a -> scanKernel(a, scan));
            case Expr.PushConstantRead ignored -> { }
            case Expr.MatrixTimesVector m -> {
                scanKernel(m.matrix(), scan);
                scanKernel(m.vector(), scan);
            }
            case Expr.ConstInt ignored -> { }
            case Expr.ConstFloat ignored -> { }
            case Expr.ConstBool ignored -> { }
            case Expr.Read ignored -> { }
            case Expr.BuiltinRead ignored -> { }
            case Expr.InterfaceRead ignored -> { }
            case Expr.Param ignored -> { }
        }
    }

    /**
     * Workgroup features are compute-only, a barrier belongs to an entry point's own body in uniform control
     * flow, and the shared arrays must fit the target's workgroup memory — the last a {@link
     * CapabilityException}, because like a capability it is a limit of where the kernel runs rather than a
     * defect of the kernel, and an orchestrator can run it elsewhere.
     */
    private void checkWorkgroupUsage(CoreModule module, KernelUsage usage, SpirvTarget target) {
        if (!usage.workgroup()) {
            return;
        }
        for (EntryPoint entryPoint : module.entryPoints()) {
            if (entryPoint.stage() != ShaderStage.COMPUTE) {
                throw new IllegalArgumentException("workgroup memory, barriers and workgroup indices are compute "
                        + "only, but the module has a " + entryPoint.stage() + " entry point '"
                        + entryPoint.function().name() + "'");
            }
        }
        for (Function function : module.functions()) {
            if (!Barriers.contains(function.body())) {
                continue;
            }
            boolean entry = module.entryPoints().stream().anyMatch(e -> e.function() == function);
            if (!entry) {
                throw new IllegalArgumentException("function '" + function.name() + "' has a barrier, but only "
                        + "an entry point's own body may: a barrier in a callee is one the caller cannot see");
            }
            Barriers.check(function);
        }
        long bytes = usage.sharedArrays().stream().mapToLong(SharedArray::bytes).sum();
        if (bytes > target.maxWorkgroupMemoryBytes()) {
            throw new CapabilityException("kernel declares " + bytes + " bytes of workgroup memory "
                    + usage.sharedArrays() + ", over the target's " + target.maxWorkgroupMemoryBytes());
        }
    }

    /** The graphics built-ins, interface variables, textures, and push constants a module references. */
    private record InterfaceUsage(List<Builtin> builtins, List<InterfaceVar> variables, List<Texture> textures,
            PushConstants pushConstants) {
        boolean isEmpty() {
            return builtins.isEmpty() && variables.isEmpty();
        }
    }

    /** Mutable accumulator threaded through the interface scan. */
    private static final class InterfaceScan {
        final Set<Builtin> builtins = new LinkedHashSet<>();
        final Set<InterfaceVar> variables = new LinkedHashSet<>();
        final Set<Texture> textures = new LinkedHashSet<>();
        PushConstants pushConstants;   // a module uses at most one push-constant block
    }

    private InterfaceUsage collectInterface(CoreModule module) {
        InterfaceScan scan = new InterfaceScan();
        for (Function function : module.functions()) {
            scanInterface(function.body(), scan);
        }
        return new InterfaceUsage(List.copyOf(scan.builtins), List.copyOf(scan.variables),
                List.copyOf(scan.textures), scan.pushConstants);
    }

    private void scanInterface(Region region, InterfaceScan scan) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.BuiltinWrite s -> {
                    scan.builtins.add(s.builtin());
                    scanInterface(s.value(), scan);
                }
                case Statement.InterfaceWrite s -> {
                    scan.variables.add(s.variable());
                    scanInterface(s.value(), scan);
                }
                case Statement.BufferStore s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.value(), scan);
                }
                case Statement.AtomicUpdate s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.value(), scan);
                }
                case Statement.AtomicCompareExchange s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.expected(), scan);
                    scanInterface(s.desired(), scan);
                }
                case Statement.SharedStore s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.value(), scan);
                }
                case Statement.SharedAtomicUpdate s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.value(), scan);
                }
                case Statement.SharedAtomicCompareExchange s -> {
                    scanInterface(s.index(), scan);
                    scanInterface(s.expected(), scan);
                    scanInterface(s.desired(), scan);
                }
                case Statement.Barrier ignored -> { }
                case Statement.SubgroupArithmetic s -> scanInterface(s.value(), scan);
                case Statement.SubgroupShuffle s -> {
                    scanInterface(s.value(), scan);
                    scanInterface(s.lane(), scan);
                }
                case Statement.SubgroupVote s -> scanInterface(s.value(), scan);
                case Statement.Return r -> scanInterface(r.value(), scan);
                case Statement.StoreResult s -> scanInterface(s.value(), scan);
                case Statement.DeclareVar d -> scanInterface(d.initializer(), scan);
                case Statement.Assign a -> scanInterface(a.value(), scan);
                case Statement.AssignElement a -> {
                    a.path().forEach(p -> scanInterface(p, scan));
                    scanInterface(a.value(), scan);
                }
                case Statement.If f -> {
                    scanInterface(f.condition(), scan);
                    scanInterface(f.thenRegion(), scan);
                    scanInterface(f.elseRegion(), scan);
                }
                case Statement.While w -> {
                    scanInterface(w.condition(), scan);
                    scanInterface(w.body(), scan);
                }
                case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
            }
        }
    }

    private void scanInterface(Expr expr, InterfaceScan scan) {
        switch (expr) {
            case Expr.BuiltinRead r -> scan.builtins.add(r.builtin());
            case Expr.InterfaceRead r -> scan.variables.add(r.variable());
            case Expr.SampleTexture s -> {
                scan.textures.add(s.texture());
                s.operands().forEach(a -> scanInterface(a, scan));
            }
            case Expr.PushConstantRead r -> scan.pushConstants = r.block();
            case Expr.MatrixTimesVector m -> {
                scanInterface(m.matrix(), scan);
                scanInterface(m.vector(), scan);
            }
            case Expr.BufferLoad l -> scanInterface(l.index(), scan);
            case Expr.SharedLoad l -> scanInterface(l.index(), scan);
            case Expr.Binary b -> {
                scanInterface(b.lhs(), scan);
                scanInterface(b.rhs(), scan);
            }
            case Expr.VectorConstruct vc -> vc.components().forEach(c -> scanInterface(c, scan));
            case Expr.VectorExtract ve -> scanInterface(ve.vector(), scan);
            case Expr.Composite c -> c.parts().forEach(p -> scanInterface(p, scan));
            case Expr.Extract x -> scanInterface(x.composite(), scan);
            case Expr.ReadElement r -> r.path().forEach(p -> scanInterface(p, scan));
            case Expr.Zero ignored -> { }
            case Expr.Bitcast bc -> scanInterface(bc.operand(), scan);
            case Expr.Convert cv -> scanInterface(cv.operand(), scan);
            case Expr.Unary u -> scanInterface(u.operand(), scan);
            case Expr.Select sel -> {
                scanInterface(sel.condition(), scan);
                scanInterface(sel.ifTrue(), scan);
                scanInterface(sel.ifFalse(), scan);
            }
            case Expr.Call c -> c.arguments().forEach(a -> scanInterface(a, scan));
            case Expr.MathCall mc -> mc.args().forEach(a -> scanInterface(a, scan));
            case Expr.ConstInt ignored -> { }
            case Expr.ConstFloat ignored -> { }
            case Expr.ConstBool ignored -> { }
            case Expr.Read ignored -> { }
            case Expr.InvocationId ignored -> { }
            case Expr.LocalInvocationId ignored -> { }
            case Expr.WorkgroupId ignored -> { }
            case Expr.InvocationCount ignored -> { }
            case Expr.SubgroupInvocationId ignored -> { }
            case Expr.SubgroupSize ignored -> { }
            case Expr.Param ignored -> { }
        }
    }

    private void prepareGlobals(CoreModule module, TypeTable types, ConstantTable constants) {
        for (Function function : module.functions()) {
            types.idOf(function.signature());
        }
        for (Function function : module.functions()) {
            prepareRegion(function.body(), types, constants);
        }
    }

    private void prepareRegion(Region region, TypeTable types, ConstantTable constants) {
        for (Statement statement : region.statements()) {
            switch (statement) {
                case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
                case Statement.Return r -> prepareExpr(r.value(), types, constants);
                case Statement.StoreResult s -> prepareExpr(s.value(), types, constants);
                case Statement.BuiltinWrite s -> {
                    types.idOf(s.builtin().type());
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.InterfaceWrite s -> {
                    types.idOf(s.variable().type());
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.BufferStore s -> {
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.AtomicUpdate s -> {
                    prepareAtomic(s.buffer(), s.previous(), types, constants);
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.AtomicCompareExchange s -> {
                    prepareAtomic(s.buffer(), s.previous(), types, constants);
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.expected(), types, constants);
                    prepareExpr(s.desired(), types, constants);
                }
                case Statement.SharedStore s -> {
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.SharedAtomicUpdate s -> {
                    prepareSharedAtomic(s.array(), s.previous(), types, constants);
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.SharedAtomicCompareExchange s -> {
                    prepareSharedAtomic(s.array(), s.previous(), types, constants);
                    prepareExpr(s.index(), types, constants);
                    prepareExpr(s.expected(), types, constants);
                    prepareExpr(s.desired(), types, constants);
                }
                case Statement.Barrier ignored -> {
                    constants.intConst(Type.uint32(), WORKGROUP_SCOPE);
                    constants.intConst(Type.uint32(), BARRIER_SEMANTICS);
                }
                case Statement.SubgroupArithmetic s -> {
                    prepareSubgroup(s.result(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.SubgroupShuffle s -> {
                    prepareSubgroup(s.result(), types, constants);
                    types.idOf(Type.uint32());   // the lane operand, bitcast if it is signed
                    prepareExpr(s.value(), types, constants);
                    prepareExpr(s.lane(), types, constants);
                }
                case Statement.SubgroupVote s -> {
                    prepareSubgroup(s.result(), types, constants);
                    prepareExpr(s.value(), types, constants);
                }
                case Statement.DeclareVar d -> {
                    types.pointerType(StorageClass.Function.value(), d.variable().type());
                    prepareExpr(d.initializer(), types, constants);
                }
                case Statement.Assign a -> prepareExpr(a.value(), types, constants);
                case Statement.AssignElement a -> {
                    preparePath(a.variable(), a.path(), types, constants);
                    prepareExpr(a.value(), types, constants);
                }
                case Statement.If f -> {
                    prepareExpr(f.condition(), types, constants);
                    prepareRegion(f.thenRegion(), types, constants);
                    prepareRegion(f.elseRegion(), types, constants);
                }
                case Statement.While w -> {
                    prepareExpr(w.condition(), types, constants);
                    prepareRegion(w.body(), types, constants);
                }
            }
        }
    }

    /** The element type, the old value's variable, and the scope and semantics constants every atomic names. */
    private void prepareAtomic(Buffer buffer, LocalVar previous, TypeTable types, ConstantTable constants) {
        types.idOf(buffer.element());
        if (previous != null) {
            types.pointerType(StorageClass.Function.value(), previous.type());
        }
        constants.intConst(Type.uint32(), Scope.Device.value());
        constants.intConst(Type.uint32(), MemorySemantics.Relaxed.value());
    }

    /** The result's type and variable, and the subgroup scope every subgroup instruction names. */
    private void prepareSubgroup(LocalVar result, TypeTable types, ConstantTable constants) {
        types.idOf(result.type());
        types.pointerType(StorageClass.Function.value(), result.type());
        constants.intConst(Type.uint32(), SUBGROUP_SCOPE);
    }

    private void prepareSharedAtomic(SharedArray array, LocalVar previous, TypeTable types,
            ConstantTable constants) {
        types.idOf(array.element());
        if (previous != null) {
            types.pointerType(StorageClass.Function.value(), previous.type());
        }
        constants.intConst(Type.uint32(), WORKGROUP_SCOPE);
        constants.intConst(Type.uint32(), MemorySemantics.Relaxed.value());
    }

    private void prepareExpr(Expr expr, TypeTable types, ConstantTable constants) {
        switch (expr) {
            case Expr.ConstInt c -> constants.intConst(c.type(), c.value());
            case Expr.ConstFloat c -> constants.floatConst(c.type(), c.value());
            case Expr.ConstBool c -> constants.boolConst(c.value());
            case Expr.Read r -> types.idOf(r.variable().type());
            case Expr.InvocationId ignored -> types.idOf(Type.int32());
            case Expr.LocalInvocationId ignored -> types.idOf(Type.int32());
            case Expr.WorkgroupId ignored -> types.idOf(Type.int32());
            case Expr.SubgroupInvocationId ignored -> types.idOf(Type.int32());
            case Expr.SubgroupSize ignored -> types.idOf(Type.int32());
            case Expr.InvocationCount ignored -> {
                types.idOf(Type.int32());
                constants.intConst(Type.int32(), 0);   // the access-chain member index
            }
            case Expr.SharedLoad l -> {
                types.idOf(l.array().element());
                prepareExpr(l.index(), types, constants);
            }
            case Expr.BuiltinRead r -> types.idOf(r.builtin().type());
            case Expr.InterfaceRead r -> types.idOf(r.variable().type());
            case Expr.BufferLoad l -> {
                types.idOf(l.buffer().element());
                prepareExpr(l.index(), types, constants);
            }
            case Expr.Binary b -> {
                types.idOf(b.type());
                prepareExpr(b.lhs(), types, constants);
                prepareExpr(b.rhs(), types, constants);
            }
            case Expr.VectorConstruct vc -> {
                types.idOf(vc.type());
                vc.components().forEach(c -> prepareExpr(c, types, constants));
            }
            case Expr.VectorExtract ve -> {
                types.idOf(ve.type());
                prepareExpr(ve.vector(), types, constants);
            }
            case Expr.Composite c -> {
                types.idOf(c.type());
                c.parts().forEach(p -> prepareExpr(p, types, constants));
            }
            case Expr.Extract x -> {
                types.idOf(x.type());
                prepareExpr(x.composite(), types, constants);
            }
            case Expr.Zero z -> constants.nullConst(z.type());
            case Expr.ReadElement r -> {
                types.idOf(r.type());
                preparePath(r.variable(), r.path(), types, constants);
            }
            case Expr.Bitcast bc -> {
                types.idOf(bc.type());
                prepareExpr(bc.operand(), types, constants);
            }
            case Expr.Convert cv -> {
                types.idOf(cv.type());
                prepareExpr(cv.operand(), types, constants);
            }
            case Expr.Unary u -> {
                types.idOf(u.type());
                prepareExpr(u.operand(), types, constants);
            }
            case Expr.Select sel -> {
                types.idOf(sel.type());
                prepareExpr(sel.condition(), types, constants);
                prepareExpr(sel.ifTrue(), types, constants);
                prepareExpr(sel.ifFalse(), types, constants);
            }
            case Expr.Param p -> types.idOf(p.type());
            case Expr.Call c -> {
                types.idOf(c.type());
                c.arguments().forEach(a -> prepareExpr(a, types, constants));
            }
            case Expr.MathCall mc -> {
                types.idOf(mc.type());
                mc.args().forEach(a -> prepareExpr(a, types, constants));
            }
            case Expr.SampleTexture s -> {
                types.idOf(s.type());   // vec4 result
                s.operands().forEach(a -> prepareExpr(a, types, constants));
            }
            case Expr.PushConstantRead r -> {
                types.idOf(r.type());
                constants.intConst(Type.int32(), r.member());   // the access-chain member index
            }
            case Expr.MatrixTimesVector m -> {
                types.idOf(m.matrix().type());   // the matrix type (OpTypeMatrix)
                types.idOf(m.type());
                prepareExpr(m.matrix(), types, constants);
                prepareExpr(m.vector(), types, constants);
            }
        }
    }

    /** The pointer type an access chain along {@code path} ends at, and the path's indices. */
    private void preparePath(LocalVar variable, List<Expr> path, TypeTable types, ConstantTable constants) {
        types.pointerType(StorageClass.Function.value(), Expr.elementType(variable, path));
        path.forEach(step -> prepareExpr(step, types, constants));
    }

    private static int executionModel(ShaderStage stage) {
        return switch (stage) {
            case COMPUTE -> ExecutionModel.GLCompute.value();
            case VERTEX -> ExecutionModel.Vertex.value();
            case FRAGMENT -> ExecutionModel.Fragment.value();
        };
    }

    // --- module assembly -------------------------------------------------------------------------------

    /** Accumulates instructions into ordered logical sections and concatenates them on {@link #finish()}. */
    private static final class Builder {
        final SpirvModule module = new SpirvModule();
        final List<Instruction> capabilities = new ArrayList<>();
        final List<Instruction> extensions = new ArrayList<>();
        final List<Instruction> extInstImports = new ArrayList<>();
        final List<Instruction> memoryModel = new ArrayList<>();
        final List<Instruction> entryPoints = new ArrayList<>();
        final List<Instruction> executionModes = new ArrayList<>();
        final List<Instruction> debug = new ArrayList<>(); // OpString and OpSource for the files spans name
        final List<Instruction> names = new ArrayList<>(); // OpName and OpMemberName, after every OpString
        final List<Instruction> annotations = new ArrayList<>();
        final List<Instruction> globals = new ArrayList<>(); // types, constants, global variables
        final List<Instruction> functions = new ArrayList<>();
        private int glslStd450Id = 0;   // lazily imported on first use; 0 means "not yet imported"
        private final Map<SourceFile, Integer> files = new HashMap<>();

        /**
         * The {@code OpString} naming {@code file}, declared on first use with an {@code OpSource} carrying its text,
         * so a tool that reads the module (RenderDoc, Nsight) can show the source without the file at hand.
         */
        int file(SourceFile file) {
            Integer known = files.get(file);
            if (known != null) {
                return known;
            }
            int id = allocateId();
            files.put(file, id);
            emit(debug, Op.OpString).id(id).string(file.name());
            List<String> pieces = sourcePieces(file.text());
            Instruction source = emit(debug, Op.OpSource)
                    .enumValue(SourceLanguage.Unknown.value()).literal(0).id(id);
            if (!pieces.isEmpty()) {
                source.string(pieces.getFirst());
            }
            for (String piece : pieces.subList(Math.min(1, pieces.size()), pieces.size())) {
                emit(debug, Op.OpSourceContinued).string(piece);
            }
            return id;
        }

        /**
         * {@code text} cut into pieces that each fit one instruction (at most 65 535 words, the string's terminator
         * included), never inside a character; the first goes in {@code OpSource}, the rest in
         * {@code OpSourceContinued}.
         */
        private static List<String> sourcePieces(String text) {
            final int maxBytes = 200_000;
            List<String> pieces = new ArrayList<>();
            int start = 0;
            int bytes = 0;
            int i = 0;
            while (i < text.length()) {
                int codePoint = text.codePointAt(i);
                int width = codePoint < 0x80 ? 1 : codePoint < 0x800 ? 2 : codePoint < 0x10000 ? 3 : 4;
                if (bytes + width > maxBytes) {
                    pieces.add(text.substring(start, i));
                    start = i;
                    bytes = 0;
                }
                bytes += width;
                i += Character.charCount(codePoint);
            }
            if (start < text.length()) {
                pieces.add(text.substring(start));
            }
            return pieces;
        }

        int allocateId() {
            return module.allocateId();
        }

        Instruction emit(List<Instruction> section, Op op) {
            Instruction instruction = new Instruction(op);
            section.add(instruction);
            return instruction;
        }

        /** The id of the imported {@code GLSL.std.450} extended instruction set, importing it on first use. */
        int glslStd450() {
            if (glslStd450Id == 0) {
                glslStd450Id = allocateId();
                emit(extInstImports, Op.OpExtInstImport).id(glslStd450Id).string("GLSL.std.450");
            }
            return glslStd450Id;
        }

        SpirvModule finish() {
            // OpExtInstImport must follow capabilities/extensions and precede OpMemoryModel (SPIR-V layout).
            List<List<Instruction>> ordered = List.of(capabilities, extensions, extInstImports, memoryModel, entryPoints,
                    executionModes, debug, names, annotations, globals, functions);
            for (List<Instruction> section : ordered) {
                section.forEach(module::add);
            }
            return module;
        }
    }

    /** The shader's output SSBO: {@code layout(set=0, binding=0) buffer { int value; }}. */
    private static final class OutputBuffer {
        private final int variableId;
        private int memberPointerType;
        private int memberIndexConst;

        OutputBuffer(Builder b) {
            this.variableId = b.allocateId(); // needed early for the entry-point interface
        }

        int variableId() {
            return variableId;
        }

        void declare(Builder b, TypeTable types, ConstantTable constants) {
            int intType = types.idOf(Type.int32());
            int blockType = b.allocateId();
            b.emit(b.globals, Op.OpTypeStruct).id(blockType).id(intType);
            int blockPointer = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(blockPointer)
                    .enumValue(StorageClass.StorageBuffer.value()).id(blockType);
            b.emit(b.globals, Op.OpVariable).id(blockPointer).id(variableId)
                    .enumValue(StorageClass.StorageBuffer.value());
            memberPointerType = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(memberPointerType)
                    .enumValue(StorageClass.StorageBuffer.value()).id(intType);
            memberIndexConst = constants.intConst(Type.int32(), 0);

            b.emit(b.annotations, Op.OpDecorate).id(blockType).enumValue(Decoration.Block.value());
            b.emit(b.annotations, Op.OpMemberDecorate)
                    .id(blockType).literal(0).enumValue(Decoration.Offset.value()).literal(0);
            b.emit(b.annotations, Op.OpDecorate)
                    .id(variableId).enumValue(Decoration.DescriptorSet.value()).literal(0);
            b.emit(b.annotations, Op.OpDecorate)
                    .id(variableId).enumValue(Decoration.Binding.value()).literal(0);
        }

        /** Emits {@code OpAccessChain} + {@code OpStore} writing {@code valueId} to element 0. */
        void store(Builder b, int valueId) {
            int pointer = b.allocateId();
            b.emit(b.functions, Op.OpAccessChain).id(memberPointerType).id(pointer)
                    .id(variableId).id(memberIndexConst);
            b.emit(b.functions, Op.OpStore).id(pointer).id(valueId);
        }
    }

    /**
     * Data-parallel kernel resources: storage buffers (runtime arrays, one variable per binding; the written
     * buffers of an element type share one Block struct type, and each read-only buffer has its own) and the
     * invocation-index builtin inputs ({@code GlobalInvocationId},
     * {@code LocalInvocationId}, {@code WorkgroupId}) the kernel reads. Buffer elements are reached with a
     * two-index {@code OpAccessChain} (struct member 0, then the dynamic array index).
     */
    private static final class KernelResources {
        private final List<Buffer> buffers;
        private final Map<Integer, Integer> variableByBinding = new LinkedHashMap<>();
        private final Map<BuiltIn, Integer> builtinVariables = new LinkedHashMap<>();

        private int memberIndexConst;   // signed-int 0 (the struct member index), shared by all blocks
        private final Map<Type, Integer> memberPointerByElement = new LinkedHashMap<>();
        private int uintType;
        private int builtinComponentPointer; // Input* uint
        private int uintZeroConst;           // the .x component index

        /** The bindings some statement stores to; every other buffer is decorated {@code NonWritable}. */
        private final Set<Integer> storedBindings;

        KernelResources(Builder b, List<Buffer> buffers, List<BuiltIn> builtins, Set<Integer> storedBindings) {
            this.buffers = buffers;
            this.storedBindings = storedBindings;
            for (Buffer buffer : buffers) {
                variableByBinding.put(buffer.binding(), b.allocateId());
            }
            for (BuiltIn builtin : builtins) {
                builtinVariables.put(builtin, b.allocateId());
            }
        }

        /** The invocation-index builtins this kernel reads, in declaration order. */
        Set<BuiltIn> builtins() {
            return builtinVariables.keySet();
        }

        List<Integer> interfaceVariables() {
            List<Integer> ids = new ArrayList<>(builtinVariables.values());
            ids.addAll(variableByBinding.values());
            return ids;
        }

        void declare(Builder b, TypeTable types, ConstantTable constants) {
            memberIndexConst = constants.intConst(Type.int32(), 0);

            // A runtime array per distinct element type; the buffers written share a Block (struct wrapping it)
            // per element type, and each read-only buffer has a Block of its own (see below).
            Map<Type, Integer> runtimeArrayByElement = new LinkedHashMap<>();
            for (Buffer buffer : buffers) {
                Type element = buffer.element();
                if (runtimeArrayByElement.containsKey(element)) {
                    continue;
                }
                int elementType = types.idOf(element);
                int runtimeArray = b.allocateId();
                b.emit(b.globals, Op.OpTypeRuntimeArray).id(runtimeArray).id(elementType);
                b.emit(b.annotations, Op.OpDecorate).id(runtimeArray)
                        .enumValue(Decoration.ArrayStride.value()).literal(byteSize(element));
                runtimeArrayByElement.put(element, runtimeArray);
                memberPointerByElement.put(element, types.pointerType(StorageClass.StorageBuffer.value(), element));
            }
            Map<Type, Integer> writtenBlockPointerByElement = new LinkedHashMap<>();
            for (Buffer buffer : buffers) {
                int variable = variableByBinding.get(buffer.binding());
                int runtimeArray = runtimeArrayByElement.get(buffer.element());
                // A NonWritable buffer never shares its struct type with another buffer. Sharing is valid
                // SPIR-V, the decoration being on the variable, but on an NVIDIA RTX (driver 610.78) a load
                // from a written buffer that shared a read-only one's type could read memory from before a
                // store to it (SharedBlockStoreTest). glslang gives every block its own type, so drivers
                // are not tested on the shape; written buffers still share, as they always have.
                int blockPointer = storedBindings.contains(buffer.binding())
                        ? writtenBlockPointerByElement.computeIfAbsent(buffer.element(),
                                element -> declareBlock(b, runtimeArray))
                        : declareBlock(b, runtimeArray);
                b.emit(b.globals, Op.OpVariable).id(blockPointer)
                        .id(variable).enumValue(StorageClass.StorageBuffer.value());
                b.emit(b.annotations, Op.OpDecorate).id(variable)
                        .enumValue(Decoration.DescriptorSet.value()).literal(buffer.set());
                b.emit(b.annotations, Op.OpDecorate).id(variable)
                        .enumValue(Decoration.Binding.value()).literal(buffer.binding());
                if (!storedBindings.contains(buffer.binding())) {
                    // Required of a fragment stage, and true of every stage that only loads. Without the
                    // fragmentStoresAndAtomics device feature -- which nothing should enable to buy silence,
                    // because it promises the implementation a write that never comes -- a fragment shader's
                    // storage buffers must all carry this (VUID-RuntimeSpirv-NonWritable-06340). On the
                    // variable rather than the block's member, as the variable is what the buffer is.
                    b.emit(b.annotations, Op.OpDecorate).id(variable)
                            .enumValue(Decoration.NonWritable.value());
                }
            }

            if (!builtinVariables.isEmpty()) {
                uintType = types.idOf(Type.uint32());
                Type.Vector uvec3 = new Type.Vector(Type.uint32(), 3);
                int builtinPointer = types.pointerType(StorageClass.Input.value(), uvec3);
                builtinComponentPointer = types.pointerType(StorageClass.Input.value(), Type.uint32());
                uintZeroConst = constants.intConst(Type.uint32(), 0);
                for (Map.Entry<BuiltIn, Integer> builtin : builtinVariables.entrySet()) {
                    // The subgroup builtins are a scalar uint; the invocation indices are a uvec3.
                    int pointer = isScalar(builtin.getKey()) ? builtinComponentPointer : builtinPointer;
                    b.emit(b.globals, Op.OpVariable).id(pointer).id(builtin.getValue())
                            .enumValue(StorageClass.Input.value());
                    b.emit(b.annotations, Op.OpDecorate).id(builtin.getValue())
                            .enumValue(Decoration.BuiltIn.value()).enumValue(builtin.getKey().value());
                }
            }
        }

        /** A new Block struct wrapping {@code runtimeArray}, decorated; returns its StorageBuffer pointer type. */
        private static int declareBlock(Builder b, int runtimeArray) {
            int blockType = b.allocateId();
            b.emit(b.globals, Op.OpTypeStruct).id(blockType).id(runtimeArray);
            int blockPointer = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(blockPointer)
                    .enumValue(StorageClass.StorageBuffer.value()).id(blockType);
            b.emit(b.annotations, Op.OpMemberDecorate).id(blockType).literal(0)
                    .enumValue(Decoration.Offset.value()).literal(0);
            b.emit(b.annotations, Op.OpDecorate).id(blockType).enumValue(Decoration.Block.value());
            return blockPointer;
        }

        private static boolean isScalar(BuiltIn builtin) {
            return builtin == BuiltIn.SubgroupLocalInvocationId || builtin == BuiltIn.SubgroupSize;
        }

        /** Loads a builtin's (x component's) uint and bitcasts it to a signed int. */
        int loadBuiltin(Builder b, TypeTable types, BuiltIn builtin) {
            int pointer = builtinVariables.get(builtin);
            if (!isScalar(builtin)) {
                pointer = b.allocateId();
                b.emit(b.functions, Op.OpAccessChain).id(builtinComponentPointer).id(pointer)
                        .id(builtinVariables.get(builtin)).id(uintZeroConst);
            }
            int loaded = b.allocateId();
            b.emit(b.functions, Op.OpLoad).id(uintType).id(loaded).id(pointer);
            int casted = b.allocateId();
            b.emit(b.functions, Op.OpBitcast).id(types.idOf(Type.int32())).id(casted).id(loaded);
            return casted;
        }

        int loadElement(Builder b, TypeTable types, Buffer buffer, int indexId) {
            int pointer = elementPointer(b, buffer, indexId);
            int loaded = b.allocateId();
            b.emit(b.functions, Op.OpLoad).id(types.idOf(buffer.element())).id(loaded).id(pointer);
            return loaded;
        }

        void storeElement(Builder b, TypeTable types, Buffer buffer, int indexId, int valueId) {
            int pointer = elementPointer(b, buffer, indexId);
            b.emit(b.functions, Op.OpStore).id(pointer).id(valueId);
        }

        private int elementPointer(Builder b, Buffer buffer, int indexId) {
            int pointer = b.allocateId();
            b.emit(b.functions, Op.OpAccessChain).id(memberPointerByElement.get(buffer.element())).id(pointer)
                    .id(variableByBinding.get(buffer.binding())).id(memberIndexConst).id(indexId);
            return pointer;
        }

        /**
         * Element size in bytes — the runtime-array {@code ArrayStride}.
         *
         * <p>Under std430 an array element's stride is its size rounded up to its own alignment, which is why
         * a {@code vec3} element strides 16 rather than 12. Returning a wrong stride here does not produce
         * invalid SPIR-V — {@code spirv-val} accepts it — it silently produces a wrong memory layout, so
         * anything without a defined stride is rejected rather than guessed at.
         *
         * @throws IllegalArgumentException if the element type has no defined array stride
         */
        private static int byteSize(Type element) {
            return switch (element) {
                case Type.Int i -> i.width() / 8;
                case Type.Float f -> f.width() / 8;
                case Type.Vector v -> {
                    int component = switch (v.component()) {
                        case Type.Int i -> i.width() / 8;
                        case Type.Float f -> f.width() / 8;
                        default -> throw new IllegalArgumentException(
                                "buffer element vector component must be an integer or float type, got "
                                        + v.component());
                    };
                    int alignment = (v.count() == 2 ? 2 : 4) * component;
                    int size = v.count() * component;
                    yield (size + alignment - 1) / alignment * alignment;
                }
                default -> throw new IllegalArgumentException(
                        "no defined array stride for buffer element type " + element
                                + " (supported: integer, float, and vector elements)");
            };
        }
    }

    /**
     * Workgroup memory: one {@code Workgroup}-storage {@code OpVariable} per {@link SharedArray}, of an
     * {@code OpTypeArray} of its element type and fixed length. No layout decorations — workgroup memory is
     * not host-visible, so its layout is the implementation's — and no initializer, since a workgroup
     * variable cannot have one without an extension. Elements are reached with a one-index access chain.
     */
    private static final class WorkgroupResources {
        private final List<SharedArray> arrays;
        private final Map<SharedArray, Integer> variables = new LinkedHashMap<>();   // identity keys

        private record ArrayKey(Type element, int length) {}

        WorkgroupResources(Builder b, List<SharedArray> arrays) {
            this.arrays = arrays;
            for (SharedArray array : arrays) {
                variables.put(array, b.allocateId());
            }
        }

        List<Integer> interfaceVariables() {
            return new ArrayList<>(variables.values());
        }

        void declare(Builder b, TypeTable types, ConstantTable constants) {
            // Arrays of the same element and length share a pointer type, as they would share a GLSL type.
            Map<ArrayKey, Integer> pointerTypes = new HashMap<>();
            for (SharedArray array : arrays) {
                int pointerType = pointerTypes.computeIfAbsent(new ArrayKey(array.element(), array.length()), k -> {
                    int elementType = types.idOf(k.element());
                    int length = constants.intConst(Type.uint32(), k.length());
                    int arrayType = b.allocateId();
                    b.emit(b.globals, Op.OpTypeArray).id(arrayType).id(elementType).id(length);
                    int pointer = b.allocateId();
                    b.emit(b.globals, Op.OpTypePointer).id(pointer)
                            .enumValue(StorageClass.Workgroup.value()).id(arrayType);
                    return pointer;
                });
                b.emit(b.globals, Op.OpVariable).id(pointerType).id(variables.get(array))
                        .enumValue(StorageClass.Workgroup.value());
            }
        }

        int elementPointer(Builder b, TypeTable types, SharedArray array, int indexId) {
            int pointerType = types.pointerType(StorageClass.Workgroup.value(), array.element());
            int pointer = b.allocateId();
            b.emit(b.functions, Op.OpAccessChain).id(pointerType).id(pointer).id(variables.get(array)).id(indexId);
            return pointer;
        }
    }

    /**
     * Graphics-stage interface: built-in variables (decorated {@code BuiltIn}, e.g. {@code gl_Position} as an
     * Output, {@code gl_VertexIndex} as an Input) and user {@code location}-bound interface variables (Input or
     * Output per their direction). Each is a whole-variable {@code OpLoad}/{@code OpStore} (no access chain),
     * and all appear in the entry point's interface list.
     */
    private static final class InterfaceResources {
        private final List<Builtin> builtins;
        private final List<InterfaceVar> variables;
        private final Map<Builtin, Integer> builtinIds = new LinkedHashMap<>();
        private final Map<InterfaceVar, Integer> variableIds = new LinkedHashMap<>();

        InterfaceResources(Builder b, List<Builtin> builtins, List<InterfaceVar> variables) {
            this.builtins = builtins;
            this.variables = variables;
            for (Builtin builtin : builtins) {
                builtinIds.put(builtin, b.allocateId());
            }
            for (InterfaceVar variable : variables) {
                variableIds.put(variable, b.allocateId());
            }
        }

        int builtinVariable(Builtin builtin) {
            return builtinIds.get(builtin);
        }

        int variable(InterfaceVar variable) {
            return variableIds.get(variable);
        }

        List<Integer> interfaceVariables() {
            List<Integer> ids = new ArrayList<>(builtinIds.values());
            ids.addAll(variableIds.values());
            return ids;
        }

        void declare(Builder b, TypeTable types) {
            for (Builtin builtin : builtins) {
                int storageClass = builtin.isInput() ? StorageClass.Input.value() : StorageClass.Output.value();
                // Resolve the pointer type (which emits OpTypePointer) BEFORE emitting OpVariable, so the type
                // is defined first — `emit(OpVariable).id(pointerType(...))` would invert that order.
                int pointerType = types.pointerType(storageClass, builtin.type());
                int variableId = builtinIds.get(builtin);
                b.emit(b.globals, Op.OpVariable).id(pointerType).id(variableId).enumValue(storageClass);
                b.emit(b.annotations, Op.OpDecorate).id(variableId)
                        .enumValue(Decoration.BuiltIn.value()).enumValue(builtInValue(builtin));
            }
            for (InterfaceVar variable : variables) {
                int storageClass = variable.direction() == InterfaceVar.Direction.INPUT
                        ? StorageClass.Input.value() : StorageClass.Output.value();
                int pointerType = types.pointerType(storageClass, variable.type());
                int variableId = variableIds.get(variable);
                b.emit(b.globals, Op.OpVariable).id(pointerType).id(variableId).enumValue(storageClass);
                b.emit(b.annotations, Op.OpDecorate).id(variableId)
                        .enumValue(Decoration.Location.value()).literal(variable.location());
                if (variable.flat()) {
                    b.emit(b.annotations, Op.OpDecorate).id(variableId).enumValue(Decoration.Flat.value());
                }
            }
        }

        private static int builtInValue(Builtin builtin) {
            return switch (builtin) {
                case POSITION -> BuiltIn.Position.value();
                case VERTEX_INDEX -> BuiltIn.VertexIndex.value();
                case FRAG_DEPTH -> BuiltIn.FragDepth.value();
            };
        }
    }

    /**
     * Combined image+sampler resources (GLSL {@code sampler2D} / {@code samplerCube}). All textures of a given
     * {@link Texture.Kind} share one {@code OpTypeImage}/{@code OpTypeSampledImage}/pointer type (sampled
     * RGBA-float, 2D or cube); each texture gets one {@code UniformConstant} variable decorated with its
     * descriptor set + binding, and is listed in the entry point's interface (SPIR-V >= 1.4).
     */
    private static final class TextureResources {
        private final List<Texture> textures;
        private final Map<Texture, Integer> variableIds = new LinkedHashMap<>();
        private final Map<Texture.Kind, Integer> sampledImageTypeByKind = new LinkedHashMap<>();

        TextureResources(Builder b, List<Texture> textures) {
            this.textures = textures;
            for (Texture texture : textures) {
                variableIds.put(texture, b.allocateId());
            }
        }

        /** The {@code OpTypeSampledImage} id for a kind, loaded before each sample. Valid after {@link #declare}. */
        int sampledImageType(Texture.Kind kind) {
            return sampledImageTypeByKind.get(kind);
        }

        int variable(Texture texture) {
            return variableIds.get(texture);
        }

        List<Integer> interfaceVariables() {
            return new ArrayList<>(variableIds.values());
        }

        void declare(Builder b, TypeTable types) {
            int floatType = types.idOf(Type.float32());
            Map<Texture.Kind, Integer> pointerTypeByKind = new LinkedHashMap<>();
            for (Texture texture : textures) {
                Texture.Kind kind = texture.kind();
                pointerTypeByKind.computeIfAbsent(kind, k -> declareKind(b, floatType, k));
                int variableId = variableIds.get(texture);
                b.emit(b.globals, Op.OpVariable).id(pointerTypeByKind.get(kind)).id(variableId)
                        .enumValue(StorageClass.UniformConstant.value());
                b.emit(b.annotations, Op.OpDecorate).id(variableId)
                        .enumValue(Decoration.DescriptorSet.value()).literal(texture.set());
                b.emit(b.annotations, Op.OpDecorate).id(variableId)
                        .enumValue(Decoration.Binding.value()).literal(texture.binding());
            }
        }

        /** Emits the shared image/sampled-image/pointer types for a kind, returning the pointer-type id. */
        private int declareKind(Builder b, int floatType, Texture.Kind kind) {
            int dim = kind == Texture.Kind.CUBE ? Dim.Cube.value() : Dim._2D.value();
            int imageType = b.allocateId();
            // OpTypeImage: sampled-type, Dim, Depth 0, Arrayed 0, MS 0, Sampled 1 (with a sampler), Unknown fmt.
            b.emit(b.globals, Op.OpTypeImage).id(imageType).id(floatType)
                    .enumValue(dim).literal(0).literal(0).literal(0).literal(1)
                    .enumValue(ImageFormat.Unknown.value());
            int sampledImageType = b.allocateId();
            b.emit(b.globals, Op.OpTypeSampledImage).id(sampledImageType).id(imageType);
            sampledImageTypeByKind.put(kind, sampledImageType);
            int pointerType = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(pointerType)
                    .enumValue(StorageClass.UniformConstant.value()).id(sampledImageType);
            return pointerType;
        }
    }

    /**
     * The module's push-constant block: a {@code Block}-decorated struct of the declared members in the
     * {@code PushConstant} storage class, with std430-style member offsets (matrices also carry
     * {@code ColMajor} + {@code MatrixStride}). Read via {@link Expr.PushConstantRead}.
     */
    private static final class PushConstantResources {
        private final PushConstants block;
        private final int variableId;

        PushConstantResources(Builder b, PushConstants block) {
            this.block = block;
            this.variableId = b.allocateId();
        }

        int variableId() {
            return variableId;
        }

        PushConstants block() {
            return block;
        }

        void declare(Builder b, TypeTable types, ConstantTable constants) {
            List<PushConstants.Member> members = block.members();
            int[] memberTypeIds = members.stream().mapToInt(m -> types.idOf(m.type())).toArray();
            int structType = b.allocateId();
            Instruction struct = b.emit(b.globals, Op.OpTypeStruct).id(structType);
            for (int memberTypeId : memberTypeIds) {
                struct.id(memberTypeId);
            }
            int pointerType = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(pointerType)
                    .enumValue(StorageClass.PushConstant.value()).id(structType);
            b.emit(b.globals, Op.OpVariable).id(pointerType).id(variableId)
                    .enumValue(StorageClass.PushConstant.value());

            b.emit(b.annotations, Op.OpDecorate).id(structType).enumValue(Decoration.Block.value());
            int offset = 0;
            for (int i = 0; i < members.size(); i++) {
                Type type = members.get(i).type();
                offset = align(offset, alignmentOf(type));
                if (type instanceof Type.Matrix matrix) {
                    b.emit(b.annotations, Op.OpMemberDecorate).id(structType).literal(i)
                            .enumValue(Decoration.ColMajor.value());
                    // Same padded-column stride sizeOf assumes, so the two cannot drift apart.
                    b.emit(b.annotations, Op.OpMemberDecorate).id(structType).literal(i)
                            .enumValue(Decoration.MatrixStride.value()).literal(alignmentOf(matrix.column()));
                }
                b.emit(b.annotations, Op.OpMemberDecorate).id(structType).literal(i)
                        .enumValue(Decoration.Offset.value()).literal(offset);
                offset += sizeOf(type);
            }
        }

        private static int align(int offset, int alignment) {
            return (offset + alignment - 1) / alignment * alignment;
        }

        /**
         * std430 byte size of a push-constant member. Component width is honoured, so a 64-bit scalar
         * contributes 8 bytes rather than 4 — getting this wrong shifts the offset of every later member.
         *
         * @throws IllegalArgumentException if the type has no defined push-constant layout
         */
        private static int sizeOf(Type type) {
            return switch (type) {
                case Type.Int i -> i.width() / 8;
                case Type.Float f -> f.width() / 8;
                case Type.Vector v -> v.count() * scalarBytes(v.component());
                // Column-major: each column is padded up to its own alignment (the MatrixStride).
                case Type.Matrix m -> m.columns() * alignmentOf(m.column());
                default -> throw new IllegalArgumentException(
                        "no defined push-constant layout for member type " + type
                                + " (supported: integer, float, vector, and matrix members)");
            };
        }

        /**
         * std430 alignment of a push-constant member.
         *
         * @throws IllegalArgumentException if the type has no defined push-constant layout
         */
        private static int alignmentOf(Type type) {
            return switch (type) {
                case Type.Int i -> i.width() / 8;
                case Type.Float f -> f.width() / 8;
                // vec2 aligns to 2 components; vec3 and vec4 both align to 4.
                case Type.Vector v -> (v.count() == 2 ? 2 : 4) * scalarBytes(v.component());
                case Type.Matrix m -> alignmentOf(m.column());
                default -> throw new IllegalArgumentException(
                        "no defined push-constant layout for member type " + type
                                + " (supported: integer, float, vector, and matrix members)");
            };
        }

        /** Byte width of a scalar component, rejecting anything that is not a numeric scalar. */
        private static int scalarBytes(Type component) {
            return switch (component) {
                case Type.Int i -> i.width() / 8;
                case Type.Float f -> f.width() / 8;
                default -> throw new IllegalArgumentException(
                        "vector component must be an integer or float type, got " + component);
            };
        }
    }

    // --- per-function lowering -------------------------------------------------------------------------

    private static final class FunctionLowering {

        private final Builder b;
        private final TypeTable types;
        private final ConstantTable constants;
        private final OutputBuffer output;
        private final KernelResources kernel;
        private final WorkgroupResources workgroup;
        private final InterfaceResources interfaceResources;
        private final TextureResources textures;
        private final PushConstantResources pushConstants;
        private final Map<Function, Integer> functionIds;
        private final Map<LocalVar, Integer> variablePointers = new IdentityHashMap<>();
        private final List<Integer> parameterIds = new ArrayList<>();
        private final Map<BuiltIn, Integer> builtinValues = new LinkedHashMap<>(); // loaded in the entry block
        private boolean terminated;    // whether the current block already has a terminator (e.g. early return)
        private SourceSpan statementSpan; // where the statement being lowered was written, if anywhere

        FunctionLowering(Builder b, TypeTable types, ConstantTable constants, OutputBuffer output,
                KernelResources kernel, WorkgroupResources workgroup, InterfaceResources interfaceResources,
                TextureResources textures, PushConstantResources pushConstants, Map<Function, Integer> functionIds) {
            this.b = b;
            this.types = types;
            this.constants = constants;
            this.output = output;
            this.kernel = kernel;
            this.workgroup = workgroup;
            this.interfaceResources = interfaceResources;
            this.textures = textures;
            this.pushConstants = pushConstants;
            this.functionIds = functionIds;
        }

        void emit(Function function, int functionId) {
            int functionTypeId = types.idOf(function.signature());
            int returnTypeId = types.idOf(function.signature().returnType());

            b.emit(b.functions, Op.OpFunction)
                    .id(returnTypeId).id(functionId)
                    .enumValue(FunctionControl.None.value()).id(functionTypeId);
            for (Type parameterType : function.signature().parameterTypes()) {
                int parameterId = b.allocateId();
                b.emit(b.functions, Op.OpFunctionParameter).id(types.idOf(parameterType)).id(parameterId);
                parameterIds.add(parameterId);
            }

            b.emit(b.functions, Op.OpLabel).id(b.allocateId()); // entry block
            for (LocalVar variable : collectVariables(function.body())) {
                int pointerType = types.pointerType(StorageClass.Function.value(), variable.type());
                int pointerId = b.allocateId();
                b.emit(b.functions, Op.OpVariable).id(pointerType).id(pointerId)
                        .enumValue(StorageClass.Function.value());
                variablePointers.put(variable, pointerId);
            }

            // Load the invocation-index builtins in the entry block (it dominates all others) so the cached ids
            // are usable everywhere — a lazy load at first use can land in a branch/loop that doesn't dominate
            // later uses (e.g. code after a loop that contained the first reference).
            if (kernel != null) {
                for (BuiltIn builtin : kernel.builtins()) {
                    builtinValues.put(builtin, kernel.loadBuiltin(b, types, builtin));
                }
            }

            terminated = false;
            lowerRegion(function.body());
            if (!terminated) {
                // Fall-through off the end: void returns implicitly; a non-void body that fails to return is
                // ill-formed, but keep the block well-formed (every block needs a terminator) with Unreachable.
                b.emit(b.functions, function.signature().returnType() instanceof Type.Void
                        ? Op.OpReturn : Op.OpUnreachable);
            }
            b.emit(b.functions, Op.OpFunctionEnd);
        }

        private void lowerRegion(Region region) {
            for (int i = 0; i < region.statements().size(); i++) {
                if (terminated) {
                    break; // statements after a return in the same block are unreachable
                }
                line(region.span(i));
                lowerStatement(region.statements().get(i));
            }
        }

        /**
         * Says the instructions that follow were written at {@code span}: an {@code OpLine}, or an {@code OpNoLine}
         * for a statement that has no span after one that had, so that nothing written by a pass is put on a line
         * of the source. An {@code OpLine} lasts to the end of its block, so a statement that opens blocks of its
         * own and computes in them (a loop's condition) says it again there.
         */
        private void line(SourceSpan span) {
            if (span != null) {
                b.emit(b.functions, Op.OpLine).id(b.file(span.file())).literal(span.line()).literal(span.column());
            } else if (statementSpan != null) {
                b.emit(b.functions, Op.OpNoLine);
            }
            statementSpan = span;
        }

        private void lowerStatement(Statement statement) {
            switch (statement) {
                case Statement.ReturnVoid ignored -> {
                    b.emit(b.functions, Op.OpReturn);
                    terminated = true;
                }
                case Statement.Discard ignored -> {
                    b.emit(b.functions, Op.OpKill);
                    terminated = true;
                }
                case Statement.Return r -> {
                    // Lower the value (which emits its instructions) BEFORE emitting OpReturnValue, so the
                    // returned id is defined first — `emit(op).id(lowerExpr(...))` would invert that order.
                    int value = lowerExpr(r.value());
                    b.emit(b.functions, Op.OpReturnValue).id(value);
                    terminated = true;
                }
                case Statement.StoreResult s -> output.store(b, lowerExpr(s.value()));
                case Statement.BufferStore s -> {
                    int index = lowerExpr(s.index());
                    int value = lowerExpr(s.value());
                    kernel.storeElement(b, types, s.buffer(), index, value);
                }
                case Statement.AtomicUpdate s -> {
                    int index = lowerExpr(s.index());
                    int value = lowerExpr(s.value());
                    int pointer = kernel.elementPointer(b, s.buffer(), index);
                    int old = b.allocateId();
                    b.emit(b.functions, atomicOp(s.op(), s.buffer().element()))
                            .id(types.idOf(s.buffer().element())).id(old).id(pointer)
                            .id(deviceScope()).id(relaxed()).id(value);
                    if (s.previous() != null) {
                        store(s.previous(), old);
                    }
                }
                case Statement.AtomicCompareExchange s -> {
                    int index = lowerExpr(s.index());
                    int expected = lowerExpr(s.expected());
                    int desired = lowerExpr(s.desired());
                    int pointer = kernel.elementPointer(b, s.buffer(), index);
                    int old = b.allocateId();
                    // Operand order is SPIR-V's: the value to write comes before the comparator.
                    b.emit(b.functions, Op.OpAtomicCompareExchange)
                            .id(types.idOf(s.buffer().element())).id(old).id(pointer)
                            .id(deviceScope()).id(relaxed()).id(relaxed()).id(desired).id(expected);
                    store(s.previous(), old);
                }
                case Statement.SharedStore s -> {
                    int index = lowerExpr(s.index());
                    int value = lowerExpr(s.value());
                    int pointer = workgroup.elementPointer(b, types, s.array(), index);
                    b.emit(b.functions, Op.OpStore).id(pointer).id(value);
                }
                case Statement.SharedAtomicUpdate s -> {
                    int index = lowerExpr(s.index());
                    int value = lowerExpr(s.value());
                    int pointer = workgroup.elementPointer(b, types, s.array(), index);
                    int old = b.allocateId();
                    b.emit(b.functions, atomicOp(s.op(), s.array().element()))
                            .id(types.idOf(s.array().element())).id(old).id(pointer)
                            .id(workgroupScope()).id(relaxed()).id(value);
                    if (s.previous() != null) {
                        store(s.previous(), old);
                    }
                }
                case Statement.SharedAtomicCompareExchange s -> {
                    int index = lowerExpr(s.index());
                    int expected = lowerExpr(s.expected());
                    int desired = lowerExpr(s.desired());
                    int pointer = workgroup.elementPointer(b, types, s.array(), index);
                    int old = b.allocateId();
                    b.emit(b.functions, Op.OpAtomicCompareExchange)
                            .id(types.idOf(s.array().element())).id(old).id(pointer)
                            .id(workgroupScope()).id(relaxed()).id(relaxed()).id(desired).id(expected);
                    store(s.previous(), old);
                }
                case Statement.Barrier ignored -> b.emit(b.functions, Op.OpControlBarrier)
                        .id(workgroupScope()).id(workgroupScope())
                        .id(constants.intConst(Type.uint32(), BARRIER_SEMANTICS));
                case Statement.SubgroupArithmetic s -> {
                    int value = lowerExpr(s.value());
                    int result = b.allocateId();
                    b.emit(b.functions, subgroupOp(s.op(), s.value().type()))
                            .id(types.idOf(s.result().type())).id(result).id(subgroupScope())
                            .enumValue(groupOperation(s.scan())).id(value);
                    store(s.result(), result);
                }
                case Statement.SubgroupShuffle s -> {
                    int value = lowerExpr(s.value());
                    int lane = asUnsigned(s.lane());
                    int result = b.allocateId();
                    Op op = switch (s.kind()) {
                        case INDEX -> Op.OpGroupNonUniformShuffle;
                        case XOR -> Op.OpGroupNonUniformShuffleXor;
                        case UP -> Op.OpGroupNonUniformShuffleUp;
                        case DOWN -> Op.OpGroupNonUniformShuffleDown;
                    };
                    b.emit(b.functions, op).id(types.idOf(s.result().type())).id(result).id(subgroupScope())
                            .id(value).id(lane);
                    store(s.result(), result);
                }
                case Statement.SubgroupVote s -> {
                    int value = lowerExpr(s.value());
                    int result = b.allocateId();
                    Op op = switch (s.kind()) {
                        case ALL -> Op.OpGroupNonUniformAll;
                        case ANY -> Op.OpGroupNonUniformAny;
                        case ALL_EQUAL -> Op.OpGroupNonUniformAllEqual;
                    };
                    b.emit(b.functions, op).id(types.idOf(Type.BOOL)).id(result).id(subgroupScope()).id(value);
                    store(s.result(), result);
                }
                case Statement.BuiltinWrite s -> {
                    int value = lowerExpr(s.value());
                    b.emit(b.functions, Op.OpStore).id(interfaceResources.builtinVariable(s.builtin())).id(value);
                }
                case Statement.InterfaceWrite s -> {
                    int value = lowerExpr(s.value());
                    b.emit(b.functions, Op.OpStore).id(interfaceResources.variable(s.variable())).id(value);
                }
                case Statement.DeclareVar d -> store(d.variable(), lowerExpr(d.initializer()));
                case Statement.Assign a -> store(a.variable(), lowerExpr(a.value()));
                case Statement.AssignElement a -> {
                    int pointer = accessChain(a.variable(), a.path());
                    int value = lowerExpr(a.value());
                    b.emit(b.functions, Op.OpStore).id(pointer).id(value);
                }
                case Statement.If f -> lowerIf(f);
                case Statement.While w -> lowerWhile(w);
            }
        }

        private void store(LocalVar variable, int valueId) {
            b.emit(b.functions, Op.OpStore).id(variablePointers.get(variable)).id(valueId);
        }

        /** A pointer to {@code variable.path}: struct members by constant index, array elements by any index. */
        private int accessChain(LocalVar variable, List<Expr> path) {
            int[] indices = path.stream().mapToInt(this::lowerExpr).toArray();
            int pointerType = types.pointerType(StorageClass.Function.value(), Expr.elementType(variable, path));
            int result = b.allocateId();
            Instruction chain = b.emit(b.functions, Op.OpAccessChain)
                    .id(pointerType).id(result).id(variablePointers.get(variable));
            for (int index : indices) {
                chain.id(index);
            }
            return result;
        }

        private int deviceScope() {
            return constants.intConst(Type.uint32(), Scope.Device.value());
        }

        private int workgroupScope() {
            return constants.intConst(Type.uint32(), WORKGROUP_SCOPE);
        }

        private int subgroupScope() {
            return constants.intConst(Type.uint32(), SUBGROUP_SCOPE);
        }

        /** A 32-bit integer operand as the {@code uint} a shuffle's lane or delta must be. */
        private int asUnsigned(Expr value) {
            int id = lowerExpr(value);
            if (!((Type.Int) value.type()).signed()) {
                return id;
            }
            int casted = b.allocateId();
            b.emit(b.functions, Op.OpBitcast).id(types.idOf(Type.uint32())).id(casted).id(id);
            return casted;
        }

        private static int groupOperation(Statement.SubgroupArithmetic.Scan scan) {
            return switch (scan) {
                case REDUCE -> GroupOperation.Reduce.value();
                case INCLUSIVE -> GroupOperation.InclusiveScan.value();
                case EXCLUSIVE -> GroupOperation.ExclusiveScan.value();
            };
        }

        /** The instruction for {@code op} on {@code type}; {@link SubgroupOp#definedOn} has vetted the pair. */
        private static Op subgroupOp(SubgroupOp op, Type type) {
            if (type instanceof Type.Float) {
                return switch (op) {
                    case ADD -> Op.OpGroupNonUniformFAdd;
                    case MUL -> Op.OpGroupNonUniformFMul;
                    case MIN -> Op.OpGroupNonUniformFMin;
                    case MAX -> Op.OpGroupNonUniformFMax;
                    case AND, OR, XOR -> throw new IllegalStateException("subgroup " + op + " on a float");
                };
            }
            boolean signed = ((Type.Int) type).signed();
            return switch (op) {
                case ADD -> Op.OpGroupNonUniformIAdd;
                case MUL -> Op.OpGroupNonUniformIMul;
                case MIN -> signed ? Op.OpGroupNonUniformSMin : Op.OpGroupNonUniformUMin;
                case MAX -> signed ? Op.OpGroupNonUniformSMax : Op.OpGroupNonUniformUMax;
                case AND -> Op.OpGroupNonUniformBitwiseAnd;
                case OR -> Op.OpGroupNonUniformBitwiseOr;
                case XOR -> Op.OpGroupNonUniformBitwiseXor;
            };
        }

        private int relaxed() {
            return constants.intConst(Type.uint32(), MemorySemantics.Relaxed.value());
        }

        /** The instruction for {@code op} on {@code element}; {@link AtomicOp#definedOn} has already vetted the pair. */
        private static Op atomicOp(AtomicOp op, Type element) {
            if (element instanceof Type.Float) {
                return switch (op) {
                    case ADD -> Op.OpAtomicFAddEXT;
                    case MIN -> Op.OpAtomicFMinEXT;
                    case MAX -> Op.OpAtomicFMaxEXT;
                    case EXCHANGE -> Op.OpAtomicExchange;
                    case SUB, AND, OR, XOR -> throw new IllegalStateException("atomic " + op + " on a float");
                };
            }
            boolean signed = ((Type.Int) element).signed();
            return switch (op) {
                case ADD -> Op.OpAtomicIAdd;
                case SUB -> Op.OpAtomicISub;
                case MIN -> signed ? Op.OpAtomicSMin : Op.OpAtomicUMin;
                case MAX -> signed ? Op.OpAtomicSMax : Op.OpAtomicUMax;
                case AND -> Op.OpAtomicAnd;
                case OR -> Op.OpAtomicOr;
                case XOR -> Op.OpAtomicXor;
                case EXCHANGE -> Op.OpAtomicExchange;
            };
        }

        /** An invocation-index builtin's x component, loaded once in the entry block (as a signed int). */
        private int builtin(BuiltIn builtin) {
            return builtinValues.get(builtin);
        }

        private void lowerIf(Statement.If statement) {
            int condition = lowerExpr(statement.condition());
            boolean hasElse = !statement.elseRegion().statements().isEmpty();
            int thenLabel = b.allocateId();
            int mergeLabel = b.allocateId();
            int elseLabel = hasElse ? b.allocateId() : mergeLabel;

            b.emit(b.functions, Op.OpSelectionMerge).id(mergeLabel).enumValue(SelectionControl.None.value());
            b.emit(b.functions, Op.OpBranchConditional).id(condition).id(thenLabel).id(elseLabel);

            b.emit(b.functions, Op.OpLabel).id(thenLabel);
            terminated = false;
            lowerRegion(statement.thenRegion());
            if (!terminated) {
                b.emit(b.functions, Op.OpBranch).id(mergeLabel); // skipped if the branch returned early
            }
            boolean thenTerminated = terminated;

            // Without an else, the false edge of the conditional reaches the merge directly, so that path
            // always falls through.
            boolean elseTerminated = false;
            if (hasElse) {
                b.emit(b.functions, Op.OpLabel).id(elseLabel);
                terminated = false;
                lowerRegion(statement.elseRegion());
                if (!terminated) {
                    b.emit(b.functions, Op.OpBranch).id(mergeLabel);
                }
                elseTerminated = terminated;
            }

            b.emit(b.functions, Op.OpLabel).id(mergeLabel);
            if (thenTerminated && elseTerminated) {
                // Both arms returned, so the merge block has no predecessors; it must still exist (named by
                // OpSelectionMerge) and carry a terminator.
                b.emit(b.functions, Op.OpUnreachable);
                terminated = true;
            } else {
                terminated = false;
            }
        }

        private void lowerWhile(Statement.While statement) {
            SourceSpan at = statementSpan;
            int headerLabel = b.allocateId();
            int checkLabel = b.allocateId();
            int bodyLabel = b.allocateId();
            int continueLabel = b.allocateId();
            int mergeLabel = b.allocateId();

            b.emit(b.functions, Op.OpBranch).id(headerLabel);
            b.emit(b.functions, Op.OpLabel).id(headerLabel);
            b.emit(b.functions, Op.OpLoopMerge).id(mergeLabel).id(continueLabel).enumValue(LoopControl.None.value());
            b.emit(b.functions, Op.OpBranch).id(checkLabel);

            b.emit(b.functions, Op.OpLabel).id(checkLabel);
            terminated = false;
            if (at != null) {
                line(at);
            }
            int condition = lowerExpr(statement.condition());
            b.emit(b.functions, Op.OpBranchConditional).id(condition).id(bodyLabel).id(mergeLabel);

            b.emit(b.functions, Op.OpLabel).id(bodyLabel);
            terminated = false;
            lowerRegion(statement.body());
            if (!terminated) {
                b.emit(b.functions, Op.OpBranch).id(continueLabel); // skipped if the body returned early
            }

            b.emit(b.functions, Op.OpLabel).id(continueLabel);
            b.emit(b.functions, Op.OpBranch).id(headerLabel);

            b.emit(b.functions, Op.OpLabel).id(mergeLabel);
            terminated = false; // the loop's false edge always reaches the merge
        }

        private int lowerExpr(Expr expr) {
            return switch (expr) {
                case Expr.ConstInt c -> constants.intConst(c.type(), c.value());
                case Expr.ConstFloat c -> constants.floatConst(c.type(), c.value());
                case Expr.ConstBool c -> constants.boolConst(c.value());
                case Expr.Read r -> {
                    int resultType = types.idOf(r.variable().type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpLoad).id(resultType).id(result).id(variablePointers.get(r.variable()));
                    yield result;
                }
                case Expr.InvocationId ignored -> builtin(BuiltIn.GlobalInvocationId);
                case Expr.LocalInvocationId ignored -> builtin(BuiltIn.LocalInvocationId);
                case Expr.WorkgroupId ignored -> builtin(BuiltIn.WorkgroupId);
                case Expr.SubgroupInvocationId ignored -> builtin(BuiltIn.SubgroupLocalInvocationId);
                case Expr.SubgroupSize ignored -> builtin(BuiltIn.SubgroupSize);
                case Expr.InvocationCount ignored -> lowerPushConstantRead(pushConstants.block().read(0));
                case Expr.SharedLoad l -> {
                    int index = lowerExpr(l.index());
                    int pointer = workgroup.elementPointer(b, types, l.array(), index);
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpLoad).id(types.idOf(l.array().element())).id(result).id(pointer);
                    yield result;
                }
                case Expr.BufferLoad l -> {
                    int index = lowerExpr(l.index());
                    yield kernel.loadElement(b, types, l.buffer(), index);
                }
                case Expr.BuiltinRead r -> {
                    int resultType = types.idOf(r.builtin().type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpLoad).id(resultType).id(result)
                            .id(interfaceResources.builtinVariable(r.builtin()));
                    yield result;
                }
                case Expr.InterfaceRead r -> {
                    int resultType = types.idOf(r.variable().type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpLoad).id(resultType).id(result)
                            .id(interfaceResources.variable(r.variable()));
                    yield result;
                }
                case Expr.Binary bin -> lowerBinary(bin);
                case Expr.VectorConstruct vc -> {
                    int resultType = types.idOf(vc.type());
                    int[] componentIds = vc.components().stream().mapToInt(this::lowerExpr).toArray();
                    int result = b.allocateId();
                    Instruction instruction = b.emit(b.functions, Op.OpCompositeConstruct).id(resultType).id(result);
                    for (int componentId : componentIds) {
                        instruction.id(componentId);
                    }
                    yield result;
                }
                case Expr.VectorExtract ve -> {
                    int resultType = types.idOf(ve.type());
                    int composite = lowerExpr(ve.vector());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpCompositeExtract)
                            .id(resultType).id(result).id(composite).literal(ve.index());
                    yield result;
                }
                case Expr.Composite c -> {
                    int resultType = types.idOf(c.type());
                    int[] partIds = c.parts().stream().mapToInt(this::lowerExpr).toArray();
                    int result = b.allocateId();
                    Instruction instruction = b.emit(b.functions, Op.OpCompositeConstruct).id(resultType).id(result);
                    for (int partId : partIds) {
                        instruction.id(partId);
                    }
                    yield result;
                }
                case Expr.Extract x -> {
                    int composite = lowerExpr(x.composite());
                    int resultType = types.idOf(x.type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpCompositeExtract)
                            .id(resultType).id(result).id(composite).literal(x.index());
                    yield result;
                }
                case Expr.Zero z -> constants.nullConst(z.type());
                case Expr.ReadElement r -> {
                    int pointer = accessChain(r.variable(), r.path());
                    int resultType = types.idOf(r.type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpLoad).id(resultType).id(result).id(pointer);
                    yield result;
                }
                case Expr.Bitcast bc -> {
                    // Lower the operand (emitting its instructions) before OpBitcast, so the source id is
                    // defined first — see the emit-order note on Statement.Return.
                    int operand = lowerExpr(bc.operand());
                    int resultType = types.idOf(bc.type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpBitcast).id(resultType).id(result).id(operand);
                    yield result;
                }
                case Expr.Convert cv -> {
                    int operand = lowerExpr(cv.operand());
                    int resultType = types.idOf(cv.type());
                    int result = b.allocateId();
                    b.emit(b.functions, selectConvertOp(cv.operand().type(), cv.type()))
                            .id(resultType).id(result).id(operand);
                    yield result;
                }
                case Expr.Unary u -> {
                    int operand = lowerExpr(u.operand());
                    int resultType = types.idOf(u.type());
                    int result = b.allocateId();
                    if (u.op() == UnaryOp.HIGHEST_BIT || u.op() == UnaryOp.LOWEST_BIT) {
                        // FindUMsb for signed operands too: FindSMsb looks for a negative number's highest 0.
                        b.emit(b.functions, Op.OpExtInst).id(resultType).id(result).id(b.glslStd450())
                                .literal(u.op() == UnaryOp.HIGHEST_BIT ? 75 : 73).id(operand);
                        yield result;
                    }
                    b.emit(b.functions, selectUnaryOp(u.op(), u.operand().type()))
                            .id(resultType).id(result).id(operand);
                    yield result;
                }
                case Expr.Select sel -> {
                    // All three before the OpSelect, in the order the CPU backend evaluates them.
                    int condition = lowerExpr(sel.condition());
                    int ifTrue = lowerExpr(sel.ifTrue());
                    int ifFalse = lowerExpr(sel.ifFalse());
                    int resultType = types.idOf(sel.type());
                    int result = b.allocateId();
                    b.emit(b.functions, Op.OpSelect).id(resultType).id(result).id(condition).id(ifTrue).id(ifFalse);
                    yield result;
                }
                case Expr.Param p -> parameterIds.get(p.index());
                case Expr.Call c -> {
                    int resultType = types.idOf(c.type());
                    int[] argumentIds = c.arguments().stream().mapToInt(this::lowerExpr).toArray();
                    int result = b.allocateId();
                    Instruction instruction = b.emit(b.functions, Op.OpFunctionCall)
                            .id(resultType).id(result).id(functionIds.get(c.callee()));
                    for (int argumentId : argumentIds) {
                        instruction.id(argumentId);
                    }
                    yield result;
                }
                case Expr.MathCall mc -> lowerMathCall(mc);
                case Expr.SampleTexture s -> lowerSampleTexture(s);
                case Expr.PushConstantRead r -> lowerPushConstantRead(r);
                case Expr.MatrixTimesVector m -> lowerMatrixTimesVector(m);
            };
        }

        /** Reads a push-constant member: access-chain into the block by member index, then load. */
        private int lowerPushConstantRead(Expr.PushConstantRead read) {
            int memberType = types.idOf(read.type());
            int pointerType = types.pointerType(StorageClass.PushConstant.value(), read.type());
            int memberIndex = constants.intConst(Type.int32(), read.member());
            int pointer = b.allocateId();
            b.emit(b.functions, Op.OpAccessChain).id(pointerType).id(pointer)
                    .id(pushConstants.variableId()).id(memberIndex);
            int result = b.allocateId();
            b.emit(b.functions, Op.OpLoad).id(memberType).id(result).id(pointer);
            return result;
        }

        private int lowerMatrixTimesVector(Expr.MatrixTimesVector mul) {
            int matrix = lowerExpr(mul.matrix());
            int vector = lowerExpr(mul.vector());
            int resultType = types.idOf(mul.type());
            int result = b.allocateId();
            b.emit(b.functions, Op.OpMatrixTimesVector).id(resultType).id(result).id(matrix).id(vector);
            return result;
        }

        /** Loads the combined image+sampler and samples it (implicit LOD) at the coordinate. */
        private int lowerSampleTexture(Expr.SampleTexture sample) {
            int coordinate = lowerExpr(sample.uv());   // lower the coordinate before emitting the load/sample
            int lod = sample.lod() == null ? -1 : lowerExpr(sample.lod());
            int loaded = b.allocateId();
            b.emit(b.functions, Op.OpLoad)
                    .id(textures.sampledImageType(sample.texture().kind())).id(loaded)
                    .id(textures.variable(sample.texture()));
            int resultType = types.idOf(sample.type());
            int result = b.allocateId();
            if (lod < 0) {
                b.emit(b.functions, Op.OpImageSampleImplicitLod).id(resultType).id(result).id(loaded).id(coordinate);
            } else {
                // Image operands: the Lod bit (0x2), then the level.
                b.emit(b.functions, Op.OpImageSampleExplicitLod).id(resultType).id(result).id(loaded).id(coordinate)
                        .literal(0x2).id(lod);
            }
            return result;
        }

        /** Lowers a math intrinsic to {@code OpDot} or a {@code GLSL.std.450} {@code OpExtInst}. */
        private int lowerMathCall(Expr.MathCall call) {
            int resultType = types.idOf(call.type());
            // Lower the arguments first, then emit the op — emitting first would place it before its operands.
            int[] argIds = call.args().stream().mapToInt(this::lowerExpr).toArray();
            int result = b.allocateId();
            Instruction instruction = call.fn() == MathFn.DOT
                    ? b.emit(b.functions, Op.OpDot).id(resultType).id(result)
                    : b.emit(b.functions, Op.OpExtInst).id(resultType).id(result)
                            .id(b.glslStd450()).literal(glslStd450Number(call.fn()));
            for (int argId : argIds) {
                instruction.id(argId);
            }
            return result;
        }

        /** GLSL.std.450 extended-instruction numbers (float variants); {@code DOT} is the core {@code OpDot}. */
        private static int glslStd450Number(MathFn fn) {
            return switch (fn) {
                // Geometric.
                case LENGTH -> 66;
                case DISTANCE -> 67;
                case CROSS -> 68;
                case NORMALIZE -> 69;
                case FACE_FORWARD -> 70;
                case REFLECT -> 71;
                case REFRACT -> 72;
                // Common elementwise (float variants).
                case POW -> 26;
                case SQRT -> 31;
                case INVERSE_SQRT -> 32;
                case ABS -> 4;          // FAbs
                case SIGN -> 6;         // FSign
                case MIN -> 37;         // FMin
                case MAX -> 40;         // FMax
                case CLAMP -> 43;       // FClamp
                case MIX -> 46;         // FMix
                case STEP -> 48;
                case SMOOTHSTEP -> 49;  // SmoothStep
                case FMA -> 50;         // Fma
                // Exponential / logarithmic.
                case EXP -> 27;
                case LOG -> 28;
                case EXP2 -> 29;
                case LOG2 -> 30;
                // Trigonometric.
                case SIN -> 13;
                case COS -> 14;
                case TAN -> 15;
                case ASIN -> 16;
                case ACOS -> 17;
                case ATAN -> 18;
                case ATAN2 -> 25;       // Atan2
                case RADIANS -> 11;
                case DEGREES -> 12;
                // Hyperbolic.
                case SINH -> 19;
                case COSH -> 20;
                case TANH -> 21;
                case ASINH -> 22;
                case ACOSH -> 23;
                case ATANH -> 24;
                // Rounding.
                case ROUND -> 1;
                case ROUND_EVEN -> 2;   // RoundEven
                case TRUNC -> 3;
                case FLOOR -> 8;
                case CEIL -> 9;
                case FRACT -> 10;
                case DOT -> throw new IllegalArgumentException("DOT lowers to OpDot, not a GLSL.std.450 instruction");
            };
        }

        private int lowerBinary(Expr.Binary binary) {
            int lhs = lowerExpr(binary.lhs());
            boolean shift = binary.op() == BinaryOp.SHIFT_LEFT || binary.op() == BinaryOp.SHIFT_RIGHT;
            int rhs = shift ? lowerShiftAmount(binary.rhs(), binary.lhs().type()) : lowerExpr(binary.rhs());
            int resultType = types.idOf(binary.type());
            if (binary.op() == BinaryOp.MOD && isSignedInt(binary.lhs().type())) {
                return lowerSignedRemainder(resultType, lhs, rhs);
            }
            switch (binary.op()) {
                case MUL_HIGH -> {
                    return lowerHighWord(isSignedInt(binary.type()) ? Op.OpSMulExtended : Op.OpUMulExtended,
                            binary.type(), lhs, rhs);
                }
                case ADD_CARRY -> {
                    return lowerHighWord(Op.OpIAddCarry, binary.type(), lhs, rhs);
                }
                case SUB_BORROW -> {
                    return lowerHighWord(Op.OpISubBorrow, binary.type(), lhs, rhs);
                }
                default -> { }
            }
            int result = b.allocateId();
            b.emit(b.functions, selectOp(binary.op(), binary.lhs().type()))
                    .id(resultType).id(result).id(lhs).id(rhs);
            return result;
        }

        /**
         * The second member of an instruction that yields a {low, high} pair. The low one is what the plain operation
         * gives, so core asks for the two separately and a driver is left to join them.
         */
        private int lowerHighWord(Op op, Type type, int lhs, int rhs) {
            int pair = b.allocateId();
            b.emit(b.functions, op).id(types.pairOf(type)).id(pair).id(lhs).id(rhs);
            int result = b.allocateId();
            b.emit(b.functions, Op.OpCompositeExtract).id(types.idOf(type)).id(result).id(pair).literal(1);
            return result;
        }

        /**
         * Signed {@code MOD}: the truncated remainder, {@code a - (a / b) * b} with {@code OpSDiv}, which has the
         * dividend's sign as Java's {@code %} has. Not {@code OpSRem}, though that is the same thing in SPIR-V: Vulkan
         * makes {@code OpSRem} and {@code OpSMod} poison when either operand is negative (unless
         * {@code maintenance8} is enabled), and an RTX really does give {@code -1 % 3} as 0. {@code OpSDiv} has no
         * such exception. Componentwise for vectors, as each instruction is.
         */
        private int lowerSignedRemainder(int resultType, int lhs, int rhs) {
            int quotient = b.allocateId();
            b.emit(b.functions, Op.OpSDiv).id(resultType).id(quotient).id(lhs).id(rhs);
            int product = b.allocateId();
            b.emit(b.functions, Op.OpIMul).id(resultType).id(product).id(quotient).id(rhs);
            int result = b.allocateId();
            b.emit(b.functions, Op.OpISub).id(resultType).id(result).id(lhs).id(product);
            return result;
        }

        /**
         * A shift's amount, masked to the low bits that the shifted operand's width can use: {@code amount & (width -
         * 1)}, as {@link BinaryOp#SHIFT_LEFT} defines it and Java's shifts compute. SPIR-V leaves a shift by the width
         * or more undefined, so the mask is emitted rather than left to the hardware. A constant amount is masked here
         * and costs nothing; any other is one {@code OpBitwiseAnd}, componentwise for a vector.
         */
        private int lowerShiftAmount(Expr amount, Type shiftedType) {
            Type shifted = shiftedType instanceof Type.Vector v ? v.component() : shiftedType;
            long mask = ((Type.Int) shifted).width() - 1;
            if (amount instanceof Expr.ConstInt c) {
                return lowerExpr(new Expr.ConstInt(c.type(), c.value() & mask));
            }
            Type amountType = amount.type();
            Expr maskExpr = amountType instanceof Type.Vector v
                    ? new Expr.VectorConstruct(v, Collections.nCopies(v.count(),
                            new Expr.ConstInt((Type.Int) v.component(), mask)))
                    : new Expr.ConstInt((Type.Int) amountType, mask);
            return lowerExpr(new Expr.Binary(BinaryOp.BIT_AND, amount, maskExpr));
        }

        private static boolean isSignedInt(Type operandType) {
            Type element = operandType instanceof Type.Vector v ? v.component() : operandType;
            return element instanceof Type.Int i && i.signed();
        }

        private static Op selectOp(BinaryOp op, Type operandType) {
            // For vector operands, the opcode is chosen by the component type (the op is componentwise).
            Type element = operandType instanceof Type.Vector v ? v.component() : operandType;
            boolean isFloat = element instanceof Type.Float;
            boolean signed = !(element instanceof Type.Int i) || i.signed();
            return switch (op) {
                case ADD -> isFloat ? Op.OpFAdd : Op.OpIAdd;
                case SUB -> isFloat ? Op.OpFSub : Op.OpISub;
                case MUL -> isFloat ? Op.OpFMul : Op.OpIMul;
                case DIV -> isFloat ? Op.OpFDiv : (signed ? Op.OpSDiv : Op.OpUDiv);
                case MOD -> {
                    if (!isFloat && signed) {
                        throw new IllegalArgumentException("signed MOD lowers to a sequence, never OpSRem: "
                                + "see lowerSignedRemainder");
                    }
                    yield isFloat ? Op.OpFRem : Op.OpUMod;
                }
                case MUL_HIGH, ADD_CARRY, SUB_BORROW ->
                        throw new IllegalArgumentException(op + " lowers to a pair: see lowerHighWord");
                case BIT_AND -> Op.OpBitwiseAnd;
                case BIT_OR -> Op.OpBitwiseOr;
                case BIT_XOR -> Op.OpBitwiseXor;
                case SHIFT_LEFT -> Op.OpShiftLeftLogical;
                case SHIFT_RIGHT -> signed ? Op.OpShiftRightArithmetic : Op.OpShiftRightLogical;
                case LESS_THAN -> isFloat ? Op.OpFOrdLessThan : (signed ? Op.OpSLessThan : Op.OpULessThan);
                case GREATER_THAN ->
                        isFloat ? Op.OpFOrdGreaterThan : (signed ? Op.OpSGreaterThan : Op.OpUGreaterThan);
                case EQUAL -> isFloat ? Op.OpFOrdEqual : Op.OpIEqual;
                case LOGICAL_AND -> Op.OpLogicalAnd;
                case LOGICAL_OR -> Op.OpLogicalOr;
            };
        }

        /**
         * Numeric conversion opcode, by source and target domain:
         * <ul>
         *   <li>int→int — width change: {@code OpSConvert}/{@code OpUConvert} (SPIR-V ties the opcode, and so
         *       the sign- vs zero-extension on widening, to the <em>result</em> type's signedness; flip
         *       signedness at the same width with {@link Expr.Bitcast} instead);</li>
         *   <li>int→float — {@code OpConvertSToF}/{@code OpConvertUToF}, interpreting the source by its own
         *       signedness;</li>
         *   <li>float→int — {@code OpConvertFToS}/{@code OpConvertFToU} (round toward zero), by target sign;</li>
         *   <li>float→float — {@code OpFConvert} (width change).</li>
         * </ul>
         */
        private static Op selectConvertOp(Type sourceType, Type targetType) {
            Type source = sourceType instanceof Type.Vector v ? v.component() : sourceType;
            Type target = targetType instanceof Type.Vector v ? v.component() : targetType;
            boolean sourceFloat = source instanceof Type.Float;
            boolean targetFloat = target instanceof Type.Float;
            if (!sourceFloat && !targetFloat) {
                return signedInt(target) ? Op.OpSConvert : Op.OpUConvert;
            }
            if (!sourceFloat) {
                return signedInt(source) ? Op.OpConvertSToF : Op.OpConvertUToF;
            }
            if (!targetFloat) {
                return signedInt(target) ? Op.OpConvertFToS : Op.OpConvertFToU;
            }
            return Op.OpFConvert;
        }

        private static boolean signedInt(Type type) {
            return !(type instanceof Type.Int i) || i.signed();
        }

        private static Op selectUnaryOp(UnaryOp op, Type operandType) {
            Type element = operandType instanceof Type.Vector v ? v.component() : operandType;
            boolean isFloat = element instanceof Type.Float;
            return switch (op) {
                case NEGATE -> isFloat ? Op.OpFNegate : Op.OpSNegate;
                case NOT -> Op.OpNot;
                case LOGICAL_NOT -> Op.OpLogicalNot;
                case BIT_COUNT -> Op.OpBitCount;
                case HIGHEST_BIT, LOWEST_BIT ->
                        throw new IllegalArgumentException(op + " lowers to a GLSL.std.450 instruction");
            };
        }

        private static List<LocalVar> collectVariables(Region region) {
            List<LocalVar> variables = new ArrayList<>();
            collectVariables(region, variables);
            return variables;
        }

        private static void collectVariables(Region region, List<LocalVar> out) {
            for (Statement statement : region.statements()) {
                switch (statement) {
                    case Statement.DeclareVar d -> out.add(d.variable());
                    case Statement.AtomicUpdate s -> {
                        if (s.previous() != null) {
                            addOnce(s.previous(), out);
                        }
                    }
                    case Statement.AtomicCompareExchange s -> addOnce(s.previous(), out);
                    case Statement.SharedAtomicUpdate s -> {
                        if (s.previous() != null) {
                            addOnce(s.previous(), out);
                        }
                    }
                    case Statement.SharedAtomicCompareExchange s -> addOnce(s.previous(), out);
                    case Statement.SubgroupArithmetic s -> addOnce(s.result(), out);
                    case Statement.SubgroupShuffle s -> addOnce(s.result(), out);
                    case Statement.SubgroupVote s -> addOnce(s.result(), out);
                    case Statement.If f -> {
                        collectVariables(f.thenRegion(), out);
                        collectVariables(f.elseRegion(), out);
                    }
                    case Statement.While w -> collectVariables(w.body(), out);
                    case Statement.SharedStore ignored -> { }
                    case Statement.Barrier ignored -> { }
                    case Statement.Assign ignored -> { }
                    case Statement.AssignElement ignored -> { }
                    case Statement.ReturnVoid ignored -> { }
                case Statement.Discard ignored -> { }
                    case Statement.Return ignored -> { }
                    case Statement.StoreResult ignored -> { }
                    case Statement.BufferStore ignored -> { }
                    case Statement.BuiltinWrite ignored -> { }
                    case Statement.InterfaceWrite ignored -> { }
                }
            }
        }

        /**
         * An atomic's {@code previous} is declared by the atomic only if nothing else declares it, so a retry
         * loop can reuse one variable. By identity: two distinct variables with the same name and type are
         * still two variables, which record equality would merge.
         */
        private static void addOnce(LocalVar variable, List<LocalVar> out) {
            for (LocalVar existing : out) {
                if (existing == variable) {
                    return;
                }
            }
            out.add(variable);
        }
    }

    // --- global type and constant tables ---------------------------------------------------------------

    /** Allocates and emits type declarations on demand, deduplicating by structural equality. */
    private static final class TypeTable {

        private final Builder b;
        private final Map<Type, Integer> ids = new HashMap<>();
        private final Map<PointerKey, Integer> pointerIds = new HashMap<>();
        private final Map<Type, Integer> pairIds = new HashMap<>();
        private boolean usesInt8;
        private boolean usesInt16;
        private boolean usesInt64;
        private boolean usesFloat64;

        private record PointerKey(int storageClass, Type pointee) {}

        private ConstantTable lengths;

        TypeTable(Builder b) {
            this.b = b;
        }

        /** Where an array type's length, a constant, comes from: set once both tables exist. */
        void lengths(ConstantTable constants) {
            this.lengths = constants;
        }

        /** Whether an 8-bit integer type was declared — drives the {@code Int8} capability. */
        boolean usesInt8() {
            return usesInt8;
        }

        /** Whether a 16-bit integer type was declared — drives the {@code Int16} capability. */
        boolean usesInt16() {
            return usesInt16;
        }

        /** Whether any 64-bit integer type was declared — drives the {@code Int64} capability. */
        boolean usesInt64() {
            return usesInt64;
        }

        /** Whether any 64-bit float type was declared — drives the {@code Float64} capability. */
        boolean usesFloat64() {
            return usesFloat64;
        }

        int idOf(Type type) {
            Integer cached = ids.get(type);
            if (cached != null) {
                return cached;
            }
            int id = switch (type) {
                case Type.Void ignored -> emit(Op.OpTypeVoid, i -> { });
                case Type.Bool ignored -> emit(Op.OpTypeBool, i -> { });
                case Type.Int t -> {
                    switch (t.width()) {
                        case 8 -> usesInt8 = true;
                        case 16 -> usesInt16 = true;
                        case 32 -> { } // the default profile; needs no extra capability
                        case 64 -> usesInt64 = true;
                        default -> throw new IllegalArgumentException(
                                "only 8-, 16-, 32- and 64-bit integer types are supported, got width "
                                        + t.width());
                    }
                    yield emit(Op.OpTypeInt, i -> i.literal(t.width()).literal(t.signed() ? 1 : 0));
                }
                case Type.Float t -> {
                    if (t.width() == 64) {
                        usesFloat64 = true;
                    }
                    yield emit(Op.OpTypeFloat, i -> i.literal(t.width()));
                }
                case Type.Vector t -> {
                    int componentId = idOf(t.component());
                    yield emit(Op.OpTypeVector, i -> i.id(componentId).literal(t.count()));
                }
                case Type.Matrix t -> {
                    int columnId = idOf(t.column());
                    yield emit(Op.OpTypeMatrix, i -> i.id(columnId).literal(t.columns()));
                }
                case Type.Struct t -> {
                    int[] memberIds = t.members().stream().mapToInt(m -> idOf(m.type())).toArray();
                    int structId = emit(Op.OpTypeStruct, i -> {
                        for (int memberId : memberIds) {
                            i.id(memberId);
                        }
                    });
                    b.emit(b.names, Op.OpName).id(structId).string(t.name());
                    for (int m = 0; m < t.members().size(); m++) {
                        b.emit(b.names, Op.OpMemberName).id(structId).literal(m).string(t.members().get(m).name());
                    }
                    yield structId;
                }
                case Type.Array t -> {
                    int elementId = idOf(t.element());
                    int lengthId = lengths.intConst(Type.uint32(), t.length());
                    yield emit(Op.OpTypeArray, i -> i.id(elementId).id(lengthId));
                }
                case Type.FunctionType t -> {
                    int returnId = idOf(t.returnType());
                    int[] paramIds = t.parameterTypes().stream().mapToInt(this::idOf).toArray();
                    yield emit(Op.OpTypeFunction, i -> {
                        i.id(returnId);
                        for (int paramId : paramIds) {
                            i.id(paramId);
                        }
                    });
                }
            };
            ids.put(type, id);
            return id;
        }

        /** The struct {member, member} that the extended arithmetic instructions yield. */
        int pairOf(Type member) {
            Integer cached = pairIds.get(member);
            if (cached != null) {
                return cached;
            }
            int memberId = idOf(member);
            int id = emit(Op.OpTypeStruct, i -> i.id(memberId).id(memberId));
            pairIds.put(member, id);
            return id;
        }

        int pointerType(int storageClass, Type pointee) {
            PointerKey key = new PointerKey(storageClass, pointee);
            Integer cached = pointerIds.get(key);
            if (cached != null) {
                return cached;
            }
            int pointeeId = idOf(pointee);
            int id = b.allocateId();
            b.emit(b.globals, Op.OpTypePointer).id(id).enumValue(storageClass).id(pointeeId);
            pointerIds.put(key, id);
            return id;
        }

        private int emit(Op op, java.util.function.Consumer<Instruction> operands) {
            int id = b.allocateId();
            Instruction instruction = b.emit(b.globals, op).id(id);
            operands.accept(instruction);
            return id;
        }
    }

    /** Allocates and emits module-scope constants on demand, deduplicating equal values. */
    private static final class ConstantTable {

        private final Builder b;
        private final TypeTable types;
        private final Map<Key, Integer> ids = new HashMap<>();

        private record Key(String kind, Type type, long bits) {}

        ConstantTable(Builder b, TypeTable types) {
            this.b = b;
            this.types = types;
        }

        int intConst(Type.Int type, long value) {
            return ids.computeIfAbsent(new Key("int", type, value), k -> {
                int typeId = types.idOf(type);
                int id = b.allocateId();
                // Narrow types still occupy a single 32-bit literal word (SPIR-V 2.2.1); 64-bit takes two.
                Instruction constant = b.emit(b.globals, Op.OpConstant).id(typeId).id(id).literal((int) value);
                switch (type.width()) {
                    case 8, 16, 32 -> { }
                    case 64 -> constant.literal((int) (value >>> 32)); // low word emitted above, then high
                    default -> throw new IllegalArgumentException(
                            "unsupported int constant width: " + type.width());
                }
                return id;
            });
        }

        int floatConst(Type.Float type, double value) {
            if (type.width() == 64) {
                long bits = Double.doubleToRawLongBits(value);
                return ids.computeIfAbsent(new Key("float", type, bits), k -> {
                    int typeId = types.idOf(type);
                    int id = b.allocateId();
                    // 64-bit float literals occupy two operand words, low-order first (SPIR-V 2.2.1).
                    b.emit(b.globals, Op.OpConstant).id(typeId).id(id)
                            .literal((int) bits).literal((int) (bits >>> 32));
                    return id;
                });
            }
            if (type.width() != 32) {
                throw new IllegalArgumentException("only 32- and 64-bit float constants are supported, got "
                        + type.width());
            }
            int bits = Float.floatToIntBits((float) value);
            return ids.computeIfAbsent(new Key("float", type, bits & 0xFFFFFFFFL), k -> {
                int typeId = types.idOf(type);
                int id = b.allocateId();
                b.emit(b.globals, Op.OpConstant).id(typeId).id(id).literal(bits);
                return id;
            });
        }

        /** {@code OpConstantNull} of {@code type}: every number zero, every bool false. */
        int nullConst(Type type) {
            int typeId = types.idOf(type); // first: an array's type declares its length, a constant, in this table
            return ids.computeIfAbsent(new Key("null", type, 0), k -> {
                int id = b.allocateId();
                b.emit(b.globals, Op.OpConstantNull).id(typeId).id(id);
                return id;
            });
        }

        int boolConst(boolean value) {
            return ids.computeIfAbsent(new Key(Boolean.toString(value), Type.BOOL, 0), k -> {
                int typeId = types.idOf(Type.BOOL);
                int id = b.allocateId();
                b.emit(b.globals, value ? Op.OpConstantTrue : Op.OpConstantFalse).id(typeId).id(id);
                return id;
            });
        }
    }
}
