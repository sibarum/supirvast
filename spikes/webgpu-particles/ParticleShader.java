import dev.supirvast.vastir.core.BinaryOp;
import dev.supirvast.vastir.core.Buffer;
import dev.supirvast.vastir.core.Builtin;
import dev.supirvast.vastir.core.CoreModule;
import dev.supirvast.vastir.core.EntryPoint;
import dev.supirvast.vastir.core.Expr;
import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.InterfaceVar;
import dev.supirvast.vastir.core.LocalVar;
import dev.supirvast.vastir.core.MathFn;
import dev.supirvast.vastir.core.Region;
import dev.supirvast.vastir.core.ShaderStage;
import dev.supirvast.vastir.core.Statement;
import dev.supirvast.vastir.lower.CoreToSpirv;
import dev.supirvast.vastir.type.Type;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * The particle-field shader, authored in SupirVast's core IR and lowered to SPIR-V: a fullscreen raymarch of
 * orbital clouds as emissive, absorbing fog, with solid spheres (nuclei, nucleons) and point glows (electrons,
 * quarks) that the page moves every frame. Depends on vastir alone.
 *
 * <p>Everything the scene says is in one float buffer, {@code scene}, at group 0 binding 0 (WebGPU has no push
 * constants). Its layout is {@link #HEADER}, then the clouds, points and spheres at fixed bases; the page writes it.
 *
 * <p>Usage: {@code java -cp <vastir classpath> ParticleShader.java <out dir>} writes {@code particles.vert.spv} and
 * {@code particles.frag.spv}.
 */
public final class ParticleShader {

    // ---------------------------------------------------------------- the scene buffer's layout (mirrored in JS)
    /**
     * time, aspect, clouds, points, spheres, far, exposure, steps; camera pos @8 and the march's near distance @11;
     * forward @12, right @16 and up @20 (right and up scaled by the field of view, so a pixel's ray is
     * {@code forward + right * u + up * v}); the fog's turbulence frequency @15 and strength @19.
     */
    static final int HEADER = 32;
    /** Centre xyz, kind, axis xyz, scale, colour rgb, density, reach (in units of the scale; past it, nothing). */
    static final int MAX_CLOUDS = 32, CLOUD_STRIDE = 16;
    static final int MAX_POINTS = 256, POINT_STRIDE = 8;   // pos xyz, size, colour rgb, intensity
    static final int MAX_SPHERES = 64, SPHERE_STRIDE = 8;  // centre xyz, radius, colour rgb, unused
    static final int CLOUDS = HEADER;
    static final int POINTS = CLOUDS + MAX_CLOUDS * CLOUD_STRIDE;
    static final int SPHERES = POINTS + MAX_POINTS * POINT_STRIDE;
    static final int FLOATS = SPHERES + MAX_SPHERES * SPHERE_STRIDE;

    // ---------------------------------------------------------------- a small vocabulary over the core IR
    static final Type F = Type.float32();
    static final Type I = Type.int32();
    static final Type V2 = new Type.Vector(F, 2);
    static final Type V3 = new Type.Vector(F, 3);
    static final Type V4 = new Type.Vector(F, 4);
    static final Buffer SCENE = new Buffer("scene", 0, 0, F);

    static Expr f(double v) { return new Expr.ConstFloat(Type.float32(), v); }
    static Expr i(int v) { return new Expr.ConstInt(Type.int32(), v); }
    static Expr add(Expr a, Expr b) { return new Expr.Binary(BinaryOp.ADD, a, b); }
    static Expr sub(Expr a, Expr b) { return new Expr.Binary(BinaryOp.SUB, a, b); }
    static Expr mul(Expr a, Expr b) { return new Expr.Binary(BinaryOp.MUL, a, b); }
    static Expr div(Expr a, Expr b) { return new Expr.Binary(BinaryOp.DIV, a, b); }
    static Expr lt(Expr a, Expr b) { return new Expr.Binary(BinaryOp.LESS_THAN, a, b); }
    static Expr gt(Expr a, Expr b) { return new Expr.Binary(BinaryOp.GREATER_THAN, a, b); }
    static Expr and(Expr a, Expr b) { return new Expr.Binary(BinaryOp.LOGICAL_AND, a, b); }
    static Expr neg(Expr a) { return new Expr.Unary(dev.supirvast.vastir.core.UnaryOp.NEGATE, a); }
    static Expr sel(Expr c, Expr a, Expr b) { return new Expr.Select(c, a, b); }
    static Expr toInt(Expr a) { return new Expr.Convert(a, I); }
    static Expr toFloat(Expr a) { return new Expr.Convert(a, F); }
    static Expr x(Expr v) { return new Expr.VectorExtract(v, 0); }
    static Expr y(Expr v) { return new Expr.VectorExtract(v, 1); }
    static Expr v3(Expr a, Expr b, Expr c) { return new Expr.VectorConstruct((Type.Vector) V3, List.of(a, b, c)); }
    static Expr v4(Expr a, Expr b, Expr c, Expr d) {
        return new Expr.VectorConstruct((Type.Vector) V4, List.of(a, b, c, d));
    }
    static Expr splat(Expr s) { return v3(s, s, s); }
    /** A vec3 times a scalar: the scalar should be a constant or a local, since it is read three times. */
    static Expr scale(Expr v, Expr s) { return mul(v, splat(s)); }
    static Expr math(MathFn fn, Type type, Expr... args) { return new Expr.MathCall(fn, type, Arrays.asList(args)); }
    static Expr exp(Expr a) { return math(MathFn.EXP, F, a); }
    static Expr sqrt(Expr a) { return math(MathFn.SQRT, F, a); }
    static Expr dot(Expr a, Expr b) { return math(MathFn.DOT, F, a, b); }
    static Expr length(Expr a) { return math(MathFn.LENGTH, F, a); }
    static Expr normalize(Expr a) { return math(MathFn.NORMALIZE, V3, a); }
    static Expr max(Expr a, Expr b) { return math(MathFn.MAX, F, a, b); }
    static Expr min(Expr a, Expr b) { return math(MathFn.MIN, F, a, b); }
    static Expr pow(Expr a, Expr b) { return math(MathFn.POW, F, a, b); }
    static Expr fract(Expr a) { return math(MathFn.FRACT, F, a); }
    static Expr sin(Expr a) { return math(MathFn.SIN, F, a); }
    static Expr exp3(Expr a) { return math(MathFn.EXP, V3, a); }
    static Expr pow3(Expr a, Expr b) { return math(MathFn.POW, V3, a, b); }
    static Expr p(int index) { return new Expr.BufferLoad(SCENE, i(index)); }
    static Expr p(Expr base, int offset) { return new Expr.BufferLoad(SCENE, add(base, i(offset))); }
    static Expr p3(Expr base, int offset) { return v3(p(base, offset), p(base, offset + 1), p(base, offset + 2)); }
    static Expr p3(int offset) { return v3(p(offset), p(offset + 1), p(offset + 2)); }

    /** Statements being written, and the locals they declare. */
    static final class Block {
        final List<Statement> out = new ArrayList<>();
        private static int names;

        /** Declares a local initialised to {@code init} and returns a read of it. */
        Expr let(String name, Type type, Expr init) {
            return new Expr.Read(var(name, type, init));
        }

        LocalVar var(String name, Type type, Expr init) {
            LocalVar v = new LocalVar(name + "_" + (names++), type);
            out.add(new Statement.DeclareVar(v, init));
            return v;
        }

        void set(LocalVar v, Expr value) { out.add(new Statement.Assign(v, value)); }

        void add(Statement s) { out.add(s); }

        Region region() { return new Region(out); }
    }

    interface Body { void write(Block b); }

    static Statement ifThen(Expr cond, Body then) {
        Block t = new Block();
        then.write(t);
        return new Statement.If(cond, t.region(), new Region(List.of()));
    }

    /** {@code for (i = 0; i < count; i++)}; the body gets the index. */
    static void loop(Block b, String name, Expr count, java.util.function.BiConsumer<Block, Expr> body) {
        LocalVar k = b.var(name, I, i(0));
        Block inner = new Block();
        body.accept(inner, new Expr.Read(k));
        inner.set(k, add(new Expr.Read(k), i(1)));
        b.add(new Statement.While(lt(new Expr.Read(k), count), inner.region()));
    }

    // ---------------------------------------------------------------- the vertex stage: one fullscreen triangle
    static CoreModule vertex() {
        InterfaceVar uv = InterfaceVar.output("uv", 0, V2);
        Block b = new Block();
        Expr idx = b.let("idx", I, new Expr.BuiltinRead(Builtin.VERTEX_INDEX));
        Expr px = b.let("px", F, sel(new Expr.Binary(BinaryOp.EQUAL, idx, i(1)), f(3.0), f(-1.0)));
        Expr py = b.let("py", F, sel(new Expr.Binary(BinaryOp.EQUAL, idx, i(2)), f(3.0), f(-1.0)));
        b.add(new Statement.BuiltinWrite(Builtin.POSITION, v4(px, py, f(0.0), f(1.0))));
        b.add(new Statement.InterfaceWrite(uv, new Expr.VectorConstruct((Type.Vector) V2, List.of(px, py))));
        b.add(new Statement.ReturnVoid());
        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.region());
        return new CoreModule().addEntryPoint(EntryPoint.of(main, ShaderStage.VERTEX));
    }

    // ---------------------------------------------------------------- the orbital densities
    /**
     * |psi|^2 of a hydrogen-like orbital at {@code q} (in units of the cloud's scale) about {@code axis}, each scaled
     * so its peak is about 1. Kinds: 0 = 1s, 1 = 2s, 2 = 2p, 3 = 3d(z^2), 4 = a soft gaussian (bonds, nucleons).
     */
    static Function density() {
        Expr kind = new Expr.Param(0, F);
        Expr q = new Expr.Param(1, V3);
        Expr axis = new Expr.Param(2, V3);
        Block b = new Block();
        Expr r = b.let("r", F, length(q));
        Expr c = b.let("c", F, dot(q, axis));          // r cos(theta)
        LocalVar d = b.var("d", F, exp(mul(f(-2.0), r)));                                   // 1s
        Expr twoMinusR = b.let("tmr", F, sub(f(2.0), r));
        b.add(ifThen(gt(kind, f(0.5)), t ->                                                  // 2s
                t.set(d, mul(f(0.25), mul(mul(twoMinusR, twoMinusR), exp(neg(r)))))));
        b.add(ifThen(gt(kind, f(1.5)), t ->                                                  // 2p
                t.set(d, mul(f(1.85), mul(mul(c, c), exp(neg(r)))))));
        Expr lobe = b.let("lobe", F, sub(mul(f(3.0), mul(c, c)), mul(r, r)));
        b.add(ifThen(gt(kind, f(2.5)), t ->                                                  // 3d z^2
                t.set(d, mul(f(0.0105), mul(mul(lobe, lobe), exp(mul(f(-0.6667), r)))))));
        b.add(ifThen(gt(kind, f(3.5)), t ->                                                  // gaussian
                t.set(d, exp(neg(mul(r, r))))));
        b.add(new Statement.Return(new Expr.Read(d)));
        return new Function("density", new Type.FunctionType(F, List.of(F, V3, V3)), b.region());
    }

    // ---------------------------------------------------------------- the fragment stage
    static CoreModule fragment() {
        Function density = density();
        InterfaceVar uvIn = InterfaceVar.input("uv", 0, V2);
        InterfaceVar colour = InterfaceVar.output("colour", 0, V4);
        Block b = new Block();

        Expr uv = b.let("uv", V2, new Expr.InterfaceRead(uvIn));
        Expr time = b.let("time", F, p(0));
        Expr far = b.let("far", F, p(5));
        Expr exposure = b.let("exposure", F, p(6));
        Expr steps = b.let("steps", I, toInt(p(7)));
        Expr clouds = b.let("clouds", I, toInt(p(2)));
        Expr points = b.let("points", I, toInt(p(3)));
        Expr spheres = b.let("spheres", I, toInt(p(4)));
        Expr ro = b.let("ro", V3, p3(8));
        // The page's uv is Vulkan's clip space: y grows downward, so screen-up is -uv.y.
        Expr ux = b.let("ux", F, x(uv));
        Expr uy = b.let("uy", F, neg(y(uv)));
        Expr rd = b.let("rd", V3, normalize(add(p3(12), add(scale(p3(16), ux), scale(p3(20), uy)))));

        // Solid spheres: the nearest hit, lit from above-left, with a rim.
        LocalVar tHit = b.var("tHit", F, far);
        LocalVar surface = b.var("surface", V3, splat(f(0.0)));
        Expr light = b.let("light", V3, normalize(v3(f(-0.5), f(0.8), f(0.4))));
        loop(b, "s", spheres, (s, k) -> {
            Expr base = s.let("sb", I, add(i(SPHERES), mul(k, i(SPHERE_STRIDE))));
            Expr oc = s.let("oc", V3, sub(ro, p3(base, 0)));
            Expr rad = s.let("rad", F, p(base, 3));
            Expr bb = s.let("bb", F, dot(oc, rd));
            Expr h = s.let("h", F, sub(mul(bb, bb), sub(dot(oc, oc), mul(rad, rad))));
            s.add(ifThen(gt(h, f(0.0)), hit -> {
                Expr t = hit.let("t", F, sub(neg(bb), sqrt(h)));
                hit.add(ifThen(and(gt(t, f(0.0)), lt(t, new Expr.Read(tHit))), near -> {
                    near.set(tHit, t);
                    Expr n = near.let("n", V3, normalize(add(oc, scale(rd, t))));
                    Expr albedo = near.let("albedo", V3, p3(base, 4));
                    Expr lambert = near.let("lambert", F, add(f(0.25), mul(f(0.75), max(dot(n, light), f(0.0)))));
                    Expr facing = near.let("facing", F, max(neg(dot(n, rd)), f(0.0)));
                    Expr rim = near.let("rim", F, mul(f(0.8), pow(sub(f(1.0), facing), f(3.0))));
                    Expr half = near.let("half", V3, normalize(sub(light, rd)));
                    Expr spec = near.let("spec", F, mul(f(0.6), pow(max(dot(n, half), f(0.0)), f(40.0))));
                    near.set(surface, add(scale(albedo, add(lambert, rim)), splat(spec)));
                }));
            }));
        });

        // The fog: emission and absorption, marched from a jittered start to the nearest surface.
        Expr near0 = b.let("near", F, p(11));
        Expr tEnd = b.let("tEnd", F, min(new Expr.Read(tHit), far));
        Expr dt = b.let("dt", F, div(max(sub(tEnd, near0), f(0.0)), toFloat(steps)));
        Expr noise = b.let("noise", F, fract(mul(sin(add(dot(uv, new Expr.VectorConstruct((Type.Vector) V2,
                List.of(f(12.9898), f(78.233)))), mul(time, f(0.731)))), f(43758.5453))));
        LocalVar t = b.var("t", F, add(near0, mul(dt, noise)));
        LocalVar transmit = b.var("transmit", F, f(1.0));
        LocalVar glow = b.var("glow", V3, splat(f(0.0)));
        Expr freq = b.let("freq", F, p(15));
        Expr strength = b.let("strength", F, p(19));
        loop(b, "step", steps, (m, k) -> {
            Expr pos = m.let("pos", V3, add(ro, scale(rd, new Expr.Read(t))));
            LocalVar sigma = m.var("sigma", F, f(0.0));
            LocalVar emit = m.var("emit", V3, splat(f(0.0)));
            loop(m, "c", clouds, (c, j) -> {
                Expr base = c.let("cb", I, add(i(CLOUDS), mul(j, i(CLOUD_STRIDE))));
                Expr size = c.let("size", F, p(base, 7));
                Expr q = c.let("q", V3, div(sub(pos, p3(base, 0)), splat(size)));
                Expr reach = c.let("reach", F, p(base, 12));
                // Past its reach a cloud adds nothing worth the call: most samples skip most clouds.
                Expr q2 = c.let("q2", F, dot(q, q));
                Expr reach2 = c.let("reach2", F, mul(reach, reach));
                c.add(ifThen(lt(q2, reach2), inside -> {
                    // Faded to nothing at the reach, so the cut never shows as the edge of a disk.
                    Expr fade = inside.let("fade", F, sub(f(1.0), div(q2, reach2)));
                    Expr d = inside.let("d", F, mul(mul(new Expr.Call(density, List.of(p(base, 3), q, p3(base, 4))),
                            p(base, 11)), mul(fade, fade)));
                    inside.set(sigma, add(new Expr.Read(sigma), d));
                    inside.set(emit, add(new Expr.Read(emit), scale(p3(base, 8), d)));
                }));
            });
            // Turbulence: a few drifting products of sines thin and thicken the fog into wisps. One per sample, shared
            // by every cloud, so overlapping clouds swirl together.
            Expr fp = m.let("fp", V3, scale(pos, freq));
            Expr px = m.let("fx", F, x(fp));
            Expr py = m.let("fy", F, y(fp));
            Expr pz = m.let("fz", F, new Expr.VectorExtract(fp, 2));
            Expr n1 = m.let("n1", F, mul(mul(sin(add(px, mul(time, f(0.61)))), sin(sub(mul(py, f(1.27)),
                    mul(time, f(0.43))))), sin(add(mul(pz, f(1.11)), mul(time, f(0.52))))));
            Expr n2 = m.let("n2", F, mul(sin(add(sub(mul(px, f(2.63)), mul(py, f(2.11))), mul(time, f(1.31)))),
                    sin(add(mul(pz, f(2.37)), add(mul(px, f(0.7)), time)))));
            Expr wisp = m.let("wisp", F, max(f(0.08), add(f(1.0), mul(strength, add(n1, mul(f(0.5), n2))))));
            m.set(sigma, mul(new Expr.Read(sigma), wisp));
            m.set(emit, scale(new Expr.Read(emit), wisp));
            Expr absorb = m.let("absorb", F, exp(neg(mul(new Expr.Read(sigma), dt))));
            m.set(glow, add(new Expr.Read(glow), scale(new Expr.Read(emit), mul(new Expr.Read(transmit), dt))));
            m.set(transmit, mul(new Expr.Read(transmit), absorb));
            m.set(t, add(new Expr.Read(t), dt));
        });

        // Points: a hot core and a soft halo where the ray passes nearest, dimmed by the fog in front of them.
        Expr seen = b.let("seen", F, add(f(0.45), mul(f(0.55), new Expr.Read(transmit))));
        loop(b, "pt", points, (s, k) -> {
            Expr base = s.let("pb", I, add(i(POINTS), mul(k, i(POINT_STRIDE))));
            Expr v = s.let("v", V3, sub(p3(base, 0), ro));
            Expr along = s.let("along", F, dot(v, rd));
            s.add(ifThen(and(gt(along, f(0.0)), lt(along, tEnd)), front -> {
                Expr d2 = front.let("d2", F, sub(dot(v, v), mul(along, along)));
                Expr size = front.let("psize", F, p(base, 3));
                Expr s2 = front.let("s2", F, mul(size, size));
                Expr core = front.let("core", F, exp(neg(div(d2, s2))));
                Expr halo = front.let("halo", F, mul(f(0.06), div(s2, add(d2, mul(s2, f(0.05))))));
                Expr light2 = front.let("plight", F, mul(mul(p(base, 7), seen), add(core, halo)));
                front.set(glow, add(new Expr.Read(glow), scale(p3(base, 4), light2)));
            }));
        });

        // The background: a faint vertical gradient, seen through whatever fog is left.
        Expr sky = b.let("sky", V3, add(v3(f(0.0010), f(0.0012), f(0.0024)), scale(v3(f(0.0020), f(0.0016),
                f(0.0050)), max(uy, f(0.0)))));
        Expr behind = b.let("behind", V3, sel(lt(new Expr.Read(tHit), far), new Expr.Read(surface), sky));
        Expr lit = b.let("lit", V3, add(new Expr.Read(glow), scale(behind, new Expr.Read(transmit))));
        // Tone map (exponential) and encode for a non-sRGB swap chain.
        Expr mapped = b.let("mapped", V3, sub(splat(f(1.0)), exp3(scale(lit, neg(exposure)))));
        Expr encoded = b.let("encoded", V3, pow3(mapped, splat(f(1.0 / 2.2))));
        b.add(new Statement.InterfaceWrite(colour, v4(x(encoded), y(encoded),
                new Expr.VectorExtract(encoded, 2), f(1.0))));
        b.add(new Statement.ReturnVoid());

        Function main = new Function("main", new Type.FunctionType(Type.VOID, List.of()), b.region());
        return new CoreModule().addFunction(density).addEntryPoint(EntryPoint.of(main, ShaderStage.FRAGMENT));
    }

    public static void main(String[] args) throws Exception {
        Path out = Path.of(args.length > 0 ? args[0] : "out");
        Files.createDirectories(out);
        Files.write(out.resolve("particles.vert.spv"), new CoreToSpirv().lower(vertex()).toByteArray());
        Files.write(out.resolve("particles.frag.spv"), new CoreToSpirv().lower(fragment()).toByteArray());
        Files.writeString(out.resolve("layout.json"), String.format(
                "{\"header\": %d, \"clouds\": %d, \"cloudStride\": %d, \"maxClouds\": %d, \"points\": %d, "
                        + "\"pointStride\": %d, \"maxPoints\": %d, \"spheres\": %d, \"sphereStride\": %d, "
                        + "\"maxSpheres\": %d, \"floats\": %d}%n",
                HEADER, CLOUDS, CLOUD_STRIDE, MAX_CLOUDS, POINTS, POINT_STRIDE, MAX_POINTS, SPHERES, SPHERE_STRIDE,
                MAX_SPHERES, FLOATS));
        System.out.println("lowered particles.vert.spv and particles.frag.spv; scene buffer " + FLOATS + " floats");
    }
}
