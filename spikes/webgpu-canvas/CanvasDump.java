import dev.vexelray.canvas.Canvas;
import dev.vexelray.canvas.CanvasShader;
import dev.vexelray.canvas.Color;
import dev.vexelray.canvas.shadelet.Composition;
import dev.vexelray.canvas.shadelet.CoreLooks;
import dev.vexelray.canvas.shadelet.CoreShadelets;
import dev.vexelray.canvas.shadelet.Look;
import dev.vexelray.canvas.shadelet.LookTable;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Draws a small scene with the real vexelray {@link Canvas} and the real core-set look table, and writes what a
 * WebGPU host needs to draw it with the canvas ubershader: the vertices, the shadelet tables, and a JSON sidecar
 * naming each element's vertex range, its hover variant and where its animated per-instance values are.
 *
 * <p>Every element is drawn twice, into two canvases sharing one look table: once in its normal look, once in its
 * hover look. Hover looks carry no per-instance values, so the hover canvas writes no records and every element
 * record in the tables is the normal canvas's.
 *
 * <p>Usage: {@code java -cp <vexelray-canvas classpath> CanvasDump.java <out dir>}
 */
public final class CanvasDump {

    static final int W = 960;
    static final int H = 600;

    record Element(String name, int first, int count, int hoverFirst, int record,
                   float x, float y, float w, float h, List<Animated> animated) {
    }

    /** A per-instance float the page animates: its absolute place in the tables, and what it does. */
    record Animated(int offset, String what, float base, float amplitude) {
    }

    public static void main(String[] args) throws IOException {
        Path out = Path.of(args.length > 0 ? args[0] : "out");
        Files.createDirectories(out);

        LookTable table = CoreLooks.table(CoreShadelets.composition());
        Canvas normal = new Canvas(W, H).looks(table);
        Canvas hover = new Canvas(W, H).looks(table);
        normal.begin();
        hover.begin();

        Look fill = CoreLooks.Primitive.BOX.look();
        Look glow = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("glow", 16f));
        Look glowHot = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("glow", 34f));
        Look shadow = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("dropShadow", 14f));
        Look shadowHot = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("dropShadow", 28f));
        Look node = Look.of(Look.Use.of("box"), Look.Use.of("nodeStroke"), Look.Use.of("nodeFill"));
        Look ringed = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("ring"));
        Look plainHot = Look.of(Look.Use.of("box"), Look.Use.of("fill"), Look.Use.of("glow", 10f));

        Color teal = Color.rgb(0x2bb3a3);
        Color amber = Color.rgb(0xf2a541);
        Color slate = Color.rgb(0x3a4a63);
        Color rose = Color.rgb(0xe0566b);
        Color ink = Color.rgb(0x1b2230);

        List<Element> elements = new ArrayList<>();

        // A plain filled box (the canvas's own BOX primitive), glowing on hover.
        elements.add(draw(normal, hover, table, "fill", 60, 60, 240, 140, 18, teal, fill, plainHot,
                new float[0], List.of()));

        // A glow, wider on hover.
        elements.add(draw(normal, hover, table, "glow", 360, 60, 240, 140, 70, amber, glow, glowHot,
                new float[0], List.of()));

        // A card with a drop shadow, deeper on hover.
        elements.add(draw(normal, hover, table, "dropShadow", 660, 60, 240, 140, 12, Color.rgb(0xe8ecf2),
                shadow, shadowHot, new float[0], List.of()));

        // A node: stroke and fill, both per instance; its stroke width pulses (a @PerInstance value per frame).
        float[] nodeInstance = {
                0.55f, 0.75f, 1.0f, 1.0f, 3f,      // nodeStroke: colour, width
                0.13f, 0.16f, 0.22f, 1.0f};        // nodeFill: colour
        int strokeAt = table.instanceAt(node, "nodeStroke");
        elements.add(draw(normal, hover, table, "node", 60, 300, 380, 220, 22, ink, node, glow,
                nodeInstance, List.of(new Animated(strokeAt + 4, "nodeStroke.width", 5f, 4f))));

        // A ring outside the edge, per instance; its offset breathes. Drawn at its widest offset, so the quad the
        // canvas grows by the look's reach holds the ring at every point of the animation.
        float[] ringInstance = {0.95f, 0.35f, 0.45f, 1.0f, 3f, 14f};  // ring: colour, width, offset
        int ringAt = table.instanceAt(ringed, "ring");
        elements.add(draw(normal, hover, table, "ring", 540, 320, 320, 180, 40, slate, ringed, glowHot,
                ringInstance, List.of(new Animated(ringAt + 5, "ring.offset", 8f, 6f))));

        if (hover.recordCount() != 0) {
            throw new IllegalStateException("a hover look carries per-instance values; the spike assumes none do");
        }

        float[] vertices = normal.toVertexArray();
        float[] hoverVertices = hover.toVertexArray();
        float[] looks = table.floats();
        int tableFloats = Composition.RECORDS_BASE + normal.recordCount();
        float[] tables = new float[tableFloats];
        System.arraycopy(looks, 0, tables, 0, Math.min(looks.length, Composition.RECORDS_BASE));
        System.arraycopy(normal.records(), 0, tables, Composition.RECORDS_BASE, normal.recordCount());

        writeFloats(out.resolve("vertices.bin"), vertices);
        writeFloats(out.resolve("hover-vertices.bin"), hoverVertices);
        writeFloats(out.resolve("tables.bin"), tables);

        String fragment = new CanvasShader.Fragment().name();
        StringBuilder json = new StringBuilder();
        json.append("{\n  \"width\": ").append(W).append(",\n  \"height\": ").append(H)
                .append(",\n  \"floatsPerVertex\": 27")
                .append(",\n  \"fragment\": \"").append(fragment).append("\"")
                .append(",\n  \"recordsBase\": ").append(Composition.RECORDS_BASE)
                .append(",\n  \"elements\": [\n");
        for (int i = 0; i < elements.size(); i++) {
            Element e = elements.get(i);
            json.append(String.format(Locale.ROOT,
                    "    {\"name\": \"%s\", \"first\": %d, \"count\": %d, \"hoverFirst\": %d, \"record\": %d, "
                            + "\"x\": %s, \"y\": %s, \"w\": %s, \"h\": %s, \"animated\": [",
                    e.name, e.first, e.count, e.hoverFirst, e.record, e.x, e.y, e.w, e.h));
            for (int k = 0; k < e.animated.size(); k++) {
                Animated a = e.animated.get(k);
                json.append(String.format(Locale.ROOT,
                        "%s{\"offset\": %d, \"what\": \"%s\", \"base\": %s, \"amplitude\": %s}",
                        k == 0 ? "" : ", ", e.record + 1 + a.offset, a.what, a.base, a.amplitude));
            }
            json.append("]}").append(i + 1 < elements.size() ? ",\n" : "\n");
        }
        json.append("  ]\n}\n");
        Files.writeString(out.resolve("scene.json"), json);

        System.out.printf("fragment %s, %d vertices, %d hover vertices, %d table floats (%d record floats)%n",
                fragment, vertices.length / 27, hoverVertices.length / 27, tables.length, normal.recordCount());
    }

    private static Element draw(Canvas normal, Canvas hover, LookTable table, String name,
                                float x, float y, float w, float h, float radius, Color colour,
                                Look look, Look hoverLook, float[] instance, List<Animated> animated) {
        int first = normal.vertexCount();
        normal.box(x, y, w, h, radius, colour, look, instance);
        int count = normal.vertexCount() - first;
        int hoverFirst = hover.vertexCount();
        hover.box(x, y, w, h, radius, colour, hoverLook);
        if (hover.vertexCount() - hoverFirst != count) {
            throw new IllegalStateException(name + ": the hover look draws a different number of vertices");
        }
        float[] v = normal.toVertexArray();
        int record = (int) v[first * 27 + 26];
        return new Element(name, first, count, hoverFirst, record, x, y, w, h, animated);
    }

    private static void writeFloats(Path file, float[] floats) throws IOException {
        ByteBuffer bytes = ByteBuffer.allocate(floats.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(floats);
        Files.write(file, bytes.array());
    }
}
