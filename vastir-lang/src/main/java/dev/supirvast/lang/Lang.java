package dev.supirvast.lang;

import dev.supirvast.vastir.core.Function;
import dev.supirvast.vastir.core.SourceFile;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;

/** The shader language (docs/language.md): where its files come in. */
public final class Lang {

    /** What a file of it is called. */
    public static final String EXTENSION = ".svl";

    private Lang() {
    }

    /**
     * {@code text}, parsed and checked.
     *
     * @throws LangException with everything that is wrong with it
     */
    public static Program check(String name, String text) {
        return Checker.check(new SourceFile(name, text));
    }

    /** The resource {@code name} beside {@code owner}, checked. */
    public static Program check(Class<?> owner, String name) {
        try (InputStream in = owner.getResourceAsStream(name)) {
            if (in == null) {
                throw new IllegalArgumentException("there is no " + name + " beside " + owner.getName());
            }
            return check(name, new String(in.readAllBytes(), StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException("reading " + name, e);
        }
    }

    /** The resource {@code name} beside {@code owner} in {@code core}: {@link Program#link}. */
    public static Unit load(Class<?> owner, String name, Function... given) {
        return check(owner, name).link(given);
    }
}
