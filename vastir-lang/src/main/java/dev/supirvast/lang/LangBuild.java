package dev.supirvast.lang;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

/**
 * The build's half: checks every file of the language among a module's resources. The supirvast plugin's
 * {@code compile-shaders} goal calls it by reflection, as it does {@code ShaderBuildCompiler}, when it is there to call.
 */
public final class LangBuild {

    private LangBuild() {
    }

    /**
     * Checks every {@link Lang#EXTENSION} file under {@code directory}.
     *
     * @return how many there were
     * @throws LangException with everything wrong in all of them
     */
    public static int check(Path directory) throws IOException {
        if (!Files.isDirectory(directory)) {
            return 0;
        }
        List<Path> files;
        try (Stream<Path> all = Files.walk(directory)) {
            files = all.filter(p -> p.getFileName().toString().endsWith(Lang.EXTENSION)).sorted().toList();
        }
        List<LangException.Diagnostic> mistakes = new ArrayList<>();
        for (Path file : files) {
            try {
                Lang.check(directory.relativize(file).toString().replace('\\', '/'), Files.readString(file));
            } catch (LangException e) {
                mistakes.addAll(e.diagnostics());
            }
        }
        if (!mistakes.isEmpty()) {
            throw new LangException(mistakes);
        }
        return files.size();
    }
}
