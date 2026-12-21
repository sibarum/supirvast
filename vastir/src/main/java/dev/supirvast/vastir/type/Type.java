package dev.supirvast.vastir.type;

import java.util.List;

/**
 * The shared Supir-Vast type system, used by every IR level (see the IR naming convention).
 *
 * <p>Types are value objects (records), so structural equality is free — which is exactly what SPIR-V needs,
 * since a module must declare each distinct type exactly once. A lowering pass can therefore dedupe type
 * declarations with a plain {@code Map<Type, Integer>}.
 */
public sealed interface Type {

    /** The {@code void} type, used for functions that return nothing. */
    Void VOID = new Void();

    /** The boolean type. */
    Bool BOOL = new Bool();

    record Void() implements Type {}

    record Bool() implements Type {}

    /** An integer of the given bit width and signedness. */
    record Int(int width, boolean signed) implements Type {}

    /** A floating-point number of the given bit width. */
    record Float(int width) implements Type {}

    /** A vector of {@code count} components of a scalar {@code component} type. */
    record Vector(Type component, int count) implements Type {}

    /** A column-major matrix of {@code columns} columns, each a {@link Vector}. */
    record Matrix(Vector column, int columns) implements Type {}

    /**
     * A record of named members, in order. The name is for people and tools (it becomes the struct's name in the
     * SPIR-V module and so in cross-compiled source); two structs are one type when name and members are equal.
     * Values only, for now: a local, a parameter, a return value, never a buffer's element, which would need an
     * explicit layout.
     */
    record Struct(String name, List<Member> members) implements Type {

        /** One member: a name and a type. */
        public record Member(String name, Type type) {
            public Member {
                java.util.Objects.requireNonNull(name, "name");
                requireValue(type, "a struct member");
            }
        }

        public Struct {
            java.util.Objects.requireNonNull(name, "name");
            members = List.copyOf(members);
            if (members.isEmpty()) {
                throw new IllegalArgumentException("struct " + name + " has no members");
            }
            java.util.Set<String> seen = new java.util.HashSet<>();
            for (Member member : members) {
                if (!seen.add(member.name())) {
                    throw new IllegalArgumentException("struct " + name + " has two members named " + member.name());
                }
            }
        }

        /** The index of the member named {@code name}. */
        public int indexOf(String name) {
            for (int i = 0; i < members.size(); i++) {
                if (members.get(i).name().equals(name)) {
                    return i;
                }
            }
            throw new IllegalArgumentException("struct " + this.name + " has no member " + name);
        }
    }

    /**
     * {@code length} values of one {@code element} type, indexed from 0. Fixed at the type: an array's length is part
     * of what it is, as in SPIR-V's {@code OpTypeArray}. Values only, as {@link Struct}.
     */
    record Array(Type element, int length) implements Type {
        public Array {
            requireValue(element, "an array element");
            if (length < 1) {
                throw new IllegalArgumentException("an array has at least one element, not " + length);
            }
        }
    }

    /** The type of the component at {@code index} of a struct, array or vector. */
    static Type componentOf(Type composite, int index) {
        return switch (composite) {
            case Struct s -> {
                if (index < 0 || index >= s.members().size()) {
                    throw new IllegalArgumentException("struct " + s.name() + " has no member " + index);
                }
                yield s.members().get(index).type();
            }
            case Array a -> {
                if (index < 0 || index >= a.length()) {
                    throw new IllegalArgumentException("index " + index + " is outside an array of " + a.length());
                }
                yield a.element();
            }
            case Vector v -> {
                if (index < 0 || index >= v.count()) {
                    throw new IllegalArgumentException("a vector of " + v.count() + " has no component " + index);
                }
                yield v.component();
            }
            default -> throw new IllegalArgumentException(composite + " has no components");
        };
    }

    private static void requireValue(Type type, String what) {
        java.util.Objects.requireNonNull(type, "type");
        if (type instanceof Void || type instanceof FunctionType) {
            throw new IllegalArgumentException(what + " is a value, not " + type);
        }
    }

    /** A function signature: a return type and ordered parameter types. */
    record FunctionType(Type returnType, List<Type> parameterTypes) implements Type {
        public FunctionType {
            parameterTypes = List.copyOf(parameterTypes);
        }
    }

    // Common scalar constructors, for readability at call sites.

    static Int int32() {
        return new Int(32, true);
    }

    static Int uint32() {
        return new Int(32, false);
    }

    static Int int8() {
        return new Int(8, true);
    }

    static Int int16() {
        return new Int(16, true);
    }

    static Int int64() {
        return new Int(64, true);
    }

    static Int uint64() {
        return new Int(64, false);
    }

    static Float float32() {
        return new Float(32);
    }

    static Float float64() {
        return new Float(64);
    }

    /** A 4×4 single-precision matrix (e.g. a model-view-projection transform). */
    static Matrix mat4() {
        return new Matrix(new Vector(float32(), 4), 4);
    }
}
