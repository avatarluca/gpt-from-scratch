package src.io;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import src.autograd.Variable;
import src.math.Tensor;

/*
Weight checkpoint.
file stores the model name, the architecture numbers and the parameter tensors.
It does not store the Java objects or the autograd tape. 
*/
public final class Checkpoint {
    private static final byte[] MAGIC = {'G', 'F', 'S', '1'};
    private static final int VERSION = 1;

    private final String model;
    private final Map<String, Integer> config;
    private final Map<String, Tensor> tensors;


    private Checkpoint(final String model, final Map<String, Integer> config, final Map<String, Tensor> tensors) {
        this.model = model;
        this.config = config;
        this.tensors = tensors;
    }


    public static boolean exists(final String relativePath) {
        return Files.exists(resolve(relativePath));
    }

    public static void save(
        final String relativePath,
        final String model,
        final Map<String, Integer> config,
        final List<String> names,
        final List<Variable> parameters
    ) throws IOException {
        if(names.size() != parameters.size()) throw new IllegalArgumentException("Each parameter needs a name");

        final Path file = resolve(relativePath);
        if(file.getParent() != null) Files.createDirectories(file.getParent());

        try(DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(file)))) {
            out.write(MAGIC);
            out.writeInt(VERSION);
            out.writeUTF(model);

            out.writeInt(config.size());
            for(final Map.Entry<String, Integer> entry : config.entrySet()) {
                out.writeUTF(entry.getKey());
                out.writeInt(entry.getValue());
            }

            out.writeInt(parameters.size());
            for(int i = 0; i < parameters.size(); i++) {
                final Tensor values = parameters.get(i).data();
                out.writeUTF(names.get(i));
                out.writeInt(values.rank());
                for(final int dimension : values.shape()) out.writeInt(dimension);
                for(int index = 0; index < values.size(); index++) out.writeDouble(values.getFlat(index));
            }
        }
    }

    public static Checkpoint load(final String relativePath) throws IOException {
        final Path file = resolve(relativePath);

        try(DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
            final byte[] magic = in.readNBytes(MAGIC.length);
            if(magic.length != MAGIC.length) throw new IOException("Checkpoint is truncated");
            for(int i = 0; i < MAGIC.length; i++) {
                if(magic[i] != MAGIC[i]) throw new IOException("Not a checkpoint file: " + file);
            }

            final int version = in.readInt();
            if(version != VERSION) throw new IOException("Unsupported checkpoint version " + version);

            final String model = in.readUTF();
            final int configCount = in.readInt();
            final Map<String, Integer> config = new LinkedHashMap<>();
            for(int i = 0; i < configCount; i++) config.put(in.readUTF(), in.readInt());
            

            final int tensorCount = in.readInt();
            final Map<String, Tensor> tensors = new LinkedHashMap<>();
            for(int i = 0; i < tensorCount; i++) {
                final String name = in.readUTF();
                final int rank = in.readInt();
                if(rank < 1) throw new IOException("Parameter " + name + " has no shape");

                final int[] shape = new int[rank];
                for(int axis = 0; axis < rank; axis++) shape[axis] = in.readInt();

                final Tensor values = Tensor.zeros(shape);
                for(int index = 0; index < values.size(); index++) values.setFlat(index, in.readDouble());
                if(tensors.put(name, values) != null) throw new IOException("Duplicate parameter " + name);
            }

            return new Checkpoint(model, config, tensors);
        }
    }


    public void check(final String expectedModel, final Map<String, Integer> expectedConfig, final List<String> expectedNames) {
        if(!model.equals(expectedModel)) {
            throw new IllegalArgumentException("Expected a " + expectedModel + " checkpoint, got " + model);
        }

        for(final Map.Entry<String, Integer> entry : expectedConfig.entrySet()) {
            final Integer stored = config.get(entry.getKey());
            if(stored == null) throw new IllegalArgumentException("Checkpoint is missing " + entry.getKey());
            if(stored.intValue() != entry.getValue()) {
                throw new IllegalArgumentException(
                    entry.getKey() + " is " + stored + " in the checkpoint and " + entry.getValue() + " in the model"
                );
            }
        }
        if(config.size() != expectedConfig.size()) throw new IllegalArgumentException("Checkpoint config does not match the model");
        if(tensors.size() != expectedNames.size()) throw new IllegalArgumentException("Checkpoint parameter count does not match the model");

        for(final String name : expectedNames) {
            if(!tensors.containsKey(name)) throw new IllegalArgumentException("Checkpoint is missing " + name);
        }
    }

    public void copyInto(final String name, final Variable parameter) {
        final Tensor stored = tensors.get(name);
        if(stored == null) throw new IllegalArgumentException("Checkpoint is missing " + name);
        parameter.data().copyFrom(stored);
    }

    public static List<String> namesOf(final List<Named> parameters) {
        final List<String> names = new ArrayList<>();
        for(final Named parameter : parameters) names.add(parameter.name());
        return names;
    }

    public static List<Variable> variablesOf(final List<Named> parameters) {
        final List<Variable> variables = new ArrayList<>();
        for(final Named parameter : parameters) variables.add(parameter.variable());
        return variables;
    }


    public static record Named(String name, Variable variable) {}


    private static Path resolve(final String relativePath) { // used to resolve the path to ckpt file (thx to Stackoverflow :))
        return Path.of(System.getProperty("user.dir")).resolve(relativePath).normalize();
    }
}
