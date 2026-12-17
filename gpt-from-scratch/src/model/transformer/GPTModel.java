package src.model.transformer;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import src.autograd.Variable;
import src.io.Checkpoint;
import src.math.Tensor;
import src.nn.Embedding;
import src.nn.Linear;
import src.nn.Module;


/*
Decoder-only transformer (I used same shape as GPT so we can add here other architectures as well (TODO))
*/
public final class GPTModel extends Module {
    private final int vocabularySize;
    private final int contextSize;
    private final int embeddingSize;
    private final int heads;
    private final Embedding tokens;
    private final Embedding positions;
    private final List<TransformerBlock> blocks;
    private final LayerNorm norm;
    private final Linear readout;
    private final Random random;


    public GPTModel(
        final int vocabularySize,
        final int contextSize,
        final int embeddingSize,
        final int heads,
        final int layers
    ) {
        this(vocabularySize, contextSize, embeddingSize, heads, layers, new Random());
    }

    public GPTModel(
        final int vocabularySize,
        final int contextSize,
        final int embeddingSize,
        final int heads,
        final int layers,
        final Random random
    ) {
        if(vocabularySize < 1 || contextSize < 1 || embeddingSize < 1 || layers < 1) {
            throw new IllegalArgumentException("Model sizes must be positive");
        }
        if(random == null) throw new IllegalArgumentException("random must not be null");

        this.vocabularySize = vocabularySize;
        this.contextSize = contextSize;
        this.embeddingSize = embeddingSize;
        this.heads = heads;
        this.random = random;
        this.tokens = new Embedding(vocabularySize, embeddingSize, 0.02, random);
        this.positions = new Embedding(contextSize, embeddingSize, 0.02, random);
        this.blocks = new ArrayList<>();
        for(int layer = 0; layer < layers; layer++) blocks.add(new TransformerBlock(embeddingSize, heads, random));
        this.norm = new LayerNorm(embeddingSize);
        this.readout = new Linear(embeddingSize, vocabularySize, 0.02, random);
    }


    public Variable loss(final Tensor inputs, final Tensor targets) {
        if(inputs.rank() != 2 || targets.rank() != 2) throw new IllegalArgumentException("inputs and targets must have shape (batch, time)");
        if(inputs.dimension(0) != targets.dimension(0) || inputs.dimension(1) != targets.dimension(1)) {
            throw new IllegalArgumentException("inputs and targets must have the same shape");
        }
        if(inputs.dimension(1) > contextSize) throw new IllegalArgumentException("Sequence is longer than the context");

        final int batch = inputs.dimension(0);
        Variable total = null;
        for(int index = 0; index < batch; index++) {
            final Variable logits = forward(row(inputs, index));
            final Variable stepLoss = Variable.crossEntropy(logits, row(targets, index));
            total = total == null ? stepLoss : total.add(stepLoss);
        }
        return total.multiply(1.0 / batch);
    }

    public List<Integer> generate(final Tensor seed, final int maxNewTokens) {
        if(seed.rank() != 1) throw new IllegalArgumentException("Seed must be a tokn sequence");
        if(seed.size() < 1) throw new IllegalArgumentException("Seed must contain a token");
        if(maxNewTokens < 0) throw new IllegalArgumentException("maxNewTokens must be non neg");

        final List<Integer> generated = new ArrayList<>();
        for(int i = 0; i < seed.size(); i++) generated.add((int) seed.get(i));

        for(int step = 0; step < maxNewTokens; step++) {
            final int window = Math.min(contextSize, generated.size());
            final double[] tokens = new double[window];
            final int offset = generated.size() - window;
            for(int i = 0; i < window; i++) tokens[i] = generated.get(offset + i);

            final Variable logits = forward(Tensor.fromArray(tokens));
            final int next = sample(logits.data().getRow(window - 1));
            generated.add(next);
        }

        return generated;
    }

    public void save(final String path) throws IOException {
        Checkpoint.save(path, "transformer", config(), Checkpoint.namesOf(namedParameters()), Checkpoint.variablesOf(namedParameters()));
    }

    public void load(final String path) throws IOException {
        final Checkpoint checkpoint = Checkpoint.load(path);
        final List<Checkpoint.Named> parameters = namedParameters();
        checkpoint.check("transformer", config(), Checkpoint.namesOf(parameters));
        for(final Checkpoint.Named parameter : parameters) checkpoint.copyInto(parameter.name(), parameter.variable());
    }

    @Override public List<Variable> parameters() {
        return Checkpoint.variablesOf(namedParameters());
    }


    private Variable forward(final Tensor tokenRow) {
        final int time = tokenRow.size();
        final double[] positionIds = new double[time];
        for(int i = 0; i < time; i++) positionIds[i] = i;

        Variable hidden = tokens.forward(tokenRow).add(positions.forward(Tensor.fromArray(positionIds)));
        for(final TransformerBlock block : blocks) hidden = block.forward(hidden);
        return readout.forward(norm.forward(hidden));
    }

    private static Tensor row(final Tensor matrix, final int index) {
        final double[] values = new double[matrix.dimension(1)];
        for(int column = 0; column < values.length; column++) values[column] = matrix.get(index, column);
        return Tensor.fromArray(values);
    }

    private int sample(final Tensor logits) {
        final Tensor probabilities = logits.softmax();
        final double draw = random.nextDouble();
        double cumulative = 0.0;
        for(int token = 0; token < probabilities.size(); token++) {
            cumulative += probabilities.get(token);
            if(draw < cumulative) return token;
        }
        return vocabularySize - 1;
    }

    private Map<String, Integer> config() {
        final Map<String, Integer> config = new LinkedHashMap<>();
        config.put("vocabulary", vocabularySize);
        config.put("context", contextSize);
        config.put("embedding", embeddingSize);
        config.put("heads", heads);
        config.put("layers", blocks.size());
        return config;
    }

    private List<Checkpoint.Named> namedParameters() {
        final List<Checkpoint.Named> parameters = new ArrayList<>();
        parameters.add(new Checkpoint.Named("token.weight", tokens.weight()));
        parameters.add(new Checkpoint.Named("position.weight", positions.weight()));
        for(int layer = 0; layer < blocks.size(); layer++) {
            final String prefix = "block." + layer + ".";
            final TransformerBlock block = blocks.get(layer);
            parameters.add(new Checkpoint.Named(prefix + "ln1.weight", block.attentionNorm().weight()));
            parameters.add(new Checkpoint.Named(prefix + "ln1.bias", block.attentionNorm().bias()));
            parameters.add(new Checkpoint.Named(prefix + "attn.qkv.weight", block.attention().qkv().weight()));
            parameters.add(new Checkpoint.Named(prefix + "attn.qkv.bias", block.attention().qkv().bias()));
            parameters.add(new Checkpoint.Named(prefix + "attn.proj.weight", block.attention().projection().weight()));
            parameters.add(new Checkpoint.Named(prefix + "attn.proj.bias", block.attention().projection().bias()));
            parameters.add(new Checkpoint.Named(prefix + "ln2.weight", block.feedForwardNorm().weight()));
            parameters.add(new Checkpoint.Named(prefix + "ln2.bias", block.feedForwardNorm().bias()));
            parameters.add(new Checkpoint.Named(prefix + "ff.expand.weight", block.feedForward().expand().weight()));
            parameters.add(new Checkpoint.Named(prefix + "ff.expand.bias", block.feedForward().expand().bias()));
            parameters.add(new Checkpoint.Named(prefix + "ff.project.weight", block.feedForward().project().weight()));
            parameters.add(new Checkpoint.Named(prefix + "ff.project.bias", block.feedForward().project().bias()));
        }
        parameters.add(new Checkpoint.Named("ln.weight", norm.weight()));
        parameters.add(new Checkpoint.Named("ln.bias", norm.bias()));
        parameters.add(new Checkpoint.Named("readout.weight", readout.weight()));
        parameters.add(new Checkpoint.Named("readout.bias", readout.bias()));
        return parameters;
    }
}
