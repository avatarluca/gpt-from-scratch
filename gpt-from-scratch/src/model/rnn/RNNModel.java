package src.model.rnn;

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
Next-token RNN
*/
public final class RNNModel extends Module {
    private final int vocabularySize;
    private final int embeddingSize;
    private final int hiddenSize;
    private final Embedding embedding;
    private final Linear inputToHidden;
    private final Linear recurrent;
    private final Linear output;
    private final Random random;


    public RNNModel(final int vocabularySize, final int embeddingSize, final int hiddenSize) {
        this(vocabularySize, embeddingSize, hiddenSize, new Random());
    }

    public RNNModel(
        final int vocabularySize,
        final int embeddingSize,
        final int hiddenSize,
        final Random random
    ) {
        if(vocabularySize < 1 || embeddingSize < 1 || hiddenSize < 1) throw new IllegalArgumentException("Model sizes must be positive");
        if(random == null) throw new IllegalArgumentException("random must not be null");

         this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;
        this.random = random;
        this.embedding = new Embedding(vocabularySize, embeddingSize, 0.1, random);
        this.inputToHidden = new Linear(embeddingSize, hiddenSize, Math.sqrt(1.0 / embeddingSize), random);
        this.recurrent = new Linear(hiddenSize, hiddenSize, Math.sqrt(1.0 / hiddenSize), random);
        this.output = new Linear(hiddenSize, vocabularySize, 0.01, random);
    }


    public Variable loss(final Tensor inputs, final Tensor targets) {
        if(inputs.rank() != 2 || targets.rank() != 2) throw new IllegalArgumentException("inputs and targets must have shape (batch, time)");
        if(inputs.dimension(0) != targets.dimension(0) || inputs.dimension(1) != targets.dimension(1)) {
            throw new IllegalArgumentException("inputs and targets must have the same shape");
        }

        final int batch = inputs.dimension(0);
        final int time = inputs.dimension(1);


        Variable hidden = initialState(batch);
        Variable total = null;

        for(int step = 0; step < time; step++) {
            hidden = step(hidden, column(inputs, step));
            final Variable stepLoss = Variable.crossEntropy(output.forward(hidden), column(targets, step));
            total = total == null ? stepLoss : total.add(stepLoss);
        }

        return total.multiply(1.0 / time);
    }

    public List<Integer> generate(final Tensor seed, final int maxNewTokens) {
        if(seed.rank() != 1) throw new IllegalArgumentException("Seed must be a token sequence");
        if(seed.size() < 1) throw new IllegalArgumentException("Seed must contain a token");
        if(maxNewTokens < 0) throw new IllegalArgumentException("maxNewTokens must be non neg");

        Variable hidden = initialState(1);
        final List<Integer> generated = new ArrayList<>();

        for(int i = 0; i < seed.size(); i++) {
            final int token = (int) seed.get(i);
            generated.add(token);
            hidden = detach(step(hidden, tokenColumn(token)));
        }

        for(int step = 0; step < maxNewTokens; step++) {
            final int next = sample(output.forward(hidden).data().getRow(0));
            generated.add(next);

            hidden = detach(step(hidden, tokenColumn(next)));
        }

        return generated;
    }

    public void save(final String path) throws IOException {
        Checkpoint.save(path, "rnn", config(), Checkpoint.namesOf(namedParameters()), Checkpoint.variablesOf(namedParameters()));
    }

    public void load(final String path) throws IOException {
        final Checkpoint checkpoint = Checkpoint.load(path);
        final List<Checkpoint.Named> parameters = namedParameters();
        checkpoint.check("rnn", config(), Checkpoint.namesOf(parameters));
        for(final Checkpoint.Named parameter : parameters) checkpoint.copyInto(parameter.name(), parameter.variable());
    }

    @Override public List<Variable> parameters() {
        return Checkpoint.variablesOf(namedParameters());
    }


    private Variable step(final Variable hidden, final Tensor tokens) {
        final Variable embedded = embedding.forward(tokens);
        return inputToHidden.forward(embedded).add(recurrent.forward(hidden)).tanh();
    }

    private Variable initialState(final int batch) {
        return Variable.constant(Tensor.zeros(batch, hiddenSize));
    }

    /*
    Generation only needs the value of h_t. Dropping the tape here keeps the
    state from holding every previous prompt token in memory.
    */
    private Variable detach(final Variable value) {
        final Tensor copy = Tensor.zeros(value.data().shape());
        copy.copyFrom(value.data());
        return Variable.constant(copy);
    }

    private Tensor tokenColumn(final int token) {
        return Tensor.fromArray(new double[]{token});
    }

    private static Tensor column(final Tensor matrix, final int index) {
        final double[] values = new double[matrix.dimension(0)];
        for(int row = 0; row < values.length; row++) values[row] = matrix.get(row, index);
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
        config.put("embedding", embeddingSize);
        config.put("hidden", hiddenSize);
        return config;
    }

    private List<Checkpoint.Named> namedParameters() {
        final List<Checkpoint.Named> parameters = new ArrayList<>();
        parameters.add(new Checkpoint.Named("embedding.weight", embedding.weight()));
        parameters.add(new Checkpoint.Named("input.weight", inputToHidden.weight()));
        parameters.add(new Checkpoint.Named("input.bias", inputToHidden.bias()));

        parameters.add(new Checkpoint.Named("recurrent.weight", recurrent.weight()));
        parameters.add(new Checkpoint.Named("recurrent.bias", recurrent.bias()));

        parameters.add(new Checkpoint.Named("output.weight", output.weight()));
        parameters.add(new Checkpoint.Named("output.bias", output.bias()));
        return parameters;
    }
}
