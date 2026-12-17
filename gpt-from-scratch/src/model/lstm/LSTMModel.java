package src.model.lstm;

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
Next-token LSTM.

The RNN overwrites its hidden state on every step so a value has to survive a tanh at each token.
The LSTM keeps a cell c_t and changes it through gates:

    i_t = sigmoid(e_t W_xi + h_{t-1} W_hi + b_i)
    f_t = sigmoid(e_t W_xf + h_{t-1} W_hf + b_f)
    g_t = tanh(e_t W_xg + h_{t-1} W_hg + b_g)
    o_t = sigmoid(e_t W_xo + h_{t-1} W_ho + b_o)
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)

and f_t decides how much of the old cell remains
*/
public final class LSTMModel extends Module {
    private final int vocabularySize;
    private final int embeddingSize;
    private final int hiddenSize;
    private final Embedding embedding;
    private final Linear inputGate;
    private final Linear inputRecurrent;
    private final Linear forgetGate;
    private final Linear forgetRecurrent;
    private final Linear cellGate;
    private final Linear cellRecurrent;
    private final Linear outputGate;
    private final Linear outputRecurrent;
    private final Linear readout;
    private final Random random;


    public LSTMModel(final int vocabularySize, final int embeddingSize, final int hiddenSize) {
        this(vocabularySize, embeddingSize, hiddenSize, new Random());
    }

    public LSTMModel(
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

        final double inputScale = Math.sqrt(1.0 / embeddingSize);
        final double hiddenScale = Math.sqrt(1.0 / hiddenSize);
        this.inputGate = gate(embeddingSize, hiddenSize, inputScale, random, 0.0);
        this.inputRecurrent = gate(hiddenSize, hiddenSize, hiddenScale, random, 0.0);
        // A forget bias of 1 starts the cell open, so the first steps remember something.
        this.forgetGate = gate(embeddingSize, hiddenSize, inputScale, random, 1.0);
        this.forgetRecurrent = gate(hiddenSize, hiddenSize, hiddenScale, random, 0.0);
        this.cellGate = gate(embeddingSize, hiddenSize, inputScale, random, 0.0);
        this.cellRecurrent = gate(hiddenSize, hiddenSize, hiddenScale, random, 0.0);
        this.outputGate = gate(embeddingSize, hiddenSize, inputScale, random, 0.0);
        this.outputRecurrent = gate(hiddenSize, hiddenSize, hiddenScale, random, 0.0);
        this.readout = new Linear(hiddenSize, vocabularySize, 0.01, random);
    }


    public Variable loss(final Tensor inputs, final Tensor targets) {
        if(inputs.rank() != 2 || targets.rank() != 2) throw new IllegalArgumentException("inputs and targets must have shape (batch, time)");
        if(inputs.dimension(0) != targets.dimension(0) || inputs.dimension(1) != targets.dimension(1)) throw new IllegalArgumentException("inputs and targets must have the same shape");

        final int batch = inputs.dimension(0);
        final int time = inputs.dimension(1);
        State state = initialState(batch);
        Variable total = null;

        for(int step = 0; step < time; step++) {
            state = step(state, column(inputs, step));
            final Variable stepLoss = Variable.crossEntropy(readout.forward(state.hidden()), column(targets, step));
            total = total == null ? stepLoss : total.add(stepLoss);
        }

        return total.multiply(1.0 / time);
    }

    public List<Integer> generate(final Tensor seed, final int maxNewTokens) {
        if(seed.rank() != 1) throw new IllegalArgumentException("Seed must be a token sequence");
        if(seed.size() < 1) throw new IllegalArgumentException("Seed must contain a token");
        if(maxNewTokens < 0) throw new IllegalArgumentException("maxNewTokens must be non neg");

        State state = initialState(1);
        final List<Integer> generated = new ArrayList<>();

        for(int i = 0; i < seed.size(); i++) {
            final int token = (int) seed.get(i);
            generated.add(token);
            state = detach(step(state, tokenColumn(token)));
        }

        for(int n = 0; n < maxNewTokens; n++) {
            final int next = sample(readout.forward(state.hidden()).data().getRow(0));
            generated.add(next);
            state = detach(step(state, tokenColumn(next)));
        }

        return generated;
    }

    public void save(final String path) throws IOException {
        Checkpoint.save(path, "lstm", config(), Checkpoint.namesOf(namedParameters()), Checkpoint.variablesOf(namedParameters()));
    }

    public void load(final String path) throws IOException {
        final Checkpoint checkpoint = Checkpoint.load(path);
        final List<Checkpoint.Named> parameters = namedParameters();
        checkpoint.check("lstm", config(), Checkpoint.namesOf(parameters));
        for(final Checkpoint.Named parameter : parameters) checkpoint.copyInto(parameter.name(), parameter.variable());
    }

    @Override public List<Variable> parameters() {
        return Checkpoint.variablesOf(namedParameters());
    }


    private State step(final State state, final Tensor tokens) { // we perform the forward pass here
        final Variable embedded = embedding.forward(tokens);
        final Variable input = gate(inputGate, inputRecurrent, embedded, state.hidden()).sigmoid();
        final Variable forget = gate(forgetGate, forgetRecurrent, embedded, state.hidden()).sigmoid();
        final Variable candidate = gate(cellGate, cellRecurrent, embedded, state.hidden()).tanh();
        final Variable output = gate(outputGate, outputRecurrent, embedded, state.hidden()).sigmoid();
        final Variable cell = forget.multiply(state.cell()).add(input.multiply(candidate));
        final Variable hidden = output.multiply(cell.tanh());
        return new State(hidden, cell);
    }

    private Variable gate(final Linear input, final Linear recurrent, final Variable embedded, final Variable hidden) {
        return input.forward(embedded).add(recurrent.forward(hidden));
    }

    private State initialState(final int batch) {
        final Variable zeros = Variable.constant(Tensor.zeros(batch, hiddenSize));
        return new State(zeros, zeros);
    }

    private State detach(final State state) {
        return new State(detach(state.hidden()), detach(state.cell()));
    }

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

    private Linear gate(
        final int inFeatures,
        final int outFeatures,
        final double scale,
        final Random random,
        final double bias
    ) { 
        final Linear layer = new Linear(inFeatures, outFeatures, scale, random);
        for(int i = 0; i < layer.bias().data().size(); i++) layer.bias().data().setFlat(i, bias);
        return layer;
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
        addGate(parameters, "input", inputGate, inputRecurrent);
        addGate(parameters, "forget", forgetGate, forgetRecurrent);
        addGate(parameters, "cell", cellGate, cellRecurrent);
        addGate(parameters, "output", outputGate, outputRecurrent);
        parameters.add(new Checkpoint.Named("readout.weight", readout.weight()));
        parameters.add(new Checkpoint.Named("readout.bias", readout.bias()));
        return parameters;
    }

    private static void addGate(final List<Checkpoint.Named> parameters, final String name, final Linear input, final Linear recurrent) {
        parameters.add(new Checkpoint.Named(name + ".weight", input.weight()));
        parameters.add(new Checkpoint.Named(name + ".bias", input.bias()));
        parameters.add(new Checkpoint.Named(name + ".recurrent.weight", recurrent.weight()));
        parameters.add(new Checkpoint.Named(name + ".recurrent.bias", recurrent.bias()));
    }

    private record State(Variable hidden, Variable cell) {}
}
