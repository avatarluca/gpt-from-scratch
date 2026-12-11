package src.model.mlp;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.math.Tensor;
import src.nn.Embedding;
import src.nn.Linear;
import src.nn.Module;


/*
Next-token MLP (smallest model past a bigram).

A bigram reads one token. This model reads a whole context window so we embed every token, concatenate the vectors, then 
    hidden = tanh(x W1 + b1) // hidden layer
    logits = hidden W2 + b2 // output layer
The same cross entropy as the bigram trains every weight through my autograd implementation.
*/
public final class MLPModel extends Module {
    private final int vocabularySize;
    private final int contextSize;
    private final int embeddingSize;
    private final Embedding embedding;
    private final Linear hidden;
    private final Linear output;
    private final Random random;


    public MLPModel(
        final int vocabularySize,
        final int contextSize,
        final int embeddingSize,
        final int hiddenSize
    ) {
        this(vocabularySize, contextSize, embeddingSize, hiddenSize, new Random());
    }

    public MLPModel(
        final int vocabularySize,
        final int contextSize,
        final int embeddingSize,
        final int hiddenSize,
        final Random random
    ) {
        if(vocabularySize < 1 || contextSize < 1 || embeddingSize < 1 || hiddenSize < 1) throw new IllegalArgumentException("Model sizes must be positive");
        if(random == null) throw new IllegalArgumentException("random must not be null");

        this.vocabularySize = vocabularySize;
        this.contextSize = contextSize;
        this.embeddingSize = embeddingSize;
        this.random = random;
        this.embedding = new Embedding(vocabularySize, embeddingSize, 1.0, random);

        final int flatSize = contextSize * embeddingSize;
        // fan-in Xavier keeps the tanh argument near unit variance.
        this.hidden = new Linear(flatSize, hiddenSize, Math.sqrt(1.0 / flatSize), random);
        // small readout so the initial distribution is nearly unifrm and the loss starts near log(|V|)
        this.output = new Linear(hiddenSize, vocabularySize, 0.01, random);
    }


    public Variable forward(final Tensor contexts) {
        if(contexts.rank() != 2 || contexts.dimension(1) != contextSize) throw new IllegalArgumentException("Expected contexts with shape (batch, " + contextSize + ")");}

        final int batch = contexts.dimension(0);
        final Variable embedded = embedding.forward(contexts);
        final Variable flat = embedded.reshape(batch, contextSize * embeddingSize);
        return output.forward(hidden.forward(flat).tanh());
    }

    public Variable loss(final Tensor contexts, final Tensor targets) {
        if(contexts.rank() != 2 || targets.rank() != 1 || targets.size() != contexts.dimension(0)) throw new IllegalArgumentException("Each context row needs exactly one target");

        return Variable.crossEntropy(forward(contexts), targets);
    }

    public List<Integer> generate(final Tensor seed, final int maxNewTokens) {
        if(seed.rank() != 1) throw new IllegalArgumentException("Seed must be a token sequence");
        if(seed.size() <contextSize) throw new IllegalArgumentException("Seed is shorter than the context window");
        if(maxNewTokens < 0) throw new IllegalArgumentException("maxNewTokens must be non neg");

        final int[] window = new int[contextSize];
        final List<Integer> generated = new ArrayList<>();
        for(int i = 0; i < contextSize; i++) {
            window[i] = (int)seed.get(i);
            generated.add(window[i]);
        }

        for(int step = 0; step < maxNewTokens; step++) {
            final double[] contextValues = new double[contextSize];
            for(int i = 0; i < contextSize; i++) contextValues[i] = window[i];

            final Tensor context = Tensor.fromArray(contextValues).reshape(1, contextSize);
            final int next = sample(forward(context).data().getRow(0));
            generated.add(next);

            System.arraycopy(window, 1, window, 0, contextSize - 1);
            window[contextSize - 1] = next;
        }

        return generated;
    }

    @Override public List<Variable> parameters() {
        final List<Variable> parameters = new ArrayList<>();
        parameters.addAll(embedding.parameters());
        parameters.addAll(hidden.parameters());
        parameters.addAll(output.parameters());
        return parameters;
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
}
