package src.nn;

import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.math.Tensor;


/*
Creates a learned vector per token. We can then use this to embed the tokens into a vector space.
*/
public final class Embedding extends Module {
    private final Variable weight;
    private final int embeddingSize;


    public Embedding(
        final int vocabularySize,
        final int embeddingSize,
        final double standardDeviation,
        final Random random
    ) {
        if(vocabularySize < 1 || embeddingSize < 1) throw new IllegalArgumentException("Embedding shape must be positive");

        this.embeddingSize = embeddingSize;
        this.weight = Variable.randn(standardDeviation, random, vocabularySize, embeddingSize);
    }


    public Variable forward(final Tensor indices) {
        return weight.embedding(indices);
    }

    public int embeddingSize() {
        return embeddingSize;
    }

    public Variable weight() {
        return weight;
    }

    @Override public List<Variable> parameters() {
        return List.of(weight);
    }
}
