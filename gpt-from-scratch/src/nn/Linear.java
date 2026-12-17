package src.nn;

import java.util.List;
import java.util.Random;

import src.autograd.Variable;


/*
y = xW + b.
NOTE: Weight has shape (inFeatures, outFeatures) so batch of row vectors can be multipled from the left
*/
public final class Linear extends Module {
    private final Variable weight;
    private final Variable bias;


    public Linear(
        final int inFeatures,
        final int outFeatures,
        final double standardDeviation,
        final Random random
    ) {
        if(inFeatures < 1 || outFeatures < 1) throw new IllegalArgumentException("Layer sizes must be positive");

        this.weight = Variable.randn(standardDeviation, random, inFeatures, outFeatures);
        this.bias = Variable.zeros(outFeatures);
    }


    public Variable forward(final Variable input) {
        final Variable features = input.data().rank() == 1
            ? input.reshape(1, input.data().size())
            : input;

        if(features.data().rank()!= 2) throw new IllegalArgumentException("Linear expects a vector or a batch of vectors");
        if(features.data().dimension(1) != weight.data().dimension(0)) throw new IllegalArgumentException("Expected " + weight.data().dimension(0) + " features, got " + features.data().dimension(1));

        return features.matmul(weight).add(bias);
    }

    public Variable weight() { // not needed in MLP
        return weight;
    }

    public Variable bias() { // not needed in MLP
        return bias;
    }

    @Override public List<Variable> parameters() {
        return List.of(weight, bias);
    }
}
