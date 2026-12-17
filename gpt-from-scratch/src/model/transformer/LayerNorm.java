package src.model.transformer;

import java.util.List;

import src.autograd.Variable;
import src.math.Tensor;
import src.nn.Module;

/*
Normalizes each row to mean 0 and variance 1, then applies learned scale and shift.
Pre-norm blocks use this before attention and before the feed foward layer
*/
public final class LayerNorm extends Module {
    private static final double EPSILON = 1e-5;

    private final Variable weight;
    private final Variable bias;


    public LayerNorm(final int size) {
        if(size < 1) throw new IllegalArgumentException("LayerNorm size must be positive");
        this.weight = Variable.parameter(Tensor.ones(size));
        this.bias = Variable.zeros(size);
    }


    public Variable forward(final Variable input) {
        return input.layerNorm(weight, bias, EPSILON);
    }

    public Variable weight() {
        return weight;
    }

    public Variable bias() {
        return bias;
    }

    @Override public List<Variable> parameters() {
        return List.of(weight, bias);
    }
}
