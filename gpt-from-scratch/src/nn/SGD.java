package src.nn;

import java.util.List;

import src.autograd.Variable;


/*
Stochastic Gradient Descent (w := w - learningRate * dL/dw).
*/
public final class SGD {
    private final List<Variable> parameters;
    private final double learningRate;


    public SGD(final List<Variable> parameters, final double learningRate) {
        if(parameters == null || parameters.isEmpty()) throw new IllegalArgumentException("SGD needs at least one parameter");
        if(learningRate <= 0.0) throw new IllegalArgumentException("Learning rate must be positive");

        this.parameters = List.copyOf(parameters);
        this.learningRate = learningRate;
    }


    public void step() {
        for(final Variable parameter : parameters) {
            if(parameter.grad() == null) continue;
            parameter.data().addInPlace(parameter.grad(), -learningRate); // - alpha * grad
        }
    }
}
