package src.model.transformer;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.nn.Linear;
import src.nn.Module;

public final class FeedForward extends Module {
    private final Linear expand;
    private final Linear project;


    public FeedForward(final int embeddingSize, final Random random) {
        this.expand = new Linear(embeddingSize, 4 * embeddingSize, Math.sqrt(1.0 / embeddingSize), random);
        this.project = new Linear(4 * embeddingSize, embeddingSize, 0.02, random);
    }


    public Variable forward(final Variable input) {
        return project.forward(expand.forward(input).relu());
    }

    public Linear expand() {
        return expand;
    }

    public Linear project() {
        return project;
    }

    @Override public List<Variable> parameters() {
        final List<Variable> parameters = new ArrayList<>();
        parameters.addAll(expand.parameters());
        parameters.addAll(project.parameters());
        return parameters;
    }
}
