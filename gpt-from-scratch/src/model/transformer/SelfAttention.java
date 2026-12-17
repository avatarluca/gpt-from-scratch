package src.model.transformer;

import java.util.ArrayList;
import java.util.List;

import src.autograd.Variable;
import src.math.Tensor;
import src.nn.Linear;
import src.nn.Module;

/*
Causal multi-head self-attention.

The score between position t and an earlier position s is q_t · k_s / sqrt(d)
*/
public final class SelfAttention extends Module {
    private final int heads;
    private final int headSize;
    private final Linear qkv;
    private final Linear projection;


    public SelfAttention(final int embeddingSize, final int heads, final java.util.Random random) {
        if(heads < 1 || embeddingSize % heads != 0) {
            throw new IllegalArgumentException("Embedding size must be divisible by the number of heads");
        }

        this.heads = heads;
        this.headSize = embeddingSize / heads;
        this.qkv = new Linear(embeddingSize, 3 * embeddingSize, Math.sqrt(1.0 / embeddingSize), random);
        // a (really) small output projection keeps the residual branch near zero at start
        this.projection = new Linear(embeddingSize, embeddingSize, 0.02, random);
    }


    public Variable forward(final Variable input) {
        if(input.data().rank() != 2 || input.data().dimension(1) != heads * headSize) {
            throw new IllegalArgumentException("Attention expects shape (time, embedding)");
        }

        final int time = input.data().dimension(0);
        final int embedding = heads * headSize;
        final Variable mixed = qkv.forward(input);
        final Variable query = mixed.sliceColumns(0, embedding);
        final Variable key = mixed.sliceColumns(embedding, 2 * embedding);
        final Variable value = mixed.sliceColumns(2 * embedding, 3 * embedding);
        final Variable mask = Variable.constant(causalMask(time));
        final double scale = 1.0 / Math.sqrt(headSize);
        final List<Variable> outputs = new ArrayList<>();

        for(int head = 0; head < heads; head++) {
            final int start = head * headSize;
            final int end = start + headSize;
            final Variable scores = query.sliceColumns(start, end)
                .matmul(key.sliceColumns(start, end).transpose())
                .multiply(scale)
                .add(mask);
            outputs.add(scores.softmax().matmul(value.sliceColumns(start, end)));
        }

        return projection.forward(Variable.concatColumns(outputs));
    }

    public Linear qkv() {
        return qkv;
    }

    public Linear projection() {
        return projection;
    }

    @Override public List<Variable> parameters() {
        final List<Variable> parameters = new ArrayList<>();
        parameters.addAll(qkv.parameters());
        parameters.addAll(projection.parameters());
        return parameters;
    }


    private static Tensor causalMask(final int time) {
        final Tensor mask = Tensor.zeros(time, time);
        for(int row = 0; row < time; row++) {
            for(int column = row + 1; column < time; column++) mask.set(-1.0e9, row, column);
        }
        return mask;
    }
}
