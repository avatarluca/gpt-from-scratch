package src.model.transformer;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.nn.Module;

/*
One decoder block pre-norm

x = x + Attention(Norm(x))
x = x + FeedForward(Norm(x))

(Recall: the residual add is what lets gradient skip a sublayer when that sublayer is not useful yet)
*/
public final class TransformerBlock extends Module {
    private final LayerNorm attentionNorm;
    private final SelfAttention attention;
    private final LayerNorm feedForwardNorm;
    private final FeedForward feedForward;


    public TransformerBlock(final int embeddingSize, final int heads, final Random random) {
        this.attentionNorm = new LayerNorm(embeddingSize);
        this.attention = new SelfAttention(embeddingSize, heads, random);
        this.feedForwardNorm = new LayerNorm(embeddingSize);
        this.feedForward = new FeedForward(embeddingSize, random);
    }


    public Variable forward(final Variable input) {
        final Variable attended = attention.forward(attentionNorm.forward(input));
        final Variable withAttention = input.add(attended);
        final Variable transformed = feedForward.forward(feedForwardNorm.forward(withAttention));
        return withAttention.add(transformed);
    }

    public LayerNorm attentionNorm() {
        return attentionNorm;
    }

    public SelfAttention attention() {
        return attention;
    }

    public LayerNorm feedForwardNorm() {
        return feedForwardNorm;
    }

    public FeedForward feedForward() {
        return feedForward;
    }

    @Override public List<Variable> parameters() {
        final List<Variable> parameters = new ArrayList<>();
        parameters.addAll(attentionNorm.parameters());
        parameters.addAll(attention.parameters());
        parameters.addAll(feedForwardNorm.parameters());
        parameters.addAll(feedForward.parameters());
        return parameters;
    }
}
