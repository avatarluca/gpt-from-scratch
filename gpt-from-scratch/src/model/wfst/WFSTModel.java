package src.model.wfst;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.math.Tensor;

/*
Bigram language model written as a WFST.
*/
public final class WFSTModel {
    private final WFST machine;
    private final int vocabularySize;
    private final Random random = new Random();


    public WFSTModel(final WFST machine, final int vocabularySize) {
        this.machine = machine;
        this.vocabularySize = vocabularySize;
    }


    public WFST machine() {
        return machine;
    }

    public double loss(final Tensor data) {
        if(data.size() < 2) throw new IllegalArgumentException("Need at least two tokens");

        double total = 0.0;
        int used = 0;
        for(int i = 0; i < data.size() - 1; i++) {
            final Double weight = transitionWeight((int) data.get(i), (int) data.get(i + 1));
            if(weight == null) continue;
            total += weight;
            used++;
        }

        if(used == 0) throw new IllegalStateException("No attested transitions to score");
        return total / used;
    }

    public Arc bestArc(final int state) {
        Arc best = null;
        for(final Arc arc : machine.arcsFrom(state)) {
            if(best == null || machine.semiring().prefers(arc.weight(), best.weight())) best = arc;
        }
        if(best == null) throw new IllegalStateException("State " + state + " has no outgoing arc");
        return best;
    }

    public List<Integer> generate(final int startToken, final int maxTokens) {
        if(startToken < 0 || startToken >= vocabularySize) throw new IllegalArgumentException("Start token is outside the vocabulary");
        if(maxTokens < 0) throw new IllegalArgumentException("maxTokens must be non neg");

        final List<Integer> generated = new ArrayList<>();
        int state = startToken;
        generated.add(state);

        for(int i = 0; i < maxTokens; i++) {
            final List<Arc> outgoing = machine.arcsFrom(state);
            if(outgoing.isEmpty()) break;

            final Arc next = sample(outgoing);
            state = next.to();
            generated.add(next.output());
        }

        return generated;
    }

    public WFST compose(final WFST other) {
        return machine.compose(other);
    }


    private Double transitionWeight(final int from, final int to) {
        Double best = null;
        for(final Arc arc : machine.arcsFrom(from)) {
            if(arc.output() != to) continue;
            if(best == null || machine.semiring().prefers(arc.weight(), best)) best = arc.weight();
        }
        return best;
    }

    /*
    weight is -log p, so exp(-weight) brings the probability back.
    The draw is over those probabilities, same cumulative trick as the bigram sampler.
    */
    private Arc sample(final List<Arc> outgoing) {
        double total = 0.0;
        final double[] probability = new double[outgoing.size()];
        for(int i = 0; i < outgoing.size(); i++) {
            probability[i] = Math.exp(-outgoing.get(i).weight());
            total += probability[i];
        }

        double draw = random.nextDouble() * total;
        for(int i = 0; i < outgoing.size(); i++) {
            draw -= probability[i];
            if(draw < 0.0) return outgoing.get(i);
        }

        return outgoing.get(outgoing.size() - 1);
    }
}
