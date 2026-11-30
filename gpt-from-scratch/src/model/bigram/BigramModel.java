package src.model.bigram;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.math.Tensor;

/*
Responsible for architecture and calculations, i.e.
init W, forwardpass, softmax, loss and text generation.
*/
public class BigramModel {
    private final int VOCABULARY_SIZE;
    private final Tensor W;
    private final Random rand = new Random();


    public BigramModel(final int VOCABULARY_SIZE) {
        this.VOCABULARY_SIZE = VOCABULARY_SIZE;
        this.W = new Tensor(new int[]{VOCABULARY_SIZE, VOCABULARY_SIZE}); // W \in R^{|V|x|V|}
    
        initializeWeights();
    }


    /*
    * Initialize weights with small random values instead of zero.
    *
    * Random initialization breaks symmetry: if all weights were zero,
    * all logits would be identical distributed and the model would initially predict
    * every token with the same probability. Random values allow the model
    * to learn different weights for different token transitions.
    *
    * Small values keep the initial logits close to zero, resulting in
    * a probability distribution that is approximately uniform.
    */
    private void initializeWeights() {
        final Random random = new Random();

        for(int i = 0; i < this.VOCABULARY_SIZE; i++) {
            for (int j = 0; j < this.VOCABULARY_SIZE; j++) {
                final double value = random.nextGaussian() * 0.01;
                W.set(value, i, j);
            }
        }
    }


    /*
    For trainer so W isn't pub.
    */
    public void updateWeight(final int inputToken, final int outputToken, final double delta) {
        final double currentWeight = W.get(inputToken, outputToken);
        W.set(currentWeight + delta, inputToken, outputToken);
    }


    public Tensor forward(final int x_i) { // x_i = inputtoken
        final Tensor logits = W.getRow(x_i);

        return logits.softmax();
    }

    /*
    cross entropy loss
    */
    public double loss(final int x_i, final int y_i) { // x_i = inputtoken, y_i = outputtoken
        final Tensor probs = forward(x_i);
        final double targetProb = probs.get(y_i);

        return -Math.log(targetProb);
    }


    /*
    For example softmax distribution is
        p = [0.1, 0.6, 0.3] 
    now we choose random r from [0, 1) and get cummulative intervals
        token 0: [0, 0.1)
        token 1: [0.1, 0.7)
        token 2: [0.7, 1.0)
    And if r=0.42 we choose token 1 (so we sample proportional to probabilies).
    */
    public int sampleNextToken(final int currentToken) {
        final Tensor probs = forward(currentToken);
        final double randomValue = rand.nextDouble();

        double cumulativeProbability = 0.0;

        for(int i = 0; i < probs.size(); i++) {
            cumulativeProbability += probs.get(i);

            if(randomValue < cumulativeProbability) return i;
        }

        // Fallback (unk)
        return VOCABULARY_SIZE - 1;
    }

    /*
    Our simple autoregressive generation loop which actually just do
        x_{t+1} ~ P(x_{t+1} | x_t)
    */
    public List<Integer> generate(final int startToken, final int maxTokens) {
        final List<Integer> generated = new ArrayList<>();

        generated.add(startToken);
        int currentToken = startToken;

        for(int i = 1; i <= maxTokens; i++) {
            final int nextToken = sampleNextToken(currentToken);

            generated.add(nextToken);
            currentToken = nextToken;
        }

        return generated;
    }
}
