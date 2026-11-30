package src.model.bigram;

import src.math.Tensor;

/*
Responsible for the learning process, i.e.
get training data, calc gradients, update them, epochs and track loss.
*/
public class BigramTrainer {
    private final BigramModel model;
    private final double alpha; // learningrate


    public BigramTrainer(final BigramModel model, final double learningrate) {
        this.model = model;
        this.alpha = learningrate;
    }


    public double trainBatch(final Tensor x, final Tensor y) {
        double totalLoss = 0.0;
        int numberOfExamples = 0;

        // we now iterate over batch
        for(int b = 0; b < x.dimension(0); b++) {
            for(int t = 0; t < x.dimension(1); t++) {
                final int inputToken = (int) x.get(b, t);
                final int targetToken = (int) y.get(b, t);

                final Tensor probs = model.forward(inputToken);

                totalLoss += model.loss(inputToken, targetToken);
                numberOfExamples++;

                for(int j = 0; j < probs.size(); j++) {
                    final double probability = probs.get(j);

                    final double gradient = probability - (j == targetToken ? 1.0 : 0.0);

                    final double delta = -this.alpha * gradient;

                    model.updateWeight(inputToken, j, delta);
                }
            }
        }

        return totalLoss / numberOfExamples;
    }

    public double evaluateLoss(final Tensor data) { 
        double totalLoss = 0.0;
        int numberOfExamples = 0;

        for(int i = 0; i < data.size() - 1; i++) {
            final int inputToken = (int)data.get(i);
            final int targetToken = (int)data.get(i + 1);

            totalLoss += model.loss(inputToken, targetToken);
            numberOfExamples++;
        }

        return totalLoss / numberOfExamples;
    }
}
