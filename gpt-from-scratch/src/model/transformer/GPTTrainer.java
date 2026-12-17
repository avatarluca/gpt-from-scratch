package src.model.transformer;

import src.autograd.Variable;
import src.data.BatchLoader;
import src.math.Tensor;
import src.nn.SGD;


public final class GPTTrainer {
    private final GPTModel model;
    private final SGD optimizer;


    public GPTTrainer(final GPTModel model, final double learningRate) {
        this.model = model;
        this.optimizer = new SGD(model.parameters(), learningRate);
    }


    public double trainBatch(final Tensor inputs, final Tensor targets) {
        model.zeroGrad();

        final Variable loss = model.loss(inputs, targets);
        final double value = loss.data().get(0);
        if(Double.isNaN(value) || Double.isInfinite(value)) throw new IllegalStateException("Loss is not finite: " + value);

        loss.backward();
        optimizer.step();
        return value;
    }


    public double evaluateLoss(final BatchLoader loader, final int length, final int batches, final int batchSize) {
        if(batches < 1 || batchSize < 1) throw new IllegalArgumentException("Evaluation needs at least one example");

        double total = 0.0;
        for(int i = 0; i < batches; i++) {
            final Tensor[] batch = loader.sampleSequences(length, batchSize);
            total += model.loss(batch[0], batch[1]).data().get(0);
        }

        return total / batches;
    }
}
