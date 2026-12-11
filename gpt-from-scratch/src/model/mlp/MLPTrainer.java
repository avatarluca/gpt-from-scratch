package src.model.mlp;

import src.autograd.Variable;
import src.data.BatchLoader;
import src.math.Tensor;
import src.nn.SGD;


public final class MLPTrainer {
    private final MLPModel model;
    private final SGD optimizer;


    public MLPTrainer(final MLPModel model, final double learningRate) {
        this.model = model;
        this.optimizer = new SGD(model.parameters(), learningRate);
    }


    public double trainBatch(final Tensor contexts, final Tensor targets) {
        model.zeroGrad();

        final Variable loss = model.loss(contexts, targets);
        final double value = loss.data().get(0);
        if(Double.isNaN(value) || Double.isInfinite(value)) throw new IllegalStateException("Loss is not finite: " + value);

        loss.backward();
        optimizer.step();
        return value;
    }

    public double evaluateLoss(
        final BatchLoader loader,
        final int contextSize,
        final int batches,
        final int batchSize
    ) {
        if(batches < 1 || batchSize < 1) throw new IllegalArgumentException("Evaluation needs at least one example");

        double total = 0.0;
        for(int i = 0; i < batches; i++) {
            final Tensor[] batch = loader.sampleContexts(contextSize, batchSize);
            total += model.loss(batch[0], batch[1]).data().get(0);
        }

        return total/ batches;
    }
}
