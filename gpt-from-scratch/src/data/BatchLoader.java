package src.data;

import java.util.Random;

import src.math.Tensor;


/*
The batchloader prepares the data into x and y (which we need for loss) data blocks.
For example we first take a random block of the training data with size 8 somewhere in the data
    [50.0, 3.0, 57.0, 49.0, 65.0, 59.0, 50.0, 59.0]
This is a sequence of nums. And now we can have 8 context chunks where we know:
    50.0 => 3.0 should come next
    50.0, 3.0 => 57.0 should come next
    ....
    50.0, 3.0, 57.0, 49.0, 65.0, 59.0, 50.0, 59.0 => 43.0 should come next
So the value which should come have always an offset of 1 regarding the input value.
We prepare this as tensors.
*/
public class BatchLoader {
    private final int CONTEXT_SIZE = 8; // block size
    private final int BATCH_SIZE = 4;

    private final Tensor data;
    private final Random random = new Random();


    public BatchLoader(final Tensor data) {
        this.data = data;
    }


    /*
    First element in array represents x and the second elements represents the y vectors (i.e. what is the next token in the certain context window).
    */
    public Tensor[] getBatches() { 
        final double[][] x = new double[BATCH_SIZE][CONTEXT_SIZE];
        final double[][] y = new double[BATCH_SIZE][CONTEXT_SIZE];

        Random rand = new Random();

        for(int i = 0; i < BATCH_SIZE; i++) {
            final int offset = rand.nextInt((data.size() - 1) - CONTEXT_SIZE + 1); // last +1 bcs then incl
            for(int j = offset; j < offset + CONTEXT_SIZE; j++) {
                x[i][j - offset] = data.get(j);
                if(j != offset) y[i][j - offset - 1] = data.get(j);
            }

            y[i][CONTEXT_SIZE - 1] = data.get(offset + CONTEXT_SIZE);
        }

        return new Tensor[]{Tensor.fromArray(x), Tensor.fromArray(y)};
    }

    /*
    One row is a full context window and the single token that follows it.
    x has shape (batchSize, contextSize), y has shape (batchSize,).
    For tokens a b a b and contextSize 3, a start at index 1 gives x = b a b and y = a.
    */
    public Tensor[] sampleContexts(final int contextSize, final int batchSize) {
        if (contextSize < 1 || batchSize < 1) {
            throw new IllegalArgumentException("contextSize and batchSize must be positive");
        }
        if (data.size() <= contextSize) {
            throw new IllegalArgumentException(
                "Need at least " + (contextSize + 1) + " tokens, got " + data.size()
            );
        }

        final double[][] inputs = new double[batchSize][contextSize];
        final double[] targets = new double[batchSize];
        final int startLimit = data.size() - contextSize;

        for (int batch = 0; batch < batchSize; batch++) {
            final int start = random.nextInt(startLimit);

            for (int time = 0; time < contextSize; time++) {
                inputs[batch][time] = data.get(start + time);
            }

            targets[batch] = data.get(start + contextSize);
        }

        return new Tensor[]{Tensor.fromArray(inputs), Tensor.fromArray(targets)};
    }

    /*
    A sequence and the same sequence shifted by one token.
    x has shape (batchSize, length), y has shape (batchSize, length).
    y[t] is the token after x[t] which is what RNN predicts at each step.
    */
    public Tensor[] sampleSequences(final int length, final int batchSize) {
        if(length < 1 || batchSize < 1) throw new IllegalArgumentException("length and batchSize must be positive");
        if(data.size() <= length) {
            throw new IllegalArgumentException(
                "Need at least " + (length + 1) + " tokens, got " + data.size()
            );
        }

        final double[][] inputs = new double[batchSize][length];
        final double[][] targets = new double[batchSize][length];
        final int startLimit = data.size() - length;

        for(int batch = 0; batch < batchSize; batch++) {
            final int start = random.nextInt(startLimit);

            for(int time = 0; time < length; time++) {
                inputs[batch][time] = data.get(start + time);
                targets[batch][time] = data.get(start + time + 1);
            }
        }

        return new Tensor[]{Tensor.fromArray(inputs), Tensor.fromArray(targets)};
    }
}
