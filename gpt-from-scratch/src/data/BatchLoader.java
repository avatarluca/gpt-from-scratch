package src.data;

import java.util.Random;

import src.math.Tensor;

public class BatchLoader {
    private final int CONTEXT_SIZE = 8; // block size
    private final int BATCH_SIZE = 4;

    private final Tensor data;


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
}
