package src;

import java.io.IOException;
import java.io.NotActiveException;
import java.util.List;

import src.data.BatchLoader;
import src.math.Tensor;
import src.model.bigram.BigramModel;
import src.model.bigram.BigramTrainer;
import src.model.mlp.MLPModel;
import src.model.mlp.MLPTrainer;
import src.tokenizer.CharTokenizer;
import src.tokenizer.FileReader;
import src.tokenizer.Tokenizer;


public class Main {
    private static final int BIGRAM = 0;
    private static final int MLP = 1;
    private static final int TYPE = MLP;

    private static Tokenizer TOKENIZER;


    public static void main(final String... args) throws NotActiveException, IOException {
        final String text = FileReader.readText("data/input_binary_alphabet.txt");
        TOKENIZER = new CharTokenizer(text);

        final Tensor data = Tensor.fromIntegerList(TOKENIZER.encode(text));

        if (TYPE == BIGRAM) bigram(data, 1000);
        else if (TYPE == MLP) mlp(data, 500);
        else throw new IllegalArgumentException("Unknown TYPE " + TYPE);
    }

    private static void bigram(final Tensor data, final int epochs) throws NotActiveException {
        final int vocabSize = TOKENIZER.getVocabularySize();
        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader loader = new BatchLoader(train);
        
        final BigramModel model = new BigramModel(vocabSize);
        final BigramTrainer trainer = new BigramTrainer(model, 0.01);

        for(int epoch = 0; epoch < epochs; epoch++) {
            final Tensor[] batch = loader.getBatches();

            final double trainLoss = trainer.trainBatch(batch[0], batch[1]);

            if(epoch % 100 == 0) {
                final double validationLoss = trainer.evaluateLoss(validation);

                System.out.println(
                    "Epoch " + epoch
                    + ", Train Loss: " + trainLoss
                    + ", Validation Loss: " + validationLoss
                );
            }
        }

        final int startToken = (int) train.get(0);
        final List<Integer> generatedTokens = model.generate(startToken, 500);

        final String generatedText = TOKENIZER.decode(generatedTokens);

        System.out.println("\nGenerated text:");
        System.out.println(generatedText);
    }

    private static void mlp(final Tensor data, final int steps) throws NotActiveException {
        final int vocabularySize = TOKENIZER.getVocabularySize();
        final int contextSize = 8;
        final int batchSize = 32;
        final int embeddingSize = 8;
        final int hiddenSize = 32;

        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader trainLoader = new BatchLoader(train);
        final BatchLoader validationLoader = new BatchLoader(validation);
        final MLPModel model = new MLPModel(vocabularySize, contextSize, embeddingSize, hiddenSize);
        final MLPTrainer trainer = new MLPTrainer(model, 0.5);

        for(int step = 0; step < steps; step++) {
            final Tensor[] batch = trainLoader.sampleContexts(contextSize, batchSize);
            final double trainLoss = trainer.trainBatch(batch[0], batch[1]);

            if(step % 100 == 0) {
                final double validationLoss = trainer.evaluateLoss(
                    validationLoader, contextSize, 4, batchSize
                );

                System.out.println(
                    "Step " + step
                    + ", Train Loss: " + trainLoss
                    + ", Validation Loss: " + validationLoss
                );
            }
        }

        final List<Integer> generatedTokens = model.generate(train, 200);
        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(generatedTokens));
    }
}
