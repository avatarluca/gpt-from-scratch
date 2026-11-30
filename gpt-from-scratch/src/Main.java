package src;

import java.io.IOException;
import java.io.NotActiveException;
import java.util.List;

import src.data.BatchLoader;
import src.math.Tensor;
import src.model.bigram.BigramModel;
import src.model.bigram.BigramTrainer;
import src.tokenizer.CharTokenizer;
import src.tokenizer.FileReader;
import src.tokenizer.Tokenizer;


public class Main {
    private static final int TYPE = 0; // type = 0 for bigram, 1 for transformer
    private static Tokenizer TOKENIZER;
    public static void main(final String... args) throws NotActiveException, IOException {
        final String text = FileReader.readText("data/input_binary_alphabet.txt");
        TOKENIZER = new CharTokenizer(text);

        final Tensor data = Tensor.fromIntegerList(TOKENIZER.encode(text));

        if(TYPE == 0) bigram(data, 1000);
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
}
