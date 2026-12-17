package src;

import java.io.IOException;
import java.io.NotActiveException;
import java.util.List;

import src.data.BatchLoader;
import src.math.Tensor;
import src.io.Checkpoint;
import src.model.bigram.BigramModel;
import src.model.bigram.BigramTrainer;
import src.model.transformer.GPTModel;
import src.model.transformer.GPTTrainer;
import src.model.lstm.LSTMModel;
import src.model.lstm.LSTMTrainer;
import src.model.mlp.MLPModel;
import src.model.mlp.MLPTrainer;
import src.model.rnn.RNNModel;
import src.model.rnn.RNNTrainer;
import src.model.wfst.Arc;
import src.model.wfst.WFSTModel;
import src.model.wfst.WFSTTrainer;
import src.tokenizer.CharTokenizer;
import src.tokenizer.FileReader;
import src.tokenizer.Tokenizer;


public class Main {
    private static final int BIGRAM = 0;
    private static final int MLP = 1;
    private static final int RNN = 2;
    private static final int WFST = 3;
    private static final int LSTM = 4;
    private static final int TRANSFORMER = 5;
    private static final int TYPE = TRANSFORMER;

    private static final String DEFAULT_DATA = "data/input_binary_alphabet.txt";
    private static Tokenizer TOKENIZER;


    public static void main(final String... args) throws NotActiveException, IOException {
        final String dataPath = args.length > 0 ? args[0] : DEFAULT_DATA;
        final String text = FileReader.readText(dataPath);
        TOKENIZER = new CharTokenizer(text);

        final Tensor data = Tensor.fromIntegerList(TOKENIZER.encode(text));
        System.out.println("Data: " + dataPath + ", vocabulary: " + TOKENIZER.getVocabularySize());

        if(TYPE == BIGRAM) bigram(data, 1000);
        else if(TYPE == MLP) mlp(data, 500, dataPath);
        else if(TYPE == RNN) rnn(data, 400, dataPath);
        else if(TYPE == WFST) wfst(data);
        else if(TYPE == LSTM) lstm(data, 400, dataPath);
        else if(TYPE == TRANSFORMER) transformer(data, 250, dataPath);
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

    private static void mlp(final Tensor data, final int steps, final String dataPath) throws NotActiveException, IOException {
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
        final String checkpoint = checkpointPath("mlp", dataPath);

        if(Checkpoint.exists(checkpoint)) {
            model.load(checkpoint);
            System.out.println("Loaded checkpoint " + checkpoint);
        } else {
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

            model.save(checkpoint);
            System.out.println("Saved checkpoint " + checkpoint);
        }

        final List<Integer> generatedTokens = model.generate(train, 200);
        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(generatedTokens));
    }

    private static void rnn(final Tensor data, final int steps, final String dataPath) throws NotActiveException, IOException {
        final int vocabularySize = TOKENIZER.getVocabularySize();
        final int sequenceLength = 8;
        final int batchSize = 16;
        final int embeddingSize = 8;
        final int hiddenSize = 32;

        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader trainLoader = new BatchLoader(train);
        final BatchLoader validationLoader = new BatchLoader(validation);
        final RNNModel model = new RNNModel(vocabularySize, embeddingSize, hiddenSize);
        final String checkpoint = checkpointPath("rnn", dataPath);

        if(Checkpoint.exists(checkpoint)) {
            model.load(checkpoint);
            System.out.println("Loaded checkpoint " + checkpoint);
        } else {
            final RNNTrainer trainer = new RNNTrainer(model, 0.1);

            for(int step = 0; step < steps; step++) {
                final Tensor[] batch = trainLoader.sampleSequences(sequenceLength, batchSize);
                final double trainLoss = trainer.trainBatch(batch[0], batch[1]);

                if(step % 100 == 0) {
                    final double validationLoss = trainer.evaluateLoss(
                        validationLoader, sequenceLength, 4, batchSize
                    );

                    System.out.println(
                        "Step " + step
                        + ", Train Loss: " + trainLoss
                        + ", Validation Loss: " + validationLoss
                    );
                }
            }

            model.save(checkpoint);
            System.out.println("Saved checkpoint " + checkpoint);
        }

        final double[] promptValues = new double[sequenceLength];
        for(int i = 0; i < sequenceLength; i++) promptValues[i] = train.get(i);
        final List<Integer> generatedTokens = model.generate(Tensor.fromArray(promptValues), 200);

        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(generatedTokens));
    }

    private static void lstm(final Tensor data, final int steps, final String dataPath) throws NotActiveException, IOException {
        final int vocabularySize = TOKENIZER.getVocabularySize();
        final int sequenceLength = 8;
        final int batchSize = 16;
        final int embeddingSize = 8;
        final int hiddenSize = 32;

        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader trainLoader = new BatchLoader(train);
        final BatchLoader validationLoader = new BatchLoader(validation);
        final LSTMModel model = new LSTMModel(vocabularySize, embeddingSize, hiddenSize);
        final String checkpoint = checkpointPath("lstm", dataPath);

        if(Checkpoint.exists(checkpoint)) {
            model.load(checkpoint);
            System.out.println("Loaded checkpoint " + checkpoint);
        } else {
            final LSTMTrainer trainer = new LSTMTrainer(model, 0.1);

            for(int step = 0; step < steps; step++) {
                final Tensor[] batch = trainLoader.sampleSequences(sequenceLength, batchSize);
                final double trainLoss = trainer.trainBatch(batch[0], batch[1]);

                if(step % 100 == 0) {
                    final double validationLoss = trainer.evaluateLoss(
                        validationLoader, sequenceLength, 4, batchSize
                    );

                    System.out.println(
                        "Step " + step
                        + ", Train Loss: " + trainLoss
                        + ", Validation Loss: " + validationLoss
                    );
                }
            }

            model.save(checkpoint);
            System.out.println("Saved checkpoint " + checkpoint);
        }

        final double[] promptValues = new double[sequenceLength];
        for(int i = 0; i < sequenceLength; i++) promptValues[i] = train.get(i);
        final List<Integer> generatedTokens = model.generate(Tensor.fromArray(promptValues), 200);

        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(generatedTokens));
    }

    private static void transformer(final Tensor data, final int steps, final String dataPath) throws NotActiveException, IOException {
        final int vocabularySize = TOKENIZER.getVocabularySize();
        final int contextSize = 8;
        final int batchSize = 8;
        final int embeddingSize = 16;
        final int heads = 2;
        final int layers = 2;

        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader trainLoader = new BatchLoader(train);
        final BatchLoader validationLoader = new BatchLoader(validation);
        final GPTModel model = new GPTModel(vocabularySize, contextSize, embeddingSize, heads, layers);
        final String checkpoint = checkpointPath("transformer", dataPath);

        if(Checkpoint.exists(checkpoint)) {
            model.load(checkpoint);
            System.out.println("Loaded checkpoint " + checkpoint);
        } else {
            final GPTTrainer trainer = new GPTTrainer(model, 0.1);

            for(int step = 0; step < steps; step++) {
                final Tensor[] batch = trainLoader.sampleSequences(contextSize, batchSize);
                final double trainLoss = trainer.trainBatch(batch[0], batch[1]);

                if(step % 50 == 0) {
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

            model.save(checkpoint);
            System.out.println("Saved checkpoint " + checkpoint);
        }

        final double[] promptValues = new double[contextSize];
        for(int i = 0; i < contextSize; i++) promptValues[i] = train.get(i);
        final List<Integer> generatedTokens = model.generate(Tensor.fromArray(promptValues), 200);

        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(generatedTokens));
    }

    private static void wfst(final Tensor data) throws NotActiveException {
        final int vocabularySize = TOKENIZER.getVocabularySize();
        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final WFSTModel model = new WFSTTrainer().train(train, vocabularySize);
        final int start = (int) train.get(0);
        final Arc best = model.bestArc(start);

        System.out.println(
            "States: " + model.machine().stateCount()
            + ", arcs: " + model.machine().arcCount()
        );
        System.out.println("Validation loss: " + model.loss(validation));
        System.out.println(
            "Best arc: " + TOKENIZER.decode(List.of(start))
            + " -> " + TOKENIZER.decode(List.of(best.output()))
            + " weight " + best.weight()
        );

        System.out.println("\nGenerated text:");
        System.out.println(TOKENIZER.decode(model.generate(start, 200)));
    }

    private static String checkpointPath(final String model, final String dataPath) {
        if(dataPath.equals(DEFAULT_DATA)) return "out/" + model + ".ckpt";

        String name = dataPath;
        final int slash = Math.max(name.lastIndexOf('/'), name.lastIndexOf('\\'));
        if(slash >= 0) name = name.substring(slash + 1);
        final int dot = name.lastIndexOf('.');
        if(dot > 0) name = name.substring(0, dot);

        return "out/" + model + "-" + name + ".ckpt";
    }
}
