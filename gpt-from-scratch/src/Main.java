package src;

import java.io.IOException;
import java.io.NotActiveException;
import java.util.List;

import src.data.BatchLoader;
import src.math.Tensor;
import src.tokenizer.CharTokenizer;
import src.tokenizer.FileReader;
import src.tokenizer.Tokenizer;

public class Main {
    private static final int TYPE = 0; // type = 0 for bigram, 1 for transformer

    public static void main(final String... args) throws NotActiveException, IOException {
        final String text = FileReader.readText("data/input_test.txt");
        final Tokenizer tokenizer = new CharTokenizer(text);

        final Tensor data = Tensor.fromIntegerList(tokenizer.encode(text));

        if(TYPE == 0) bigram(data);
    }

    private static void bigram(final Tensor data) {
        final List<Double>[] split = data.split(0.9);
        final Tensor train = Tensor.fromDoubleList(split[0]);
        final Tensor validation = Tensor.fromDoubleList(split[1]);

        final BatchLoader loader = new BatchLoader(train);
        final Tensor[] batches = loader.getBatches();
    }
}
