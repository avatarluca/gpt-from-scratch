package tests;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.data.BatchLoader;
import src.math.Tensor;
import src.model.mlp.MLPModel;
import src.model.mlp.MLPTrainer;
import src.nn.SGD;

public class AutogradTest {
    public static void main(final String[] args) {
        testMatmul();
        testRelu();
        testTanh();
        testBroadcastAdd();
        testAddToSelf();
        testReshape();
        testEmbedding();
        testCrossEntropyMatchesSoftmaxGradient();
        testCrossEntropyMean();
        testCrossEntropyFiniteDifference();
        testCrossEntropyLargeLogits();
        testZeroGrad();
        testBackwardTwiceThrows();
        testSgdStep();
        testContextBatches();
        testMlpFiniteDifference();
        testMlpOverfit();

        System.out.println("All autograd tests passed!");
    }

    static void testMatmul() {
        final Variable a = Variable.parameter(Tensor.fromArray(new double[][]{
            {1, 2},
            {3, 4}
        }));
        final Variable b = Variable.parameter(Tensor.fromArray(new double[][]{
            {5, 6},
            {7, 8}
        }));

        a.matmul(b).sum().backward();

        close(a.grad(), Tensor.fromArray(new double[][]{{11, 15}, {11, 15}}), 1e-9, "dA");
        close(b.grad(), Tensor.fromArray(new double[][]{{4, 4}, {6, 6}}), 1e-9, "dB");
    }

    static void testRelu() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{-1.5, 0, 0.5, 2}));
        final Variable activated = x.relu();

        close(activated.data().get(0), 0, 1e-12, "relu(-1.5)");
        close(activated.data().get(2), 0.5, 1e-12, "relu(0.5)");

        activated.sum().backward();
        close(x.grad(), Tensor.fromArray(new double[]{0, 0, 1, 1}), 1e-12, "relu grad");
    }

    static void testTanh() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{0, 1}));
        final Variable activated = x.tanh();

        close(activated.data().get(0), Math.tanh(0), 1e-12, "tanh(0)");
        close(activated.data().get(1), Math.tanh(1), 1e-12, "tanh(1)");

        activated.sum().backward();
        close(x.grad().get(0), 1.0 - Math.pow(Math.tanh(0), 2), 1e-12, "tanh grad 0");
        close(x.grad().get(1), 1.0 - Math.pow(Math.tanh(1), 2), 1e-12, "tanh grad 1");
    }

    static void testBroadcastAdd() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[][]{
            {1, -2},
            {3, -4}
        }));
        final Variable bias = Variable.parameter(Tensor.fromArray(new double[]{0.5, 1}));

        x.add(bias).relu().sum().backward();

        close(x.grad(), Tensor.fromArray(new double[][]{{1, 0}, {1, 0}}), 1e-12, "broadcast dx");
        close(bias.grad(), Tensor.fromArray(new double[]{2, 0}), 1e-12, "broadcast db");
    }

    static void testAddToSelf() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{3}));
        x.add(x).backward();
        close(x.grad().get(0), 2, 1e-12, "x+x");
    }

    static void testReshape() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[][]{
            {1, 2},
            {3, 4}
        }));
        x.reshape(4).sum().backward();
        close(x.grad(), Tensor.ones(2, 2), 1e-12, "reshape grad");
    }

    static void testEmbedding() {
        final Variable weight = Variable.parameter(Tensor.fromArray(new double[][]{
            {1, 2},
            {3, 4}
        }));
        final Tensor indices = Tensor.fromArray(new double[][]{{0, 1, 0}});

        final Variable gathered = weight.embedding(indices);
        close(gathered.sum().data().get(0), 13, 1e-12, "embedding sum");

        gathered.sum().backward();
        close(weight.grad(), Tensor.fromArray(new double[][]{{2, 2}, {1, 1}}), 1e-12, "embedding grad");
    }

    static void testCrossEntropyMatchesSoftmaxGradient() {
        final Variable logits = Variable.parameter(Tensor.fromArray(new double[]{2, 1, 0.1}));
        Variable.crossEntropy(logits, Tensor.fromArray(new double[]{0})).backward();

        final Tensor probabilities = Tensor.fromArray(new double[]{2, 1, 0.1}).softmax();
        for(int j = 0; j < 3; j++) {
            final double expected = probabilities.get(j) - (j == 0 ? 1.0 : 0.0);
            close(logits.grad().get(j), expected, 1e-9, "cross entropy grad " + j);
        }
    }

    static void testCrossEntropyMean() {
        final Variable logits = Variable.parameter(Tensor.fromArray(new double[][]{
            {2, 0},
            {0, 2}
        }));
        Variable.crossEntropy(logits, Tensor.fromArray(new double[]{0, 1})).backward();

        final Tensor row0 = logits.data().getRow(0).softmax();
        final Tensor row1 = logits.data().getRow(1).softmax();
        close(logits.grad().get(0, 0), (row0.get(0) - 1) / 2, 1e-9, "mean grad 00");
        close(logits.grad().get(0, 1), row0.get(1) / 2, 1e-9, "mean grad 01");
        close(logits.grad().get(1, 0), row1.get(0) / 2, 1e-9, "mean grad 10");
        close(logits.grad().get(1, 1), (row1.get(1) - 1) / 2, 1e-9, "mean grad 11");
    }

    static void testCrossEntropyFiniteDifference() {
        final Variable logits = Variable.parameter(Tensor.fromArray(new double[][]{
            {2.0, 1.0, 0.1},
            {0.2, -0.3, 0.4}
        }));
        final Tensor targets = Tensor.fromArray(new double[]{0, 2});
        Variable.crossEntropy(logits, targets).backward();

        finiteDifference(logits, () -> Variable.crossEntropy(logits, targets).data().get(0), 1e-4);
    }

    static void testCrossEntropyLargeLogits() {
        final Variable logits = Variable.parameter(Tensor.fromArray(new double[]{1000, 1001}));
        final Variable loss = Variable.crossEntropy(logits, Tensor.fromArray(new double[]{1}));

        close(loss.data().get(0), Math.log1p(Math.exp(-1)), 1e-6, "stable loss");
        check(Double.isFinite(loss.data().get(0)), "loss should be finite");

        loss.backward();
        final double positive = 1.0 / (1.0 + Math.exp(-1));
        close(logits.grad().get(0), 1.0 - positive, 1e-6, "stable grad 0");
        close(logits.grad().get(1), positive - 1.0, 1e-6, "stable grad 1");
    }

    static void testZeroGrad() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{1, 2}));
        x.sum().backward();
        x.zeroGrad();
        x.sum().backward();
        close(x.grad(), Tensor.fromArray(new double[]{1, 1}), 1e-12, "zeroGrad");
    }

    static void testBackwardTwiceThrows() {
        final Variable loss = Variable.parameter(Tensor.fromArray(new double[]{1})).sum();
        loss.backward();

        boolean threw = false;
        try {
            loss.backward();
        } catch (final IllegalStateException exception) {
            threw = true;
        }
        check(threw, "second backward() should fail");
    }

    static void testSgdStep() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{1, -1}));
        x.sum().backward();
        new SGD(List.of(x), 0.25).step();

        close(x.data().get(0), 0.75, 1e-12, "sgd 0");
        close(x.data().get(1), -1.25, 1e-12, "sgd 1");
    }

    static void testContextBatches() {
        final Tensor data = Tensor.fromArray(new double[]{0, 1, 0, 1, 0, 1, 0, 1});
        final Tensor[] batch = new BatchLoader(data).sampleContexts(3, 5);

        check(batch[0].dimension(0) == 5 && batch[0].dimension(1) == 3, "context shape");
        check(batch[1].size() == 5, "target shape");

        for(int row = 0; row < 5; row++) {
            final int first = (int) batch[0].get(row, 0);
            final int second = (int) batch[0].get(row, 1);
            final int third = (int) batch[0].get(row, 2);
            final int target = (int) batch[1].get(row);
            check(second == 1 - first && third == 1 - second, "context is a contiguous window");
            check(target == 1 - third, "target is the next token");
        }
    }

    static void testMlpFiniteDifference() {
        final MLPModel model = new MLPModel(2, 2, 2, 3, new Random(1));
        final Tensor contexts = Tensor.fromArray(new double[][]{{0, 1}, {1, 0}});
        final Tensor targets = Tensor.fromArray(new double[]{1, 0});

        final List<Variable> parameters = model.parameters();
        check(parameters.size() == 5, "expected embedding, two weights and two biases");

        model.loss(contexts, targets).backward();

        final List<double[]> expected = new ArrayList<>();
        for(final Variable parameter : parameters) {
            check(parameter.grad() != null, "missing gradient");
            expected.add(flat(parameter.grad()));
        }

        for(int group = 0; group < parameters.size(); group++) {
            final Variable parameter = parameters.get(group);
            final double[] analytic = expected.get(group);
            final double epsilon = 1e-5;

            for(int i = 0; i < parameter.data().size(); i++) {
                final double original = parameter.data().getFlat(i);
                parameter.data().setFlat(i, original + epsilon);
                final double plus = model.loss(contexts, targets).data().get(0);
                parameter.data().setFlat(i, original - epsilon);
                final double minus = model.loss(contexts, targets).data().get(0);
                parameter.data().setFlat(i, original);

                final double numeric = (plus - minus) / (2 * epsilon);
                close(numeric, analytic[i], 1e-4, "mlp grad group " + group + " index " + i);
            }
        }
    }

    static void testMlpOverfit() {
        final int length = 40;
        final int context = 4;
        final double[] sequence = new double[length];
        for(int i = 0; i < length; i++) sequence[i] = i % 2;

        final int examples = length - context;
        final double[][] inputs = new double[examples][context];
        final double[] targets = new double[examples];
        for(int i = 0; i < examples; i++) {
            for (int t = 0; t < context; t++) inputs[i][t] = sequence[i + t];
            targets[i] = sequence[i + context];
        }

        final Tensor contexts = Tensor.fromArray(inputs);
        final Tensor labels = Tensor.fromArray(targets);
        final MLPModel model = new MLPModel(2, context, 8, 16, new Random(0));
        final MLPTrainer trainer = new MLPTrainer(model, 0.5);

        final double before = model.loss(contexts, labels).data().get(0);
        check(Double.isFinite(before), "initial loss");

        for(int step = 0; step < 200; step++) trainer.trainBatch(contexts, labels);

        final double after = model.loss(contexts, labels).data().get(0);
        check(after < 0.05, "loss did not fall far enough: " + before + " -> " + after);
    }

    static void finiteDifference(final Variable parameter, final Loss loss, final double tolerance) {
        final double[] analytic = flat(parameter.grad());
        final double epsilon = 1e-5;

        for(int i = 0; i < parameter.data().size(); i++) {
            final double original = parameter.data().getFlat(i);
            parameter.data().setFlat(i, original + epsilon);
            final double plus = loss.value();
            parameter.data().setFlat(i, original - epsilon);
            final double minus = loss.value();
            parameter.data().setFlat(i, original);

            close((plus - minus) / (2 * epsilon), analytic[i], tolerance, "finite difference " + i);
        }
    }

    static double[] flat(final Tensor tensor) {
        final double[] values = new double[tensor.size()];
        for (int i = 0; i < values.length; i++) values[i] = tensor.getFlat(i);
        return values;
    }

    static void close(final Tensor actual, final Tensor expected, final double tolerance, final String label) {
        check(
            Arrays.equals(actual.shape(), expected.shape()),
            label + " shape " + Arrays.toString(actual.shape()) + " vs " + Arrays.toString(expected.shape())
        );
        for(int i = 0; i < actual.size(); i++) {
            close(actual.getFlat(i), expected.getFlat(i), tolerance, label + "[" + i + "]");
        }
    }

    static void close(final double actual, final double expected, final double tolerance, final String label) {
        if(Math.abs(actual - expected) > tolerance) throw new AssertionError(label + ": got " + actual + ", expected " + expected);
    }

    static void check(final boolean cond, final String message) {
        if(!cond) throw new AssertionError(message);
    }

    interface Loss {
        double value();
    }
}
