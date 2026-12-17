package tests;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.math.Tensor;
import src.model.lstm.LSTMModel;
import src.model.lstm.LSTMTrainer;

public class LSTMTest {
    public static void main(final String[] args) {
        testSigmoid();
        testElementwiseMultiply();
        testLstmFiniteDifference();
        testLstmOverfit();

        System.out.println("All LSTM tests passed!");
    }

    static void testSigmoid() {
        final Variable x = Variable.parameter(Tensor.fromArray(new double[]{0.0, 2.0}));
        final Variable activated = x.sigmoid();

        close(activated.data().get(0), 0.5, 1e-12, "sigmoid(0)");
        close(activated.data().get(1), 1.0 / (1.0 + Math.exp(-2.0)), 1e-12, "sigmoid(2)");

        activated.sum().backward();
        close(x.grad().get(0), 0.25, 1e-12, "sigmoid grad at 0");
        final double y = activated.data().get(1);
        close(x.grad().get(1), y * (1.0 - y), 1e-12, "sigmoid grad at 2");
    }

    static void testElementwiseMultiply() {
        final Variable left = Variable.parameter(Tensor.fromArray(new double[]{2.0, -3.0}));
        final Variable right = Variable.parameter(Tensor.fromArray(new double[]{4.0, 5.0}));
        final Variable product = left.multiply(right);

        close(product.data().get(0), 8.0, 1e-12, "product 0");
        close(product.data().get(1), -15.0, 1e-12, "product 1");

        product.sum().backward();
        close(left.grad().get(0), 4.0, 1e-12, "left grad");
        close(right.grad().get(1), -3.0, 1e-12, "right grad");
    }

    static void testLstmFiniteDifference() {
        final LSTMModel model = new LSTMModel(2, 2, 2, new Random(1));
        final Tensor inputs = Tensor.fromArray(new double[][]{
            {0, 1},
            {1, 0}
        });
        final Tensor targets = Tensor.fromArray(new double[][]{
            {1, 0},
            {0, 1}
        });

        final List<Variable> parameters = model.parameters();
        check(parameters.size() == 19, "embedding, four gates with two matrices each, and the readout");
        model.loss(inputs, targets).backward();

        final List<double[]> expected = new ArrayList<>();
        for(final Variable parameter : parameters) {
            check(parameter.grad() != null, "missing lstm gradient");
            expected.add(flat(parameter.grad()));
        }

        for(int group = 0; group < parameters.size(); group++) { // check the gradients
            final Variable parameter = parameters.get(group);
            final double[] analytic = expected.get(group);
            final double epsilon = 1e-5;

            for(int i = 0; i < parameter.data().size(); i++) {
                final double original = parameter.data().getFlat(i);
                parameter.data().setFlat(i, original + epsilon);
                final double plus = model.loss(inputs, targets).data().get(0);
                parameter.data().setFlat(i, original - epsilon);
                final double minus = model.loss(inputs, targets).data().get(0);
                parameter.data().setFlat(i, original);

                close((plus - minus) / (2 * epsilon), analytic[i], 2e-4, "lstm grad group " + group + " index " + i);
            }
        }
    }

    static void testLstmOverfit() {
        final int length = 30;
        final int time = 5;
        final double[] sequence = new double[length];
        for(int i = 0; i < length; i++) sequence[i] = i % 2;

        final int windows = length - time;
        final double[][] inputs = new double[windows][time];
        final double[][] targets = new double[windows][time];
        for(int i = 0; i < windows; i++) {
            for(int t = 0; t < time; t++) {
                inputs[i][t] = sequence[i + t];
                targets[i][t] = sequence[i + t + 1];
            }
        }

        final Tensor batchInputs = Tensor.fromArray(inputs);
        final Tensor batchTargets = Tensor.fromArray(targets);
        final LSTMModel model = new LSTMModel(2, 4, 8, new Random(0));
        final LSTMTrainer trainer = new LSTMTrainer(model, 0.3);
        final double before = model.loss(batchInputs, batchTargets).data().get(0);

        for(int step = 0; step < 400; step++) trainer.trainBatch(batchInputs, batchTargets);

        final double after = model.loss(batchInputs, batchTargets).data().get(0);
        check(after < 0.05, "lstm loss did not fall far enough: " + before + " -> " + after);
    }


    static double[] flat(final Tensor tensor) {
        final double[] values = new double[tensor.size()];
        for(int i = 0; i < values.length; i++) values[i] = tensor.getFlat(i);
        return values;
    }



    static void close(final double actual, final double expected, final double tolerance, final String label) {
        if(Math.abs(actual - expected) > tolerance || Double.isNaN(actual)) {
            throw new AssertionError(label + ": got " + actual + ", expected " + expected);
        }
    }

    static void check(final boolean condition, final String message) {
        if(!condition) throw new AssertionError(message);
    }
}
