package tests;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import src.autograd.Variable;
import src.math.Tensor;
import src.model.transformer.GPTModel;
import src.model.transformer.GPTTrainer;

public class TransformerTest {
    public static void main(final String[] args) {
        testCausalSoftmax();
        testLayerNormFiniteDifference();
        testTransformerFiniteDifference();
        testTransformerOverfit();

        System.out.println("All transformer tests passed!");
    }

    static void testCausalSoftmax() {
        final Variable scores = Variable.parameter(Tensor.fromArray(new double[][]{
            {5, 5},
            {5, 5}
        }));
        final Tensor mask = Tensor.zeros(2, 2);
        mask.set(-1.0e9, 0, 1);

        final Tensor probabilities = scores.add(Variable.constant(mask)).softmax().data();
        close(probabilities.get(0, 0), 1.0, 1e-6, "masked row stays on the visible token");
        close(probabilities.get(0, 1), 0.0, 1e-6, "future token has no weight");
        close(probabilities.get(1, 0), 0.5, 1e-6, "both past tokens stay visible");
        close(probabilities.get(1, 1), 0.5, 1e-6, "the current token stays visible");
    }

    static void testLayerNormFiniteDifference() {
        final Variable input = Variable.parameter(Tensor.fromArray(new double[][]{
            {1.0, 2.0, 4.0},
            {0.5, -1.0, 3.0}
        }));
        final Variable weight = Variable.parameter(Tensor.fromArray(new double[]{1.0, 0.5, 1.5}));
        final Variable bias = Variable.parameter(Tensor.fromArray(new double[]{0.1, -0.2, 0.3}));
        final Variable loss = input.layerNorm(weight, bias, 1e-5).sum();
        loss.backward();

        finiteDifference(input, () -> input.layerNorm(weight, bias, 1e-5).sum().data().get(0), flat(input.grad()), 1e-4);
        finiteDifference(weight, () -> input.layerNorm(weight, bias, 1e-5).sum().data().get(0), flat(weight.grad()), 1e-4);
        finiteDifference(bias, () -> input.layerNorm(weight, bias, 1e-5).sum().data().get(0), flat(bias.grad()), 1e-4);
    }

    static void testTransformerFiniteDifference() {
        final GPTModel model = new GPTModel(2, 3, 4, 2, 1, new Random(1));
        final Tensor inputs = Tensor.fromArray(new double[][]{{0, 1, 0}});
        final Tensor targets = Tensor.fromArray(new double[][]{{1, 0, 1}});
        final List<Variable> parameters = model.parameters();
        check(!parameters.isEmpty(), "the transformer has parameters");

        model.loss(inputs, targets).backward();
        final List<double[]> expected = new ArrayList<>();
        for(final Variable parameter : parameters) {
            check(parameter.grad() != null, "missing transformer gradient");
            expected.add(flat(parameter.grad()));
        }

        for(int group = 0; group < parameters.size(); group++) {
            final Variable parameter = parameters.get(group);
            final double[] analytic = expected.get(group);
            for(int i = 0; i < parameter.data().size(); i++) {
                final int index = i;
                final int parameterGroup = group;
                finiteDifference(
                    parameter,
                    () -> model.loss(inputs, targets).data().get(0),
                    analytic,
                    2e-4,
                    "transformer group " + parameterGroup + " index " + index,
                    index,
                    index + 1
                );
            }
        }
    }

    static void testTransformerOverfit() {
        final int length = 24;
        final int time = 4;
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
        final GPTModel model = new GPTModel(2, time, 8, 2, 1, new Random(0));
        final GPTTrainer trainer = new GPTTrainer(model, 0.2);
        final double before = model.loss(batchInputs, batchTargets).data().get(0);

        for(int step = 0; step < 200; step++) trainer.trainBatch(batchInputs, batchTargets);

        final double after = model.loss(batchInputs, batchTargets).data().get(0);
        check(after < 0.05, "transformer loss did not fall far enough: " + before + " -> " + after);
    }

    static void finiteDifference(
        final Variable parameter,
        final Loss loss,
        final double[] analytic,
        final double tolerance
    ) {
        finiteDifference(parameter, loss, analytic, tolerance, "finite difference", 0, parameter.data().size());
    }

    static void finiteDifference(
        final Variable parameter,
        final Loss loss,
        final double[] analytic,
        final double tolerance,
        final String label,
        final int from,
        final int until
    ) {
        final double epsilon = 1e-5;
        for(int i = from; i < until; i++) {
            final double original = parameter.data().getFlat(i);
            parameter.data().setFlat(i, original + epsilon);
                final double plus = loss.value();
            parameter.data().setFlat(i, original - epsilon);
            final double minus = loss.value();
            parameter.data().setFlat(i, original);
            close((plus - minus) / (2 * epsilon), analytic[i], tolerance, label + " " + i);
        }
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

    interface Loss {
        double value();
    }
}
