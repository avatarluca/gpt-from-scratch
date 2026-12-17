package src.autograd;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Random;
import java.util.Set;

import src.math.Tensor;


public final class Variable {
    @FunctionalInterface private interface Backward {
        void apply(Tensor upstream);
    }

    private final Tensor data;
    private final boolean requiresGrad;
    private final List<Variable> parents;
    private final Backward backward;

    private Tensor grad;
    private boolean backwardCalled;


    private Variable(final Tensor data, final boolean requiresGrad) {
        this(data, requiresGrad, List.of(), null);
    }

    private Variable(
        final Tensor data,
        final boolean requiresGrad,
        final List<Variable> parents,
        final Backward backward
    ) {
        this.data = data;
        this.requiresGrad = requiresGrad;
        this.parents = List.copyOf(parents);
        this.backward = backward;
    }


    public static Variable parameter(final Tensor data) {
        return new Variable(data, true);
    }

    public static Variable zeros(final int... shape) {
        return new Variable(Tensor.zeros(shape), true);
    }

    /*
    A tensor with no gradient. The initial RNN state is one of these:
    it is an input, not a parameter.
    */
    public static Variable constant(final Tensor data) {
        return new Variable(data, false);
    }

    public static Variable randn(final double standardDeviation, final Random random, final int... shape) {
        if(standardDeviation < 0.0) throw new IllegalArgumentException("Standard deviation must be non-negative");
        if(random == null) throw new IllegalArgumentException("random must not be null");

        final Tensor values = Tensor.zeros(shape);
        for(int i = 0; i < values.size(); i++) values.setFlat(i, random.nextGaussian() * standardDeviation);

        return new Variable(values, true);
    }


    public Tensor data() {
        return data;
    }

    public Tensor grad() {
        return grad;
    }

    public void zeroGrad() {
        grad = null;
    }

    public void backward() {
        if(!requiresGrad) throw new IllegalStateException("backward() needs a variable that depends on parameters");
        if(data.size() != 1) {
            throw new IllegalStateException(
                "backward() expects a scalar, got shape " + Arrays.toString(data.shape())
            );
        }
        if(backwardCalled) throw new IllegalStateException("backward() was alredy called on this variable");

        backwardCalled = true;
        grad = Tensor.ones(data.shape());

        final List<Variable> order = topologicalOrder(this);
        for(int i = order.size() - 1; i >= 0; i--) {
            final Variable node = order.get(i);
            if(node.backward != null && node.grad != null) node.backward.apply(node.grad);
        }
    }


    public Variable add(final Variable other) {
        if(Arrays.equals(data.shape(), other.data.shape())) return addSameShape(other);
        if(broadcastsOverRows(this, other)) return addRowVector(other);
        if(broadcastsOverRows(other,  this)) return other.addRowVector(this);

        throw new IllegalArgumentException(
            "Cannot add shapes "
            + Arrays.toString(data.shape())
            + " and "
            + Arrays.toString(other.data.shape())
        );
    }

    public Variable matmul(final Variable other) {
        final Tensor out = data.matmul(other.data);
        final boolean track = requiresGrad || other.requiresGrad;
        if(!track) return new Variable(out, false);

        final Variable left = this;
        final Variable right = other;
        return new Variable(out, true, List.of(left, right), upstream -> {
            // C = A B  =>  dA = dC B^T,  dB = A^T dC
            if (left.requiresGrad) left.accumulate(upstream.matmul(right.data.transpose()));
            if (right.requiresGrad) right.accumulate(left.data.transpose().matmul(upstream));
        });
    }

    public Variable relu() {
        final Tensor out = data.relu();
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            final Tensor gradient = Tensor.zeros(source.data.shape());
            for(int i = 0; i < upstream.size(); i++) if (source.data.getFlat(i) > 0.0) gradient.setFlat(i, upstream.getFlat(i));
    
            source.accumulate(gradient);
        });
    }

    public Variable tanh() {
        final Tensor out = data.tanh();
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            // d/dx tanh(x) = 1 - tanh(x)^2
            final Tensor gradient = Tensor.zeros(source.data.shape());
            for(int i = 0; i < upstream.size(); i++) {
                final double activated = out.getFlat(i);
                gradient.setFlat(i, (1.0 - activated * activated) * upstream.getFlat(i));
            }
            source.accumulate(gradient);
        });
    }

    public Variable sigmoid() {
        final Tensor out = data.sigmoid();
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
            final Tensor gradient = Tensor.zeros(source.data.shape());
            for(int i = 0; i < upstream.size(); i++) {
                final double activated = out.getFlat(i);
                gradient.setFlat(i, activated * (1.0 - activated) * upstream.getFlat(i));
            }
            source.accumulate(gradient);
        });
    }

    public Variable multiply(final Variable other) {
        if(!Arrays.equals(data.shape(), other.data.shape())) {
            throw new IllegalArgumentException(
                "Cannot multiply shapes "
                + Arrays.toString(data.shape())
                + " and "
                + Arrays.toString(other.data.shape())
            );
        }

        final Tensor out = data.multiply(other.data);
        final boolean track = requiresGrad || other.requiresGrad;
        if(!track) return new Variable(out, false);

        final Variable left = this;
        final Variable right = other;
        return new Variable(out, true, List.of(left, right), upstream -> {
            if(left.requiresGrad) left.accumulate(right.data.multiply(upstream));
            if(right.requiresGrad) right.accumulate(left.data.multiply(upstream));
        });
    }

    public Variable transpose() {
        final Tensor out = data.transpose();
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> source.accumulate(upstream.transpose()));
    }

    public Variable sliceColumns(final int start, final int end) {
        if(data.rank() != 2) throw new IllegalArgumentException("sliceColumns expects a matrix");
        final int rows = data.dimension(0);
        final int cols = data.dimension(1);
        if(start < 0 || end > cols || start >= end) throw new IllegalArgumentException("Bad column slice " + start + ":" + end);

        final int width = end - start;
        final Tensor out = Tensor.zeros(rows, width);
        for(int row = 0; row < rows; row++) {
            for(int column = 0; column < width; column++) out.set(data.get(row, start + column), row, column);
        }
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            final Tensor gradient = Tensor.zeros(rows, cols);
            for(int row = 0; row < rows; row++) {
                for(int column = 0; column < width; column++) {
                    gradient.set(upstream.get(row, column), row, start + column);
                }
            }
            source.accumulate(gradient);
        });
    }

    public static Variable concatColumns(final List<Variable> parts) {
        if(parts.isEmpty()) throw new IllegalArgumentException("concatColumns needs a matrix");
        final int rows = parts.get(0).data().dimension(0);
        int width = 0;
        boolean track = false;
        for(final Variable part : parts) {
            if(part.data().rank() != 2 || part.data().dimension(0) != rows) {
                throw new IllegalArgumentException("concatColumns expects matrices with the same row count");
            }
            width += part.data().dimension(1);
            track = track || part.requiresGrad;
        }

        final Tensor out = Tensor.zeros(rows, width);
        int offset = 0;
        for(final Variable part : parts) {
            final int partWidth = part.data().dimension(1);
            for(int row = 0; row < rows; row++) {
                for(int column = 0; column < partWidth; column++) {
                    out.set(part.data().get(row, column), row, offset + column);
                }
            }
            offset += partWidth;
        }
        if(!track) return new Variable(out, false);

        final int totalWidth = width;
        return new Variable(out, true, parts, upstream -> {
            int column = 0;
            for(final Variable part : parts) {
                final int partWidth = part.data().dimension(1);
                if(part.requiresGrad) {
                    final Tensor gradient = Tensor.zeros(rows, partWidth);
                    for(int row = 0; row < rows; row++) {
                        for(int index = 0; index < partWidth; index++) {
                            gradient.set(upstream.get(row, column + index), row, index);
                        }
                    }
                    part.accumulate(gradient);
                }
                column += partWidth;
            }
            if(column != totalWidth) throw new IllegalStateException("Column concat did not cover the upstream gradient");
        });
    }

    /*
    Each row of a matrix becomes a distribution. A vector is one row.
    dL/dz_i = p_i * (dL/dp_i - sum_j p_j dL/dp_j).
    */
    public Variable softmax() {
        if(data.rank() == 1) return reshape(1, data.size()).softmax().reshape(data.size());
        if(data.rank() != 2) throw new IllegalArgumentException("softmax expects a vector or a matrix");
        return softmaxRows(this);
    }

    public Variable layerNorm(final Variable gamma, final Variable beta, final double epsilon) {
        if(data.rank() != 2) throw new IllegalArgumentException("layerNorm expects a matrix");
        final int rows = data.dimension(0);
        final int cols = data.dimension(1);
        if(gamma.data().rank() != 1 || gamma.data().size() != cols || beta.data().rank() != 1 || beta.data().size() != cols) {
            throw new IllegalArgumentException("gamma and beta must have one entry per column");
        }

        final double[] normalized = new double[rows * cols];
        final double[] inverseStd = new double[rows];
        final Tensor out = Tensor.zeros(rows, cols);
        for(int row = 0; row < rows; row++) {
            double mean = 0.0;
            for(int column = 0; column < cols; column++) mean += data.get(row, column);
            mean /= cols;

            double variance = 0.0;
            for(int column = 0; column < cols; column++) {
                final double centered = data.get(row, column) - mean;
                variance += centered * centered;
            }
            variance /= cols;

            final double inverse = 1.0 / Math.sqrt(variance + epsilon);
            inverseStd[row] = inverse;
            for(int column = 0; column < cols; column++) {
                final double hat = (data.get(row, column) - mean) * inverse;
                normalized[row * cols + column] = hat;
                out.set(hat * gamma.data().get(column) + beta.data().get(column), row, column);
            }
        }

        final boolean track = requiresGrad || gamma.requiresGrad || beta.requiresGrad;
        if(!track) return new Variable(out, false);

        final Variable source = this;
        final List<Variable> parents = new ArrayList<>();
        if(requiresGrad) parents.add(source);
        if(gamma.requiresGrad) parents.add(gamma);
        if(beta.requiresGrad) parents.add(beta);

        return new Variable(out, true, parents, upstream -> {
            final Tensor inputGradient = Tensor.zeros(rows, cols);
            final Tensor gammaGradient = Tensor.zeros(cols);
            final Tensor betaGradient = Tensor.zeros(cols);

            for(int row = 0; row < rows; row++) {
                final double[] dxhat = new double[cols];
                double sumDxhat = 0.0;
                double sumDxhatHat = 0.0;
                for(int column = 0; column < cols; column++) {
                    final double hat = normalized[row * cols + column];
                    dxhat[column] = upstream.get(row, column) * gamma.data().get(column);
                    sumDxhat += dxhat[column];
                    sumDxhatHat += dxhat[column] * hat;
                    gammaGradient.set(gammaGradient.get(column) + upstream.get(row, column) * hat, column);
                    betaGradient.set(betaGradient.get(column) + upstream.get(row, column), column);
                }

                for(int column = 0; column < cols; column++) {
                    final double hat = normalized[row * cols + column];
                    final double gradient = inverseStd[row] * (dxhat[column] - sumDxhat / cols - hat * sumDxhatHat / cols);
                    inputGradient.set(gradient, row, column);
                }
            }

            if(source.requiresGrad) source.accumulate(inputGradient);
            if(gamma.requiresGrad) gamma.accumulate(gammaGradient);
            if(beta.requiresGrad) beta.accumulate(betaGradient);
        });
    }

    public Variable reshape(final int... newShape) {
        final Tensor out = data.reshape(newShape);
        if (!requiresGrad) return new Variable(out, false);

        final int[] oldShape = data.shape();
        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            source.accumulate(upstream.reshape(oldShape));
        });
    }

    public Variable sum() {
        final Tensor out = Tensor.fromArray(new double[]{data.sum()});
        if (!requiresGrad) return new Variable(out, false);

        final int[] shape = data.shape();
        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            source.accumulate(Tensor.ones(shape).multiply(upstream.get(0)));
        });
    }

    public Variable multiply(final double scalar) {
        final Tensor out = data.multiply(scalar);
        if(!requiresGrad) return new Variable(out, false);

        final Variable source = this;
        return new Variable(out, true, List.of(source), upstream -> {
            source.accumulate(upstream.multiply(scalar));
        });
    }

    /*
    indices: (batch,) or (batch, ctx)
    result:  (batch, dim) or (batch, ctx, dim)
    */
    public Variable embedding(final Tensor indices) {
        if(data.rank() != 2) throw new IllegalArgumentException("Embedding weight must have shape (vocabulary, dimension)");

        final int vocabulary = data.dimension(0);
        final int dimension = data.dimension(1);
        final int[] indexShape = indices.shape();
        if(indexShape.length != 1 && indexShape.length != 2) throw new IllegalArgumentException("Indices must have shape (batch,) or (batch, context)");
        
        final int positions = indices.size();
        final Tensor out = Tensor.zeros(outputShape(indexShape, dimension));

        for(int position = 0; position < positions; position++) {
            final int token = tokenAt(indices, position, vocabulary);
            final int base = position * dimension;
            for(int axis = 0; axis < dimension; axis++) {
                out.setFlat(base + axis, data.get(token, axis));
            }
        }

        if(!requiresGrad) return new Variable(out, false);

        final Variable weight = this;
        return new Variable(out, true, List.of(weight), upstream -> {
            final Tensor gradient = Tensor.zeros(weight.data.shape());
            for(int position = 0; position < positions; position++) {
                final int token = tokenAt(indices, position, vocabulary);
                final int base = position * dimension;
                for(int axis = 0; axis < dimension; axis++) {
                    gradient.set(
                        gradient.get(token, axis) + upstream.getFlat(base + axis),
                        token,
                        axis
                    );
                }
            }
            weight.accumulate(gradient);
        });
    }

    /*
    logits: (vocabulary,) or (batch, vocabulary)
    targets: class indices, shape (batch,)
    */
    public static Variable crossEntropy(final Variable logits, final Tensor targets) {
        if(targets.rank() != 1) throw new IllegalArgumentException("Class indices must be a rank-1 tensor");

        final Tensor scores = logits.data;
        final boolean vector = scores.rank() == 1;
        if(!vector && scores.rank() != 2) throw new IllegalArgumentException("Logits must have shape (vocabulary) or (batch, vocabulary)");

        final int rows = vector ? 1 : scores.dimension(0);
        final int vocabulary = vector ? scores.size() : scores.dimension(1);
        if(targets.size() != rows) throw new IllegalArgumentException("Expected " + rows + " targets, got " + targets.size());

        final int[] targetIndex = new int[rows];
        final double[] probabilities = new double[rows * vocabulary];
        double totalLoss = 0.0;

        for(int row = 0; row < rows; row++) {
            final int target = (int) targets.get(row);
            if(target < 0 || target >= vocabulary) throw new IllegalArgumentException("Target " + target + " is outside the vocabulary");

            targetIndex[row] = target;

            double max = Double.NEGATIVE_INFINITY;
            for(int column = 0; column < vocabulary; column++) max = Math.max(max, logitAt(scores, vector, row, column));

            double sumExp = 0.0;
            for(int column = 0; column < vocabulary; column++) {
                final double shifted = Math.exp(logitAt(scores, vector, row, column) - max);
                probabilities[row * vocabulary + column] = shifted;
                sumExp += shifted;
            }
            for(int column = 0; column < vocabulary; column++) {
                probabilities[row * vocabulary + column] /= sumExp;
            }

            final double centeredLogit = logitAt(scores, vector, row, target) - max;
            totalLoss += -centeredLogit + Math.log(sumExp);
        }

        final double meanLoss = totalLoss / rows;
        final Tensor lossData = Tensor.fromArray(new double[]{meanLoss});
        if(!logits.requiresGrad) return new Variable(lossData, false);

        final Variable source = logits;
        return new Variable(lossData, true, List.of(source), upstream -> {
            final double scale = upstream.get(0) / rows;
            final Tensor gradient = Tensor.zeros(scores.shape());

            for(int row = 0; row < rows; row++) {
                for(int column = 0; column < vocabulary; column++) {
                    double value = probabilities[row * vocabulary + column];
                    if(column == targetIndex[row]) value -= 1.0;
                    value *= scale;

                    if(vector) gradient.set(value, column);
                    else gradient.set(value, row, column);
                }
            }

            source.accumulate(gradient);
        });
    }


    private Variable addSameShape(final Variable other) {
        final Tensor out = data.add(other.data);
        final boolean track = requiresGrad || other.requiresGrad;
        if(!track) return new Variable(out, false);

        final Variable left = this;
        final Variable right = other;
        return new Variable(out, true, List.of(left, right), upstream -> {
            if(left.requiresGrad) left.accumulate(upstream);
            if(right.requiresGrad) right.accumulate(upstream);
        });
    }

    private Variable addRowVector(final Variable bias) {
        final int rows = data.dimension(0);
        final int cols = data.dimension(1);
        final Tensor out = new Tensor(rows, cols);

        for(int row = 0; row < rows; row++) {
            for(int col = 0; col < cols; col++) out.set(data.get(row, col) + bias.data.get(col), row, col);
        }

        final boolean track = requiresGrad || bias.requiresGrad;
        if(!track) return new Variable(out, false);

        final Variable matrix = this;
        return new Variable(out, true, List.of(matrix, bias), upstream -> {
            if(matrix.requiresGrad) matrix.accumulate(upstream);
            if(!bias.requiresGrad) return;

            final Tensor biasGradient = Tensor.zeros(cols);
            for(int row = 0; row < rows; row++) {
                for(int col = 0; col < cols; col++) {
                    biasGradient.set(biasGradient.get(col) + upstream.get(row, col), col);
                }
            }
            bias.accumulate(biasGradient);
        });
    }

    private void accumulate(final Tensor upstream) {
        if(!requiresGrad) return;

        if(!Arrays.equals(data.shape(), upstream.shape())) {
            throw new IllegalArgumentException(
                "Gradient shape "
                + Arrays.toString(upstream.shape())
                + " does not match "
                + Arrays.toString(data.shape())
            );
        }

        if(grad == null) grad = Tensor.zeros(data.shape());
        grad.addInPlace(upstream, 1.0);
    }

    private static boolean broadcastsOverRows(final Variable matrix, final Variable vector) {
        return matrix.data.rank() == 2
            && vector.data.rank() == 1
            && matrix.data.dimension(1) == vector.data.size();
    }

    private static int[] outputShape(final int[] indexShape, final int dimension) {
        if(indexShape.length == 1) return new int[]{indexShape[0], dimension};
        return new int[]{indexShape[0], indexShape[1], dimension};
    }

    private static int tokenAt(final Tensor indices, final int position, final int vocabulary) {
        final int token = (int) indices.getFlat(position);
        if(token < 0 || token >= vocabulary) {
            throw new IllegalArgumentException("Index " + token + " is outside the vocabulary");
        }
        return token;
    }

    private static Variable softmaxRows(final Variable rows) {
        final Tensor scores = rows.data;
        final int rowCount = scores.dimension(0);
        final int cols = scores.dimension(1);
        final Tensor probabilities = Tensor.zeros(rowCount, cols);

        for(int row = 0; row < rowCount; row++) {
            double max = Double.NEGATIVE_INFINITY;
            for(int column = 0; column < cols; column++) max = Math.max(max, scores.get(row, column));

            double sum = 0.0;
            for(int column = 0; column < cols; column++) {
                final double shifted = Math.exp(scores.get(row, column) - max);
                probabilities.set(shifted, row, column);
                sum += shifted;
            }
            for(int column = 0; column < cols; column++) {
                probabilities.set(probabilities.get(row, column) / sum, row, column);
            }
        }

        if(!rows.requiresGrad) return new Variable(probabilities, false);

        final Variable source = rows;
        return new Variable(probabilities, true, List.of(source), upstream -> {
            final Tensor gradient = Tensor.zeros(rowCount, cols);
            for(int row = 0; row < rowCount; row++) {
                double dot = 0.0;
                for(int column = 0; column < cols; column++) dot += probabilities.get(row, column) * upstream.get(row, column);
                for(int column = 0; column < cols; column++) {
                    final double probability = probabilities.get(row, column);
                    gradient.set(probability * (upstream.get(row, column) - dot), row, column);
                }
            }
            source.accumulate(gradient);
        });
    }

    private static double logitAt(final Tensor scores, final boolean vector, final int row, final int column) {
        return vector ? scores.get(column) : scores.get(row, column);
    }

    private static List<Variable> topologicalOrder(final Variable root) {
        final List<Variable> postOrder = new ArrayList<>();
        final Set<Variable> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        final Deque<TapeFrame> stack = new ArrayDeque<>();

        seen.add(root);
        stack.push(new TapeFrame(root));


        while(!stack.isEmpty()) {
            final TapeFrame frame = stack.peek();
            if (frame.nextParent == frame.node.parents.size()) {
                stack.pop();
                postOrder.add(frame.node);
                continue;
            }

            final Variable parent = frame.node.parents.get(frame.nextParent);
            frame.nextParent++;
            if (seen.add(parent)) stack.push(new TapeFrame(parent));
        }

        return postOrder;
    }

    private static final class TapeFrame {
        private final Variable node;
        private int nextParent;

        private TapeFrame(final Variable node) {
            this.node = node;
        }
    }

    @Override public String toString() {
        return "Variable{shape=" + Arrays.toString(data.shape()) + ", requiresGrad=" + requiresGrad + "}";
    }
}
