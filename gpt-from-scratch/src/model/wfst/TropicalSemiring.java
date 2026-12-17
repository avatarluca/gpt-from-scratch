package src.model.wfst;

/*
⊕ = min
⊗ = +
zero = +inf
one = 0
*/
public final class TropicalSemiring extends Semiring {
    @Override public double zero() {
        return Double.POSITIVE_INFINITY;
    }

    @Override public double one() {
        return 0.0;
    }

    @Override public double plus(final double left, final double right) {
        return Math.min(left, right);
    }

    @Override public double times(final double left, final double right) {
        if(left == zero() || right == zero()) return zero();
        return left + right;
    }
}
