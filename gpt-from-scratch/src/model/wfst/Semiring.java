package src.model.wfst;


public abstract class Semiring {
    public abstract double zero();

    public abstract double one();

    public abstract double plus(double left, double right);

    public abstract double times(double left, double right);

    /*
    comparison of two weights under semiring
    */
    public boolean prefers(final double challenger, final double incumbent) {
        final double combined = plus(incumbent, challenger);
        return combined == challenger && combined != incumbent;
    }
}
