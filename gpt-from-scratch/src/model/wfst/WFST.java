package src.model.wfst;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/*
A weighted finite-state transducer.
*/
public final class WFST {
    private final Semiring semiring;
    private final List<List<Arc>> arcs = new ArrayList<>();
    private final List<Double> finalWeight = new ArrayList<>();
    private int start = -1;


    public WFST() {
        this(new TropicalSemiring());
    }

    public WFST(final Semiring semiring) {
        if(semiring == null) throw new IllegalArgumentException("semiring must not be null");
        this.semiring = semiring;
    }


    public Semiring semiring() {
        return semiring;
    }


    public int addState() {
        arcs.add(new ArrayList<>());
        finalWeight.add(null);
        return arcs.size() - 1;
    }

    public void setStart(final int state) {
        checkState(state);
        this.start = state;
    }

    public int start() {
        return start;
    }

    public void setFinal(final int state, final double weight) {
        checkState(state);
        finalWeight.set(state, weight);
    }

    public Double finalWeight(final int state) {
        checkState(state);
        return finalWeight.get(state);
    }

    public void addArc(final int from, final int to, final int input, final int output, final double weight) {
        checkState(from);
        checkState(to);

        final List<Arc> outgoing = arcs.get(from);
        for(int i = 0; i < outgoing.size(); i++) {
            final Arc arc = outgoing.get(i);
            if(arc.to() != to || arc.input() != input || arc.output() != output) continue;
            // Two derivations of the same arc. ⊕ keeps one weight. In the tropical semiring that is the min.
            outgoing.set(i, new Arc(to, input, output, semiring.plus(arc.weight(), weight)));
            return;
        }

        outgoing.add(new Arc(to, input, output, weight));
    }

    public List<Arc> arcsFrom(final int state) {
        checkState(state);
        return Collections.unmodifiableList(arcs.get(state));
    }

    public int stateCount() {
        return arcs.size();
    }

    public int arcCount() {
        int count = 0;
        for(final List<Arc> outgoing : arcs) count += outgoing.size();
        return count;
    }

    /*
    (f ∘ g)(x, z) = min over y of f(x, y) + g(y, z).
    f is this machine. Its output label has to equal g's input label.
    */
    public WFST compose(final WFST other) {
        if(start < 0 || other.start < 0) throw new IllegalStateException("Both machines need a start state");
        if(other.semiring.getClass() != semiring.getClass()) {
            throw new IllegalArgumentException("Composition needs the same semiring on both machines");
        }

        final WFST result = new WFST(semiring);
        final Map<Long, Integer> pairState = new HashMap<>();
        final ArrayDeque<int[]> pending = new ArrayDeque<>();

        final int resultStart = result.addState();
        pairState.put(pair(start, other.start), resultStart);
        result.setStart(resultStart);
        markFinal(result, resultStart, this, start, other, other.start);
        pending.add(new int[]{start, other.start});

        while(!pending.isEmpty()) {
            final int[] current = pending.removeFirst();
            final int leftState = current[0];
            final int rightState = current[1];
            final int from = pairState.get(pair(leftState, rightState));

            for(final Arc left : arcs.get(leftState)) {
                for(final Arc right : other.arcs.get(rightState)) {
                    if(left.output() != right.input()) continue;

                    final long nextPair = pair(left.to(), right.to());
                    Integer to = pairState.get(nextPair);
                    if(to == null) {
                        to = result.addState();
                        pairState.put(nextPair, to);
                        markFinal(result, to, this, left.to(), other, right.to());
                        pending.add(new int[]{left.to(), right.to()});
                    }

                    result.addArc(from, to, left.input(), right.output(), semiring.times(left.weight(), right.weight()));
                }
            }
        }

        return result;
    }


    private void checkState(final int state) {
        if(state < 0 || state >= arcs.size()) throw new IllegalArgumentException("Unknown state " + state);
    }

    private static void markFinal(
        final WFST result,
        final int resultState,
        final WFST left,
        final int leftState,
        final WFST right,
        final int rightState
    ) {
        final Double leftFinal = left.finalWeight.get(leftState);
        final Double rightFinal = right.finalWeight.get(rightState);
        if(leftFinal == null || rightFinal == null) return;
        result.setFinal(resultState, left.semiring.times(leftFinal, rightFinal));
    }

    private static long pair(final int left, final int right) {
        return (((long) left) << 32) | (right & 0xffffffffL);
    }
}
