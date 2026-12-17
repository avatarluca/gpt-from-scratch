package tests;

import java.util.List;

import src.math.Tensor;
import src.model.wfst.Arc;
import src.model.wfst.Semiring;
import src.model.wfst.TropicalSemiring;
import src.model.wfst.WFST;
import src.model.wfst.WFSTModel;
import src.model.wfst.WFSTTrainer;

public class WFSTTest {
    public static void main(final String[] args) {
        testTropicalIdentities();
        testComposeAddsWeights();
        testComposeKeepsTheBetterPath();
        testComposeLoopTerminates();
        testUnmatchedLabelDropsTheArc();
        testCountedBigramIsCertain();
        testGenerateFollowsTheOnlyArc();

        System.out.println("All WFST tests passed!");
    }

    static void testTropicalIdentities() {
        final Semiring semiring = new TropicalSemiring();
        close(semiring.times(semiring.one(), 4.0), 4.0, "one does not change a weight");
        close(semiring.plus(semiring.zero(), 4.0), 4.0, "zero loses to any real path");
        close(semiring.plus(1.5, 4.0), 1.5, "plus is min");
        close(semiring.times(1.5, 4.0), 5.5, "times is plus");
        check(semiring.prefers(1.5, 4.0), "the smaller weight wins");
        check(!semiring.prefers(4.0, 1.5), "the larger weight loses");
    }

    static void testComposeAddsWeights() {
        final WFST upper = new WFST();
        final int u0 = upper.addState();
        final int u1 = upper.addState();
        upper.setStart(u0);
        upper.setFinal(u1, 0.5);
        upper.addArc(u0, u1, 1, 7, 1.0);

        final WFST lower = new WFST();
        final int l0 = lower.addState();
        final int l1 = lower.addState();
        lower.setStart(l0);
        lower.setFinal(l1, 0.25);
        lower.addArc(l0, l1, 7, 3, 2.5);

        final WFST composed = upper.compose(lower);
        check(composed.stateCount() == 2, "composed states");
        check(composed.arcCount() == 1, "composed arcs");

        final Arc arc = composed.arcsFrom(composed.start()).get(0);
        check(arc.input() == 1, "composed input");
        check(arc.output() == 3, "composed output");
        close(arc.weight(), 3.5, "composed weight");
        close(composed.finalWeight(arc.to()), 0.75, "composed final weight");
    }

    static void testComposeKeepsTheBetterPath() {
        final WFST upper = new WFST();
        final int u0 = upper.addState();
        final int u1 = upper.addState();
        upper.setStart(u0);
        upper.addArc(u0, u1, 1, 7, 1.0);
        upper.addArc(u0, u1, 1, 8, 4.0);

        final WFST lower = new WFST();
        final int l0 = lower.addState();
        final int l1 = lower.addState();
        lower.setStart(l0);
        lower.addArc(l0, l1, 7, 3, 2.0);
        lower.addArc(l0, l1, 8, 3, 0.5);

        final WFST composed = upper.compose(lower);
        check(composed.arcCount() == 1, "the two derivations become one arc");
        close(composed.arcsFrom(composed.start()).get(0).weight(), 3.0, "plus keeps min(1+2, 4+0.5)");
    }

    static void testComposeLoopTerminates() {
        final WFST upper = new WFST();
        final int left = upper.addState();
        upper.setStart(left);
        upper.setFinal(left, 0.0);
        upper.addArc(left, left, 1, 2, 1.0);

        final WFST lower = new WFST();
        final int right = lower.addState();
        lower.setStart(right);
        lower.setFinal(right, 0.0);
        lower.addArc(right, right, 2, 3, 2.0);

        final WFST composed = upper.compose(lower);
        check(composed.stateCount() == 1, "loop stays one state");
        check(composed.arcCount() == 1, "loop stays one arc");

        final Arc arc = composed.arcsFrom(composed.start()).get(0);
        check(arc.input() == 1 && arc.output() == 3, "loop labels");
        close(arc.weight(), 3.0, "loop weight");
        check(arc.to() == composed.start(), "loop returns to the same pair");
    }

    static void testUnmatchedLabelDropsTheArc() {
        final WFST upper = new WFST();
        final int u0 = upper.addState();
        final int u1 = upper.addState();
        upper.setStart(u0);
        upper.addArc(u0, u1, 1, 7, 1.0);

        final WFST lower = new WFST();
        final int l0 = lower.addState();
        lower.setStart(l0);
        lower.addArc(l0, l0, 8, 3, 1.0);

        final WFST composed = upper.compose(lower);
        check(composed.arcCount() == 0, "unmatched output and input produce no arc");
    }

    static void testCountedBigramIsCertain() {
        final Tensor data = Tensor.fromArray(new double[]{0, 1, 0, 1, 0, 1});
        final WFSTModel model = new WFSTTrainer().train(data, 2);

        close(model.bestArc(0).weight(), 0.0, "a to b is certain");
        check(model.bestArc(0).output() == 1, "a continues with b");
        close(model.bestArc(1).weight(), 0.0, "b to a is certain");
        check(model.bestArc(1).output() == 0, "b continues with a");
        close(model.loss(data), 0.0, "training loss of a certain bigram");
        check(model.machine().arcsFrom(0).size() == 1, "unseen a to a has no arc");
    }

    static void testGenerateFollowsTheOnlyArc() {
        final Tensor data = Tensor.fromArray(new double[]{0, 1, 0, 1, 0});
        final WFSTModel model = new WFSTTrainer().train(data, 2);
        final List<Integer> generated = model.generate(0, 4);

        check(generated.size() == 5, "start token plus four new tokens");
        for(int i = 0; i < generated.size(); i++) {
            check(generated.get(i) == i % 2, "generated token " + i);
        }
    }

    static void close(final double actual, final double expected, final String label) {
        if(Math.abs(actual - expected) > 1e-9) {
            throw new AssertionError(label + ": got " + actual + ", expected " + expected);
        }
    }

    static void check(final boolean condition, final String message) {
        if(!condition) throw new AssertionError(message);
    }
}
