package src.model.wfst;

import src.math.Tensor;

/*
Counts token pairs and turns them into arc weights.
P(t|q) = count(q, t) / count(q) and arc weight is -log of that.
*/
public final class WFSTTrainer {
    public WFSTModel train(final Tensor data, final int vocabularySize) {
        if(vocabularySize < 1) throw new IllegalArgumentException("Vocabulary must be positive");
        if(data.size() < 2) throw new IllegalArgumentException("Need at least two tokens");

        final long[][] counts = new long[vocabularySize][vocabularySize];
        for(int i = 0; i < data.size() - 1; i++) {
            final int from = (int) data.get(i);
            final int to = (int) data.get(i + 1);
            if(from < 0 || from >= vocabularySize || to < 0 || to >= vocabularySize) {
                throw new IllegalArgumentException("Token id is outside the vocabulary");
            }
            counts[from][to]++;
        }

        final WFST machine = new WFST();
        for(int state = 0; state < vocabularySize; state++) {
            final int id = machine.addState();
            machine.setFinal(id, 0.0);
        }
        machine.setStart(0);

        for(int from = 0; from < vocabularySize; from++) {
            long total = 0;
            for(int to = 0; to < vocabularySize; to++) total += counts[from][to];
            if(total == 0) continue;

            for(int to = 0; to < vocabularySize; to++) {
                if(counts[from][to] == 0) continue;
                final double probability = counts[from][to] / (double) total;
                final double weight = probability == 1.0 ? 0.0 : -Math.log(probability);
                machine.addArc(from, to, to, to, weight);
            }
        }

        return new WFSTModel(machine, vocabularySize);
    }
}
