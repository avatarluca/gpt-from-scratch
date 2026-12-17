# Weighted finite-state transducer

The bigram note already said the conditional probabilities can be counted instead of trained. A WFST is that count, drawn as a graph. It is not a neural net. There is no hidden state and no gradient. The weight on an arc is just $- \log P$.

## Full example

Same names: "anna annika anton berta", one character per token.

After reading `a`, the machine is in the state `a`. That state means "the previous token was a". From there the attested continuations are arcs, for example

$a \xrightarrow{n:n \;/\; -\log P(n|a)} n$

The label before the colon is the input symbol, the label after it is the output symbol. On this language-model machine they are the same character: we read `n` and we emit `n`. The number after the slash is the weight. A path score is the sum of the weights along the arcs. In the tropical semiring the best path is the one with the smallest sum, because $-\log p$ is small when $p$ is large.

We have for example for the file that is only `ababab`, the counts are $P(b|a) = 1$ and $P(a|b) = 1$. Both weights are $-\log 1 = 0$. The graph has two states and two arcs, and generation walks them forever.

An unseen pair has no arc at all. The neural bigram would still give that pair a tiny probability. The WFST says the path does not exist :( (quite bad ngl).

## Semiring

This machine uses `TropicalSemiring`:

| | tropical |
|---|---|
| ⊕ | min |
| ⊗ | + |
| zero | \(+\infty\) |
| one | 0 |

⊕ joins alternative paths. ⊗ extends a path by one arc. zero is a missing path, one is the weight of an empty path, because \(-\log 1 = 0\). Composition calls ⊗. If two derivations build the same arc, they are merged with ⊕, which here keeps the smaller weight. That is the \(\min_y\) in the formula below. Viterbi is the same ⊕ walked over a whole string: at each state keep only the incoming path that wins ⊕, then follow those choices backwards (took this from NLP lecture @ ETH Zurich).

## Composition

The reason to write the bigram this way, instead of leaving it as the matrix $W$, is composition. A second machine can rewrite or restrict the symbols. If the first machine has an arc $x\!:\!y$ with weight $w_1$ and the second has $y\!:\!z$ with weight $w_2$, the composed machine has one arc

$x \xrightarrow{z \;/\; w_1 + w_2}$

and its state is the pair of the two old states. In formulas, for the tropical semiring,

$(f \circ g)(x, z) = \min_y \; f(x, y) + g(y, z)$

That is also the operation used in speech reco to fold a pronunciation lexicon, a language model, and a constraint into one decoding graph. A CRF wants $|x| = |y|$ because each input position has one label. A transducer does not: one arc can consume a char and emit a word, or consume several symbols and emit one. This implementation has no epsilon arcs, so every arc consumes one symbol and emits one symbol (this is a TODO).

## What this does not do

Counting one pass over the text builds the machine exactly. There is nothing to save beyond the graph, and nothing to optimise. The RNN is still the model that can carry information from further back than one token. The WFST bigram cannot!! Its value is that the probabilities are exact, and that another machine can be composed onto it without retraining (which isn't that important in LM so its better in speech reco)
