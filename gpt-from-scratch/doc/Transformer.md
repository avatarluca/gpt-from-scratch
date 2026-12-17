# Transformer

The LSTM carries the past in one vector $c_t$. A token from the beginning of the name has to survive inside that vector until it is needed but a transformer does not compress the prefix! At position $t$ it looks back at the tokens $0, \ldots, t$ themselves and chooses which of them matter.

## Full example

Again "anna annika anton berta" one char per token. The window has a fixed length $c$. For the character after `ann` the positions in view are `a`, `n`, `n`.

Each character becomes a vector, the token embedding, plus a second vector that says where it sits, the position embedding. Position 0 and position 2 are different vectors even when both characters are `n`, so the model can tell the two `n`s apart.

From those vectors the block builds, for every position, a query $q$, a key $k$ and a value $v$. The score of "how much should position $t$ listen to position $s$" is

$\mathrm{score}(t, s) = \frac{q_t \cdot k_s}{\sqrt{d}}$

$d$ is the size of one head. Several heads do this on different slices of the vector and the slices are concatenated. Softmax turns one row of scores into a distribution over the positions it is allowed to see, and the output is the weighted sum of their values.

The mask is what makes it a LM rather than a model that can see the answer. Position $t$ is predicting the next character, so positions $s > t$ are still in the future. Their score is set to a large neg number and softmax gives them probability 0. The model may look at `a` and the first `n` while predicting the second `n`. It may not look at the character it is trying to predict.

## One block

A block is two residual steps, each normalized first:

$x \leftarrow x + \mathrm{Attention}(\mathrm{Norm}(x))$

$x \leftarrow x + \mathrm{FeedForward}(\mathrm{Norm}(x))$

The feed forward part is an ordinary MLP applied to each position on its own, the same idea as the hidden layer of the character MLP. The residual add means the gradient can skip a sublayer. Stacking blocks is how the same idea is repeated: the second block reads the mixtures the first block wrote, not the raw characters.

The last layer maps each position to logits over the vocabulary. The loss is the same cross entropy as every model before this one. `backward()` is still one walk of the tape. Attention, the mask, the norms and the feed-forward layer are operations on that tape.

## What this still fixes in length

The window length $c$ is chosen in advance, as it was for the MLP. A character older than $c$ is not in the room. Inside the window nothing has to be squeezed through a single recurrent state (that is the difference from the LSTM!).
