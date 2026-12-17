# RNN Language Model

The MLP reads a fixed window and then forgets it. An RNN walks the text one token at a time and keeps a vector that is a summary of everything it has already seen. The summary is the hidden state $h_t$.

## Full example

Again "anna annika anton berta", one character per token.

Start from $h_0 = 0$. Read `a` and produce $h_1$, which is some summary of "I have seen a". From $h_1$ we predict the next character, and the target is `n`. Then we read `n`, produce $h_2$ from $h_1$ and this new `n`, and predict the next character, and so on.

So at every position we want

$P(x_{t+1} \mid x_t, x_{t-1}, \ldots, x_1)$

REMEMBER: The MLP wrote that condition as a window of length $c$. The RNN does not cut the history off (quite cool). $h_{t-1}$ is the stand-in for the whole prefix. How much of that prefix actually survives inside $h$ is something the weights have to learn.

## One step

$e_t$ is the embedding of the token at time $t$, the same kind of row lookup as in the MLP. Then

$h_t = \tanh(e_t W_{xh} + b_x + h_{t-1} W_{hh} + b_h)$

$z_t = h_t W_{hy} + b_y$

$W_{xh}$ mixes the new token into the state. $W_{hh}$ mixes the previous state into the new state. Both biases are learned. $z_t$ is again a logit vector over the vocabulary, and softmax plus cross entropy are unchanged:

$\frac{\partial L}{\partial z_j} = p_j - 1(j = y)$

The important constraint is that $W_{xh}$, $W_{hh}$, $W_{hy}$ and the biases are the same at every time step. The state changes. The update rule does not. That is why an RNN can run on a sequence of length 8 or length 800 with the same number of parameters. An MLP would need a wider concatenated input for the longer window.

## Loss and backpropagation through time (implementation in Java gpt)

On a training sequence we do the step above at every position and average the cross entropies. Each $h_t$ was computed from $h_{t-1}$ by ordinary `Variable` operations, so the tape already contains the chain

$h_t \rightarrow h_{t-1} \rightarrow \cdots \rightarrow h_1$

One `backward()` walks that chain from the last loss back to the first token. That walk is backpropagation through time. There is no second algorithm next to autograd. Unrolling the loop in the forward pass builds the tape, and the tape is the unrolled net.

The derivative of $\tanh$ is at most 1. Multiplied once per step, a gradient from late in the sequence can shrink until the early tokens barely move their weights. For a short sequence this is harmless. It is the reason an LSTM exists later: its gates are a way to carry a value across many steps without multiplying it by a small $\tanh$ derivative every time.
