# LSTM

The RNN writes a new hidden state on every token:

$h_t = \tanh(e_t W_{xh} + h_{t-1} W_{hh} + b)$

The derivative of $\tanh$ is at most 1. A gradient that starts at the end of a long sequence is multiplied by that factor once per step, so the early tokens stop moving their weights. The LSTM keeps a second vector, the cell $c_t$, and edits it with gates instead of overwriting it.

## Full example

Again "anna annika anton berta", one character per token. $h_0 = 0$ and $c_0 = 0$.

Read `a`. Four small networks look at the embedding of `a` and at $h_0$:

$i_t = \sigma(e_t W_{xi} + h_{t-1} W_{hi} + b_i)$

$f_t = \sigma(e_t W_{xf} + h_{t-1} W_{hf} + b_f)$

$g_t = \tanh(e_t W_{xg} + h_{t-1} W_{hg} + b_g)$

$o_t = \sigma(e_t W_{xo} + h_{t-1} W_{ho} + b_o)$

$\sigma$ is the sigmoid, so $i_t$, $f_t$ and $o_t$ are vectors with entries in $(0, 1)$. They are switches. $g_t$ is the new content, still squashed by $\tanh$ into $(-1, 1)$.

The cell is then

$c_t = f_t \odot c_{t-1} + i_t \odot g_t$

$f_t \odot c_{t-1}$ keeps a fraction of the old memory. $i_t \odot g_t$ writes a fraction of the new content. $\odot$ is element-wise multiplication, so each unit of the cell has its own switch. The hidden state that the next-token layer actually reads is

$h_t = o_t \odot \tanh(c_t)$

$o_t$ chooses how much of the cell is visible. The cell itself is not passed through a $\tanh$ before it is stored, so a value sitting in $c$ can ride forward for many characters. The forget bias starts at 1, which makes $f_t$ begin near $\sigma(1) \approx 0.73$ instead of $\sigma(0) = 0.5$. The cell starts open.

From $h_t$ the readout is the same logit layer as in the RNN, and the loss is the same cross entropy. `backward()` walks the tape through every gate and back through time. There is still one tape. The gates are just more operations on it.

## What is different from the RNN

An RNN has one transition. An LSTM has a memory and three switches around a candidate write. The parameter count is larger: each gate has its own input matrix and its own recurrent matrix. The thing the model can do, that the plain RNN does badly on a long sequence, is keep a bit from early in the name available when it has to predict a later character.
