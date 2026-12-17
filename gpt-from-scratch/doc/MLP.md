# MLP Language Model

A bigram looks at one token. The weight row of that token is already the logit vector of next token, so there is no hidden layer and no place where several tokens can mix. An MLP reads a fixed window of tokens and learns the mixing itself.

## Full example

Same setup as the bigram note. The text is "anna annika anton berta", each character is a token, and we add EOS for the end of name.

A bigram example is `n -> a`. With a context of 3 the MLP ex is the three characters in front of the target:

input = (a, n, n), target = a

input = (n, n, a), target = EOS

So the conditional probability we want is

$P(x_{t+1} \mid x_{t-2}, x_{t-1}, x_t)$

The window length $c$ is chosen by us. Here $c = 3$. Everything older than those three characters is invisible.

## Embeddings

The token ids are indexes (not magnitudes). Token 2 is not "twice" token 1, so we do not feed the raw ids into a matrix multiply. Each token gets a learned vector. The embedding matrix is

$E \in \mathbb{R}^{|V| \times d}$

and the vector of a token is its row. For the window (a, n, n) we look up three rows and concatenate them into one vector

$x \in \mathbb{R}^{c \cdot d}$

Those rows are parameters. If the character `n` appears twice in the window, the same row is used twice and both positions send a gradient back into that row.

## Hidden layer

The concatenated window is one vector, and a single linear map can already turn it into logits! A hidden layer is what makes it a multilayer net: it builds features we did not define.

$h = \tanh(x W_1 + b_1)$

$z = h W_2 + b_2$

$W_1$ has shape $(c \cdot d) \times n$ and $W_2$ has shape $n \times |V|$. $n$ is the width of the hidden layer. $\tanh$ squashes each unit into $(-1, 1)$. Its derivative is $1 - \tanh(x)^2$, which is what autograd multiplies onto the incming gradient.

$z$ is a logit vector over the vocab, exactly like the row $W[a]$ in the bigram. Softmax makes it a distribution, and the loss is the same cross entropy. For one example

$\frac{\partial L}{\partial z_j} = p_j - 1(j = y)$

In the bigram we wrote that derivative by hand and added it to one row. Here the same derivative is the backward step of cross entropy. Autograd then carries it through $W_2$, through $\tanh$, through $W_1$ and into the embedding rows. 

## What is still fixed

The model can only see $c$ tokens. A character nine steps back does not exist for a model with $c = 8$, however large $n$ is. Making $c$ huge also makes $x$ huge, because the concatenated vector grows with $c$. The RNN in the next note keeps a hidden state while it walks, so the context is not a hard cutoff and the parameter count does not grow with the length.