# Bigram Language Model

Inorder to predict the next token this model ONLY uses info of the last token. Therefore a bigram is an NN without a hidden layer (recall that an NN usually learns the weights of how much a certain feature which we defined influences an output and in DL we use hiddenlayers to also learn those features i.e. there we don't define the features directly).

## Full example
For example we have "anna annika anton berta" and our goal is to generate another name which looks similar to this. 

For simplicity we say that each symbol represents a token so our vocabulary is

$V = {a, b, e, i, k, n, o, r, t}$

And we also add EOS for end of the name symbol (end of string).

So a training example could be: input = a and output = n or input = a and output = EOS.
So we want to learn this structure where which symbol comes most likely after another symbol.

This is nothing else as simple prob theory (as we for example also know in CRF for POS with semiring optimisation. Recall that in a CRF for POS tagging, we compute the score of a label sequence by summing emission and transition scores. These scores depend on feature functions, whose importance is determined by their learned weights. The weights are learned by maximizing the conditional log-likelihood of the correct label sequences, typically using gradient-based optimization. In neural CRFs these parameters can also be learned jointly with a NN. For example in contrast, WFSTs represent weighted transitions between states and are particularly useful in speech reco for combining pronunciation lexicons, language models, and constraints into a single efficient decoding graph (bcs composition is quite easy. Note also that we there use often WFST instead of CRF bcs if we use CRF we could only map x to y with |x|=|y|)) with conditional probs. So we want

$P(x_{t+1}|x_t)$

so for example $P(n|a)$.

This can be represented as a transitionmatrix. The dim is quite easy to see: We have $|V|$ tokens and for each token we want to save the prob for all possible next tokens. So we define

$W\in\mathbb{R}^{|V|\times|V|}$

So we could actually just count all possibilities and calculate the overall probs. But this may take to long for large inputs so we can also just train a NN which we will train for this matrix (i.e. those values inside this matrix are our parameters). In the beginning we just init it with logits (i.e. rand nums which doesn't represent any meaningful prob).
If now an input token equals $a$ we get the row of this matrix for $a$ ($z=W[a]$) which contain all probs to other tokens. So for example let $V=\{a, b, c\}$ then we have for example random nums $z=\{2.0,1.0,0.1\}$. Then we use softmax

$p_i = \frac{exp(z_i)}{\sum exp(z_j)}$

So we get a prob distribution

$p=\{0.659, 0.242, 0.099\}$

which means for example that token $a$ follows with $65.9\%$ chance to a token $a$.

We train this by minimizing our loss (for example cross entropy loss) and adapt it using gradient decent an back prop.
