# Implementing GPT from scratch

My own self written reference book regarding the mathematical and algorithmic background of an LLM and certain NLP/DL concepts.

## Command examples

### Phase 1
Trains with swiss german input example and stores the weights in ```out/[MODEL]-[FILE_NAME].cpkt```. Doing this twice (in a row) doesn't train the model again (it just loads it from checkpt).
```bash
java -cp out src.Main data/input.txt
```

## TODO

- [x] Phase 1: GPT from scratch for CPU
- [ ] Phase 2: Rebuild GPT with PyTorch for GPU
> Reimplement GPT using PyTorch (tensors, autograd, nn.Module, optimizers)
- [ ] Phase 3: Deepen transformer details
> Understand and implement LayerNorm, RMSNorm, Pre-Norm/Post-Norm, RoPE, SwiGLU, KV Cache, and train embeddings, Vector Jacobian Products
- [ ] Phase 4: Training
> Understand AdamW, learning rate scheduling, weight decay, gradient clipping and initialization
- [ ] Phase 5: Further
> Modern approaches especially creation of a CPU in an LLM ([Paper](https://arxiv.org/pdf/2611.26450)) and extend Phase 1 and 2 with things like watermarking.
> Extend embedding with contrastive learning.
> Extend Phase 1 with a BERT (masked language modeling) strat.

