# small model: n_layer=4, n_head=4, n_embd=256 (head dimension 64 at every scale)
# Everything not listed here uses the defaults at the top of train.py, which are
# identical across scales.  Effective batch is 32 sequences of 128 tokens.
n_layer = 4
n_head = 4
n_embd = 256
batch_size = 16
gradient_accumulation_steps = 2
