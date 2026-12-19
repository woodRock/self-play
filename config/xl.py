# xl model: n_layer=12, n_head=12, n_embd=768 (head dimension 64 at every scale)
# Everything not listed here uses the defaults at the top of train.py, which are
# identical across scales.  Effective batch is 32 sequences of 128 tokens.
n_layer = 12
n_head = 12
n_embd = 768
batch_size = 8
gradient_accumulation_steps = 4
