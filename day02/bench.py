import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)
M = 't11/day02/base_model'
tok = AutoTokenizer.from_pretrained(M)
for L in (64, 128, 256):
    ids = torch.randint(0, 1000, (1, L))
    mdl = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32)
    t = time.time()
    out = mdl(ids, labels=ids)
    out.loss.backward()
    print('len', L, 'sec', round(time.time() - t, 2))
    del mdl, out
