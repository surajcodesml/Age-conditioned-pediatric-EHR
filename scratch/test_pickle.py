import pickle
from model_new.data import make_collate
from baselines.mimic.runner import CPCollateFn, make_cp_collate

base = make_collate("one_hot")
fn = make_cp_collate(base)
data = pickle.dumps(fn)
obj = pickle.loads(data)
print("SUCCESS: Pickled and unpickled CPCollateFn of size", len(data), flush=True)
