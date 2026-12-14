import sys,os,tempfile
sys.path.insert(0,os.getcwd())
from studio import *
import torch
c=json.loads('{"algorithm":"FedAvg","partition":"IID","model":"MLP","clients":5,"rounds":10,"fraction":1,"epochs":1,"lr":0.1,"batch":32,"mu":0.1,"alpha":0.3,"seed":42,"testSplit":0.2,"sampleCap":0,"dropout":0,"latencyMs":0,"seconds":300,"target":"target","resume":""}')
def test(**kw):
 with tempfile.TemporaryDirectory() as t:
  return engine.train(dict(c,**kw),Path(t),lambda **kw:None)
for mode in ['IID','Dirichlet','Label skew','Unequal']:
 x,y,groups,te,info=engine.partition(dict(c,partition=mode))
 assert len(set(np.concatenate(groups+[te])))==len(y)
assert engine.aggregate([(1,{'x':torch.tensor([2.])}),(3,{'x':torch.tensor([6.])})])['x'].item()==5
for v in [torch.tensor([1]),torch.tensor([1.,2.])]:
 try:engine.aggregate([(1,{'x':torch.tensor([1.])}),(2,{'x':v})])
 except ValueError:continue
 raise AssertionError()
model=torch.nn.Linear(1,1,bias=False)
assert torch.allclose(engine.proximal(model,{'weight':model.weight.detach()+2}),torch.tensor(2.))
a=test(rounds=1,nodes='{"1":{"probability":0}}')
assert a['history'][0]['participants']==4 and a['bytes']==8*a['modelBytes']
assert test(rounds=1,fraction=.4,model='CNN')['history'][0]['participants']==2
assert test(rounds=1,model='Logistic')['steps']>0
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)/'20260101-000000-abcdef';d.mkdir()
 engine.train(dict(c,rounds=1),d,lambda **kw:None)
 other=d.parent/'next';other.mkdir()
 assert engine.train(dict(c,rounds=2,resume=d.name),other,lambda **kw:None)['metrics']==test(rounds=2)['metrics']
out=[]
for alg,mode in [('Centralized','IID'),('Local-only','IID'),('FedAvg','IID'),('FedAvg','Dirichlet'),('FedProx','IID'),('FedProx','Dirichlet')]:
 a=test(algorithm=alg,partition=mode)
 assert a['history'][0]['clients'][0]['norm']>0
 out.append(dict(algorithm=alg,partition=mode,**a))
 print(alg,mode,a['metrics'],a['bytes'],a['trainingSeconds'],a['steps'],flush=True)
assert out[2]['metrics']!=out[4]['metrics']
Path('benchmark.json').write_bytes(encode(out))
