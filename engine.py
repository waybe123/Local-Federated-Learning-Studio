import csv,io,json,time,copy,hashlib,re
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.datasets import load_digits,load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
torch.set_num_threads(2)
def dataset(c):
 data=c.get('data') or Path('sample.json').read_text()
 if data.strip().startswith('{'):
  sample=json.loads(data)['dataset']
  x,y=(load_digits if sample=='Digits' else load_iris)(return_X_y=True)
  x=x/16 if sample=='Digits' else x/8
 else:
  rows=list(csv.DictReader(io.StringIO(data)))
  if not rows or len(rows)>50000:raise ValueError('Use 1–50000 rows')
  y=[r.pop(c['target']) for r in rows];x=np.array([list(r.values()) for r in rows],float)
 if not np.isfinite(x).all() or not 1<=x.shape[1]<=1024:raise ValueError('Provide up to 1024 finite numeric features')
 labels,y=np.unique(y,return_inverse=True)
 if not 2<=len(labels)<=100:raise ValueError('Use 2–100 classes')
 return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.long),labels.tolist()
def partition(c):
 n=int(c['clients']);seed=int(c['seed']);rng=np.random.default_rng(seed)
 if not (2<=n<=32 and .05<=c['testSplit']<=.5 and .01<=c['alpha']<=100 and c['sampleCap']>=0):raise ValueError('Check clients, test split, alpha or sample cap')
 x,y,labels=dataset(c)
 tr,te=train_test_split(np.arange(len(y)),test_size=c['testSplit'],random_state=seed,stratify=y)
 if len(tr)<n:raise ValueError('Too few rows')
 mode=c['partition']
 if mode=='Dirichlet':
  groups=[[] for _ in range(n)]
  for k in range(len(labels)):
   ids=tr[y.numpy()[tr]==k]
   for i,j in zip(ids,rng.choice(n,len(ids),p=rng.dirichlet([c['alpha']]*n))):groups[j].append(int(i))
  for g in groups:
   if not g:g.append(max(groups,key=len).pop())
  parts=[rng.permutation(g) for g in groups]
 elif mode=='Unequal':
  sizes=1+rng.multinomial(len(tr)-n,rng.dirichlet(np.ones(n)))
  parts=np.split(tr,np.cumsum(sizes)[:-1])
 else:
  if mode=='Label skew':tr=tr[np.argsort(y.numpy()[tr])]
  parts=np.array_split(tr,n)
 if c['sampleCap']:parts=[g[:int(c['sampleCap'])] for g in parts]
 union=np.concatenate([te]+parts)
 if len(union)!=len(np.unique(union)) or any(not len(g) for g in parts):raise ValueError('Invalid partition')
 info=dict(labels=labels,distribution=[np.bincount(y[g].numpy(),minlength=len(labels)).tolist() for g in parts],test=len(te),features=x.shape[1])
 return x,y,parts,te,info
def preview(c):return partition(c)[-1]
def aggregate(items):
 if not items or min(n for n,w in items)<=0:raise ValueError('No valid updates')
 base=items[0][1]
 for n,w in items:
  if w.keys()!=base.keys() or any(w[k].shape!=v.shape or w[k].dtype!=v.dtype or not torch.isfinite(w[k]).all() for k,v in base.items()):raise ValueError('Incompatible update')
 total=sum(n for n,w in items)
 return {k:sum(w[k]*(n/total) for n,w in items) for k in base}
def serialize(weights):
 buf=io.BytesIO();np.savez(buf,**{k:v.detach().numpy() for k,v in weights.items()});return buf.getvalue()
def proximal(model,ref):
 return sum((v-ref[k]).square().sum() for k,v in model.named_parameters())/2
def local(model,x,y,c,opts,check):
 ref=model.state_dict()
 net=copy.deepcopy(model);net.train()
 opt=torch.optim.SGD(net.parameters(),lr=c['lr'])
 epochs=int(opts.get('epochs',c['epochs']));batch=int(opts.get('batch',c['batch']))
 if not 1<=epochs<=30 or not 1<=batch<=1024:raise ValueError('Invalid local settings')
 steps=0;loss=0.
 for _ in range(epochs):
  for ids in torch.randperm(len(x)).split(batch):
   check()
   opt.zero_grad();L=nn.functional.cross_entropy(net(x[ids]),y[ids]);loss+=L.item()
   if c['algorithm']=='FedProx':L=L+c['mu']*proximal(net,ref)
   L.backward();opt.step();steps+=1
 with torch.no_grad():
  acc=(net(x).argmax(1)==y).float().mean().item()
  norm=(2*proximal(net,ref)).sqrt().item()
 if not np.isfinite(norm):raise ValueError('Non-finite update. Scale features and reduce learning rate.')
 return net,dict(steps=steps,loss=loss/steps,accuracy=acc,norm=norm)
@torch.no_grad()
def evaluate(net,x,y):
 z=net(x);p=z.argmax(1)
 return dict(accuracy=(p==y).float().mean().item(),F1=f1_score(y.numpy(),p.numpy(),average='macro'),loss=nn.functional.cross_entropy(z,y).item())
def train(c,d,log):
 seed=int(c['seed']);torch.manual_seed(seed)
 rounds=int(c['rounds']);alg=c['algorithm'];central=alg=='Centralized';only=alg=='Local-only'
 if not (1<=rounds<=200 and 0<c['fraction']<=1 and 0<=c['dropout']<=1 and 0<c['lr']<=5 and 0<=c['mu']<=100 and 0<=c['latencyMs']<=5000 and 1<=c['seconds']<=3600):raise ValueError('Invalid training parameters')
 x,y,parts,te,info=partition(c)
 if central:parts=[np.concatenate(parts)]
 n=len(parts);inputs=x.shape[1];outputs=len(info['labels'])
 if c['model']=='CNN':
  if inputs!=64:raise ValueError('CNN expects 8 × 8 images')
  model=nn.Sequential(nn.Unflatten(1,(1,8,8)),nn.Conv2d(1,8,3),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(72,outputs))
 elif c['model']=='MLP':model=nn.Sequential(nn.Linear(inputs,48),nn.ReLU(),nn.Linear(48,outputs))
 else:model=nn.Linear(inputs,outputs)
 config=json.loads(c.get('nodes') or '{}')
 opts=[config.get(str(i+1),{}) for i in range(n)]
 for o in opts:
  if not 0<=o.get('probability',1)<=1 or not 0<=o.get('latencyMs',0)<=5000:raise ValueError('Invalid probability or latency')
 locals_=[copy.deepcopy(model) for _ in parts] if only else []
 fingerprint=hashlib.sha256(json.dumps({k:v for k,v in c.items() if k not in ('rounds','resume','seconds')},sort_keys=True).encode()).hexdigest()
 (d/'partition.json').write_text(json.dumps(dict(clients=[a.tolist() for a in parts],testIndices=te.tolist(),**info)))
 history=[];volume=steps=0
 if c['resume']:
  if only or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9a-f]{6}',c['resume']):raise ValueError('Use a valid global checkpoint ID')
  src=d.parent/c['resume'];state=json.loads((src/'checkpoint.json').read_text())
  if fingerprint!=state['fingerprint']:raise ValueError('Configuration differs from checkpoint')
  with np.load(src/'global.npz',allow_pickle=False) as weights:model.load_state_dict({k:torch.tensor(weights[k]) for k in weights.files})
  history=state['history'];volume=history[-1]['bytes'];steps=history[-1]['steps']
  if rounds<=len(history):raise ValueError('Increase total rounds')
 start=time.monotonic()
 for r in range(len(history)+1,rounds+1):
  rng=np.random.default_rng(seed+r);torch.manual_seed(seed+r)
  active=list(range(n)) if central or only else [int(i) for i in rng.permutation(n)[:int(np.ceil(n*c['fraction']))] if rng.random()>=c['dropout'] and rng.random()<opts[i].get('probability',1)]
  states=['Waiting' if i in active else 'Unavailable' for i in range(n)]
  updates=[];reports=[];size=len(serialize(model.state_dict()))
  def event(i,s):
   states[i]=s;log(round=r,states=states.copy(),info=info,clients=reports.copy(),history=history.copy())
  if not active:event(0,'Unavailable')
  for i in active:
   ids=parts[i];opt={} if central else opts[i]
   if not (central or only):
    event(i,'Receiving');time.sleep(opt.get('latencyMs',c['latencyMs'])/1000)
   event(i,'Training')
   net,report=local(locals_[i] if only else model,x[ids],y[ids],c,opt,log)
   if only:
    locals_[i]=net;report['test']=evaluate(net,x[te],y[te])
   elif central:model=net
   else:
    event(i,'Sending');updates.append((len(ids),net.state_dict()))
    time.sleep(opt.get('latencyMs',c['latencyMs'])/1000)
   steps+=report['steps'];reports.append(dict(id=i+1,samples=len(ids),**report));event(i,'Completed')
  if updates:
   log(states=['Aggregating' if i in active else 'Unavailable' for i in range(n)])
   model.load_state_dict(aggregate(updates))
  if only:metrics={k:float(np.mean([v['test'][k] for v in reports])) for k in ['accuracy','F1','loss']}
  else:metrics=evaluate(model,x[te],y[te])
  payload=serialize(model.state_dict());up=len(updates)*len(payload);down=size*len(updates);volume+=up+down
  history.append(dict(round=r,participants=len(active),upload=up,download=down,bytes=volume,steps=steps,clients=reports,**metrics))
  if not only:
   (d/'global.npz').write_bytes(payload)
   (d/'checkpoint.json').write_text(json.dumps(dict(history=history,fingerprint=fingerprint)))
  log(history=history.copy(),states=states.copy())
 if not any(row['participants'] for row in history):raise ValueError('No clients participated')
 with open(d/'history.csv','w',newline='') as f:
  w=csv.DictWriter(f,[k for k in history[0] if k!='clients'],extrasaction='ignore');w.writeheader();w.writerows(history)
 (d/'report.md').write_text(f'# {alg}\n\nSingle-machine simulation. Estimated total payload {volume} bytes.\n\n'+json.dumps(metrics))
 return dict(metrics=metrics,trainingSeconds=time.monotonic()-start,bytes=volume,modelBytes=len(payload),params=sum(p.numel() for p in model.parameters()),steps=steps,history=history)
