"""RuBERT shared encoder with intent and BIO heads."""
import json, random, resource, time, sys
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from corpus import rows

torch.set_num_threads(4)
BASE='models/bert'

class Joint(nn.Module):
    def __init__(self,intents,tags):
        super().__init__()
        self.intents,self.tags=intents,tags
        self.tok=AutoTokenizer.from_pretrained(BASE)
        self.enc=AutoModel.from_pretrained(BASE)
        self.enc.embeddings.requires_grad_(False)
        h=self.enc.config.hidden_size
        self.drop=nn.Dropout(.1)
        self.intent=nn.Linear(2*h,len(intents))
        self.bio=nn.Linear(h,len(tags))

    def forward(self,ids,mask):
        h=self.drop(self.enc(ids,attention_mask=mask).last_hidden_state)
        pool=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return self.intent(torch.cat([h[:,0],pool],1)), self.bio(h)

    @torch.inference_mode()
    def predict(self,text):
        x=self.tok(text,return_offsets_mapping=True,return_tensors='pt')
        a,b=self(x.input_ids,x.attention_mask)
        spans=[]
        prev=None
        for (i,j),idx in zip(x.offset_mapping[0].tolist(),b[0].argmax(-1).tolist()):
            tag=self.tags[idx]
            if j>i and tag!='O':
                if tag.startswith('I') and prev==tag[2:]:
                    spans[-1]['end']=j
                else:
                    spans.append(dict(start=i,end=j,type=tag[2:]))
            prev=tag[2:]
        return self.intents[a.argmax().item()],spans

def load(run):
    p=torch.load('models/'+run+'.pt',map_location='cpu',weights_only=True)
    net=Joint(p['intents'],p['tags'])
    missing,extra=net.load_state_dict(p['weights'],strict=False)
    assert not extra and all(k.startswith('enc.embeddings.') for k in missing)
    return net.eval()

def train(run,subset,seed):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=random.Random(seed)
    data=rows('fit')
    if subset=='real': data=[r for r in data if r['origin']=='adaptation']
    if subset=='half': data=data[::2]
    intents=sorted({r['command']['intent'] for r in data})
    tags=['O']+sorted({p+e['type'] for r in data for e in r['entities'] for p in ['B-','I-']})
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    net=Joint(intents,tags).to(device)
    x=net.tok([r['text'] for r in data],return_offsets_mapping=True,padding=True,return_tensors='pt')
    y=torch.tensor([intents.index(r['command']['intent']) for r in data])
    z=torch.full_like(x.input_ids,-100)
    for i,offsets in enumerate(x.offset_mapping.tolist()):
        for j,(a,b) in enumerate(offsets):
            if a==b: continue
            z[i,j]=0
            for e in data[i]['entities']:
                if a<e['end'] and b>e['start']:
                    z[i,j]=tags.index(('B-' if a<=e['start'] else 'I-')+e['type'])
                    break
    opt=torch.optim.AdamW([{'params':net.enc.parameters(),'lr':6e-5},
        {'params':list(net.intent.parameters())+list(net.bio.parameters()),'lr':.001}])
    w=torch.ones(len(tags),device=device)
    w[0]=.25
    history=[]
    indices=list(range(len(data)))
    for epoch in range(10):
        rng.shuffle(indices)
        losses=[]
        for i in range(0,len(indices),32):
            ix=indices[i:i+32]
            ids,mask,act,bio=[t[ix].to(device) for t in (x.input_ids,x.attention_mask,y,z)]
            opt.zero_grad()
            a,b=net(ids,mask)
            loss=nn.functional.cross_entropy(a,act)+nn.functional.cross_entropy(b.transpose(1,2),bio,weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        history.append(torch.stack(losses).mean().item())
        print(run,epoch+1,history[-1],time.perf_counter()-start,flush=True)
    torch.save(dict(intents=intents,tags=tags,weights={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}), 'models/'+run+'.pt')
    json.dump(dict(seed=seed,n=len(data),subset=subset,device=device,loss=history,
        seconds=time.perf_counter()-start,rss=resource.getrusage(0).ru_maxrss,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)),open('results/'+run+'.json','w'),indent=2)

if __name__=='__main__':
    train(sys.argv[1],sys.argv[2],int(sys.argv[3]))
