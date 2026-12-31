from joint import Joint,rows,torch,nn,json,random,time,resource,sys

def train(run,subset,seed):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=random.Random(seed)
    if subset=='typed':
        from typed import training_rows
        data=training_rows()
    else:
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
