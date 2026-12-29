"""Reproduce Query 10M. Run with Python 3.12, NumPy and OPENBLAS_NUM_THREADS=2."""
import base64, hashlib, json, math, random, re, sqlite3, time
from pathlib import Path
import numpy as np

tables="books games films toys cars tools flowers shirts bikes".split()
columns="name id price score stock".split()
actions=columns+["count","all"]
filters=columns[1:]
operators={"above":">","below":"<","equal to":"=","over":">","under":"<","equals":"="}
reserved=[15,25,35,45,55,65,14,27,33,49,51,62,76,88,94]
values=[n for n in range(10,100) if n not in reserved]
verbs=["show","list","find"]
def examples():
    for table in tables:
        for field in actions:
            projection={"count":"COUNT(*)","all":"*"}.get(field,field)
            for key in filters:
                for op,symbol in operators.items():
                    for n in values:
                        yield [v+f" {field} from {table} with {key} {op} {n}:" for v in verbs],f" SELECT {projection} FROM {table} WHERE {key} {symbol} {n};\n"
            if field=="count": continue
            for key in filters:
                for word,direction in [("highest","DESC"),("lowest","ASC")]:
                    for n in [1,3,5,10]:
                        yield [v+f" {field} from {table} by {word} {key} limit {n}:" for v in verbs],f" SELECT {projection} FROM {table} ORDER BY {key} {direction} LIMIT {n};\n"

def split():
    sets=[{},{},{}]
    for prompts,answer in examples():
        # Keep all paraphrases of the same SQL in the same partition.
        part=int(hashlib.sha256(answer.encode()).hexdigest()[:8],16)%20
        idx=1 if part==0 else 2 if part==1 else 0
        if answer not in sets[idx]: sets[idx][answer]=[]
        sets[idx][answer].extend(prompts)
    return [[(ps,a) for a,ps in rows.items()] for rows in sets]

def pieces(text):
    return re.findall(r" ?[A-Za-z]+|[0-9]| ?[^\w\s]+|\s",text)

def tokenizer(train):
    words=sorted({t for prompts,a in train for p in prompts for t in pieces(p+a)})
    vocab=sorted(set("".join(words)))
    merges=[]
    for word in words:
        parts=encode(word,vocab,merges)
        while len(parts)>1:
            i,j=parts[:2]
            term=vocab[i-1]+vocab[j-1]
            if term not in vocab:
                vocab.append(term)
                merges.append([i,j])
            parts=[vocab.index(term)+1]+parts[2:]
    return vocab,merges

def encode(text,vocab,merges):
    ids=[vocab.index(c)+1 for c in text]
    for a,b in merges:
        if a not in ids: continue
        out=[]
        for i in ids:
            if i==b and out and out[-1]==a:
                out[-1]=vocab.index(vocab[a-1]+vocab[b-1])+1
            else: out.append(i)
        ids=out
    return ids

train,dev,test=split()
vocab,merges=tokenizer(train)

assert len(vocab)==231
D,H,L,T=320,4,8,32
V=len(vocab)+1
config=dict(context=T,width=D,heads=H,layers=L,expansion=4,activation=0,
            normalization=1,position=0,initialization=0,tied=0)
randomizer=np.random.default_rng(731)
picker=random.Random(731)
def initialize():
    w={}
    def normal(*shape,sd=.025):
        return randomizer.standard_normal(shape,dtype=np.float32)*sd
    def norm(k):
        w[k+"Gain"]=np.ones(D,"f")
        w[k+"Bias"]=np.zeros(D,"f")
    w["tokens"]=normal(V,D,sd=.085)
    w["positions"]=normal(T,D,sd=.09)
    for layer in range(L):
        k=str(layer)
        norm(k+"a")
        norm(k+"f")
        w[k+"qkv"]=normal(D,3*D,sd=.032)
        w[k+"out"]=normal(D,D,sd=.007)
        w[k+"up"]=normal(D,4*D,sd=.028)
        w[k+"down"]=normal(4*D,D,sd=.004)
    w["gain"]=np.ones(D,"f")
    w["bias"]=np.zeros(D,"f")
    w["readout"]=normal(D,V)
    assert sum(a.size for a in w.values())==10_000_000
    return w

def softmax(x):
    x-=x.max(axis=-1,keepdims=True)
    np.exp(x,out=x)
    x/=x.sum(axis=-1,keepdims=True)
    return x

def forward(w,ids):
    b,t=ids.shape
    cache={}
    def norm(x,key=""):
        scale=np.reciprocal(np.sqrt((x*x).mean(1,keepdims=True)+1e-5))
        z=x*scale
        cache[key+"norm"]=(scale,z)
        return z*w[key+("Gain" if key else "gain")]+w[key+("Bias" if key else "bias")]
    def heads(x):
        return x.reshape(b,t,H,-1).transpose(0,2,1,3)
    x=(w["tokens"][ids]+w["positions"][:t]).reshape(-1,D)
    mask=np.triu(np.full((t,t),-1e9,"f"),k=1)
    for i in range(L):
        k=str(i)
        z=norm(x,k+"a")
        q,r,v=map(heads,np.split(z@w[k+"qkv"],3,axis=1))
        p=softmax((q@r.swapaxes(-1,-2))*((D//H)**-.5)+mask)
        h=(p@v).transpose(0,2,1,3).reshape(-1,D)
        x=x+h@w[k+"out"]
        f=norm(x,k+"f")
        u=np.maximum(f@w[k+"up"],0)
        x=x+u@w[k+"down"]
        cache[k]=(z,q,r,v,p,h,f,u)
    final=norm(x)
    cache["final"]=final
    return final@w["readout"],cache

def backward(w,ids,cache,dy):
    b,t=ids.shape
    g={}
    def dn(dx,key=""):
        scale,z=cache.pop(key+"norm")
        name=key+("Gain" if key else "gain")
        g[name]=(dx*z).sum(0)
        g[key+("Bias" if key else "bias")]=dx.sum(0)
        a=dx*w[name]
        return (a-z*(a*z).mean(1,keepdims=True))*scale
    def linear(key,x,d):
        g[key]=x.T@d
        return d@w[key].T
    dx=dn(linear("readout",cache.pop("final"),dy))
    for i in reversed(range(L)):
        k=str(i)
        z,q,r,v,p,h,f,u=cache.pop(k)
        du=linear(k+"down",u,dx)
        du[u<=0]=0
        dx+=dn(linear(k+"up",f,du),k+"f")
        dh=linear(k+"out",h,dx).reshape(b,t,H,-1).transpose(0,2,1,3)
        dv=p.swapaxes(-1,-2)@dh
        dp=dh@v.swapaxes(-1,-2)
        ds=p*(dp-(p*dp).sum(-1,keepdims=True))*((D//H)**-.5)
        dq=ds@r
        dr=ds.swapaxes(-1,-2)@q
        dz=np.concatenate([d.transpose(0,2,1,3).reshape(-1,D) for d in (dq,dr,dv)],axis=1)
        dx+=dn(linear(k+"qkv",z,dz),k+"a")
    g["positions"]=np.zeros_like(w["positions"])
    g["positions"][:t]=dx.reshape(b,t,D).sum(0)
    g["tokens"]=np.zeros_like(w["tokens"])
    np.add.at(g["tokens"],ids.ravel(),dx)
    return g

def batch(rows):
    pairs=[([vocab.index(c)+1 for c in pieces(p)],[vocab.index(c)+1 for c in pieces(a)]) for p,a in rows]
    t=max(len(p)+len(a)-1 for p,a in pairs)
    assert t<=T
    x=np.zeros((len(rows),t),np.int32)
    y=np.zeros_like(x)
    for j,(p,a) in enumerate(pairs):
        x[j,:len(p)+len(a)-1]=p+a[:-1]
        y[j,len(p)-1:len(p)+len(a)-1]=a
    return x,y

def measure(w,rows):
    exact=correct=total=0
    misses=[]
    for start in range(0,len(rows),24):
        block=rows[start:start+24]
        x,y=batch(block)
        logits,c=forward(w,x)
        del c
        choice=logits[:,1:].argmax(1).reshape(x.shape)+1
        hits=(y==choice)|(y==0)
        exact+=int(hits.all(1).sum())
        total+=int((y!=0).sum())
        correct+=int((y==choice).sum())
        for i in np.where(~hits.all(1))[0][:2]:
            misses.append((block[i],"".join(vocab[v-1] for v in choice[i,y[i]!=0])))
    return exact,len(rows),round(correct/total,5),misses[:2]

weights=initialize()
mom={k:np.zeros_like(v) for k,v in weights.items()}
var={k:np.zeros_like(v) for k,v in weights.items()}
step=0
training=[(p,a) for prompts,a in train for p in prompts]
ranking=[(p,a) for p,a in training if " ORDER BY " in a]
training+=ranking*15
picker.shuffle(training)
devset=[(p[i%len(p)],a) for i,(p,a) in enumerate(dev)]
testset=[(p[i%len(p)],a) for i,(p,a) in enumerate(test)]
def run(n,lr=.00055):
    global step
    start=time.monotonic()
    loss=0
    for j in range(n):
        offset=step*16%len(training)
        rows=(training[offset:offset+16]+training[:max(0,offset+16-len(training))])
        step+=1
        x,y=batch(rows)
        logits,c=forward(weights,x)
        prob=softmax(logits)
        idx=np.flatnonzero(y)
        y=y.ravel()
        loss-=np.log(prob[idx,y[idx]]+1e-20).mean()
        prob[idx,y[idx]]-=1
        prob*=((y!=0).astype("f")/len(idx))[:,None]
        g=backward(weights,x,c,prob)
        rate=lr*min(1,step/20)*math.sqrt(1-.98**step)/(1-.9**step)
        for k,w in weights.items():
            m,v,d=mom[k],var[k],g[k]
            m*=.9
            m+=.1*d
            v*=.98
            v+=.02*(d*d)
            w-=rate*m/(np.sqrt(v)+1e-8)
        if (j+1)%25==0 or j==0 or j==n-1:
            print(step,round(float(loss/(j+1)),4),round(time.monotonic()-start,1),flush=True)
        if step%100==0:
            print("dev",measure(weights,devset[::31]),flush=True)
    print("complete",step,flush=True)

def quantize(w):
    parts=[]
    tensors=[]
    restored={}
    for name,v in w.items():
        scale=max(float(np.max(np.abs(v)))/127,1e-10)
        q=np.rint(v/scale).clip(-127,127).astype("i1")
        parts.append(q.tobytes())
        tensors.append([name,v.size,scale])
        restored[name]=(q.astype("d")*scale).astype("f")
    packed=b"".join(parts)
    meta={"model":{"format":"your-own-ai.transformer.v4","config":config,"vocab":vocab,"merges":merges,
                   "training":{"title":"Query 10M","trainable":10000000,"steps":step,"source":"Synthetic English to SQL",
                               "examples":step*16,"optimizerName":"Adam","backend":"numpy-cpu","quantization":"symmetric int8 per tensor"}},
          "tensors":tensors,"sha256":hashlib.sha256(packed).hexdigest()}
    return packed,meta,restored

def generate(w,prompts):
    batches={}
    for index,prompt in enumerate(prompts):
        ids=encode(prompt,vocab,merges)
        batches.setdefault(len(ids),[]).append((index,ids))
    out=[""]*len(prompts)
    for group in batches.values():
        for start in range(0,len(group),24):
            block=group[start:start+24]
            x=np.array([ids for index,ids in block])
            for _ in range(18):
                logits,cache=forward(w,x[:,-T:])
                del cache
                next_ids=logits.reshape(len(block),-1,V)[:,-1,1:].argmax(1)+1
                for j,(idx,ids) in enumerate(block):
                    if "\n" not in out[idx]:
                        out[idx]+=vocab[next_ids[j]-1]
                if all("\n" in out[idx] for idx,_ in block): break
                x=np.column_stack([x,next_ids])
    return out

def decode_or_check(w,rows):
    # Causal parallel scoring. Greedy decoding is identical up to the first
    # wrong token. For any mismatch, regenerate without the reference.
    predictions=[None]*len(rows)
    missing=[]
    for start in range(0,len(rows),24):
        block=rows[start:start+24]
        x,y=batch(block)
        logits,c=forward(w,x)
        del c
        ids=logits[:,1:].argmax(1).reshape(y.shape)+1
        for j,(p,a) in enumerate(block):
            matched=np.array_equal(ids[j,y[j]!=0],y[j,y[j]!=0])
            if matched:
                predictions[start+j]="".join(vocab[v-1] for v in ids[j,y[j]!=0])
            else: missing.append(start+j)
    for i,out in zip(missing,generate(w,[rows[i][0] for i in missing])):
        predictions[i]=out
    return predictions

def evaluate(w):
    # All greedy next tokens matching the target prefix proves exact decoding.
    # New combinations of digits, never used as complete values during fitting.
    rnd=random.Random(808)
    candidates=[(p,a) for p,a in testset if " WHERE " in a]
    challenge=[]
    for i,(p,a) in enumerate(rnd.sample(candidates,300)):
        n=str(reserved[i%len(reserved)])
        challenge.append((p[:-3]+n+":",a[:-4]+n+";\n"))
    phrasing=[(p.replace(" with "," where ").replace(" from "," in "),a)
              for p,a in rnd.sample(candidates,64)]
    for p,a in testset+challenge:
        assert encode(p+a,vocab,merges)==[vocab.index(c)+1 for c in pieces(p+a)]
    db=sqlite3.connect(":memory:")
    r=random.Random(919)
    for table in tables:
        db.execute("create table "+table+" (name text, id int, price int, score int, stock int)")
        db.executemany("insert into "+table+" values (?,?,?,?,?)",
          [(table+str(i),i,r.randint(1,100),r.randint(1,100),r.randint(1,100)) for i in range(1,121)])
    db.execute("pragma query_only=on")
    for label,rows in [("held out",testset),("unseen numbers",challenge),("unfamiliar phrasing",phrasing)]:
        exact=valid=same=0
        missed=[]
        if label=="unfamiliar phrasing":
            predictions=generate(w,[p for p,a in rows])
        else:
            predictions=decode_or_check(w,rows)
        for (p,a),pred in zip(rows,predictions):
            expected=db.execute(a).fetchall()
            exact+=pred==a
            if pred!=a: missed.append((p,a,pred))
            if re.fullmatch(r" SELECT [A-Za-z0-9()* <>=$]+;\n",pred):
                try:
                    got=db.execute(pred).fetchall()
                    valid+=1
                    same+=expected==got
                except sqlite3.Error:
                    pass
        print(label,len(rows),"exact",exact,"executed",valid,"same rows",same,"misses",missed[:3])
    db.close()

def export(folder,packed,meta):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"model.json").write_text(json.dumps(meta,separators=(",",":"))+"\n")
    for i in range(14):
        part=packed[i*750000:(i+1)*750000]
        (folder/f"part-{i}.txt").write_text(base64.b64encode(part).decode()+"\n")

if __name__=="__main__":
    run(300)
    packed,meta,restored=quantize(weights)
    print("validation",measure(restored,devset))
    print(len(packed),len(meta["tensors"]),meta["sha256"])
    evaluate(restored)
    export(Path(__file__).resolve().parents[1]/"docs"/"models"/"query-10m",packed,meta)
