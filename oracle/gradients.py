"""Generate deterministic vector-Jacobian products with PyTorch autograd."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import onnx
from onnx import helper as h, numpy_helper as nh

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
EXTRA_UNARY={"Acos":torch.acos,"Acosh":torch.acosh,"Asin":torch.asin,"Asinh":torch.asinh,"Atan":torch.atan,
             "Atanh":torch.atanh,"Cosh":torch.cosh,"Sinh":torch.sinh,"Tan":torch.tan,"Ceil":torch.ceil,
             "Floor":torch.floor,"Round":torch.round,"Sign":torch.sign,"Softsign":F.softsign,"Elu":F.elu,
             "LeakyRelu":F.leaky_relu,"HardSigmoid":lambda x:torch.clamp(.2*x+.5,0,1),
             "HardSwish":F.hardswish,"ThresholdedRelu":lambda x:F.threshold(x,1.,0.),"Selu":F.selu}
def fixture(kind,seed):
    rng=np.random.default_rng(seed)
    root=ROOT/"data/gradients"/f"{kind}-{seed:02}"
    root.mkdir(parents=True,exist_ok=True)
    tensors={};nodes=[];consts=[]
    def arg(name,shape,low=.25,high=1.75):
        t=torch.tensor(rng.uniform(low,high,size=shape).astype("float32"),requires_grad=True)
        tensors[name]=t
        return t
    def node(op,ins,out="z",**attrs):
        nodes.append(h.make_node(op,ins,[out],**attrs))
    def const(name,x):
        consts.append(nh.from_array(np.array(x),name))
    rows,cols=rng.integers(2,7,size=2).tolist()
    if kind=="conv":
        x=arg("x",(2,4,7));w=arg("w",(6,2,3));b=arg("b",(6,))
        y=F.conv1d(x,w,b,padding=2,dilation=2,groups=2,stride=2)
        node("Conv",["x","w","b"],pads=[2,2],dilations=[2],strides=[2],group=2)
    elif kind=="attention":
        q=arg("q",(2,rows,3));k=arg("k",(2,cols,3));v=arg("v",(2,cols,4))
        y=torch.softmax(q@k.transpose(-1,-2),dim=-1)@v
        node("Transpose",["k"],"kt",perm=[0,2,1]);node("MatMul",["q","kt"],"scores")
        node("Softmax",["scores"],"prob",axis=-1);node("MatMul",["prob","v"])
    elif kind=="matmul":
        dims=[((cols,),(cols,)),((2,rows,cols),(cols,3)),((cols,),(2,cols,3)),((rows,cols),(cols,))][seed%4]
        a=arg("a",dims[0]);b=arg("b",dims[1]);y=a@b;node("MatMul",["a","b"])
    elif kind=="layer":
        x=arg("x",(2,rows,cols));w=arg("w",(cols,));b=arg("b",(cols,))
        y=F.layer_norm(x,(cols,),w,b,1e-5);node("LayerNormalization",["x","w","b"],axis=-1,epsilon=1e-5)
    elif kind=="shared":
        x=arg("x",(rows,cols));b=arg("b",(1,cols));y=x*x+x*b
        node("Mul",["x","x"],"square");node("Mul",["x","b"],"cross");node("Add",["square","cross"])
    elif kind in ("Add","Sub","Mul","Div","Pow"):
        a=arg("a",(rows,cols));b=arg("b",(cols,) if seed%2 else (rows,1))
        y={"Add":torch.add,"Sub":torch.sub,"Mul":torch.mul,"Div":torch.div,"Pow":torch.pow}[kind](a,b)
        node(kind,["a","b"])
    elif kind in ("ReduceMean","ReduceSum","ReduceSumSquare"):
        x=arg("x",(2,rows,cols));keep=bool(seed%2)
        y=(x.square() if kind=="ReduceSumSquare" else x)
        y=y.mean(dim=(0,2),keepdim=keep) if kind=="ReduceMean" else y.sum(dim=(0,2),keepdim=keep)
        if kind=="ReduceSum":
            const("axes",np.array([0,2],np.int64));node(kind,["x","axes"],keepdims=int(keep))
        else:node(kind,["x"],axes=[0,2],keepdims=int(keep))
    elif kind=="Gemm":
        ta,tb=seed%2,seed//2%2
        a=arg("a",(cols,rows) if ta else (rows,cols));b=arg("b",(3,cols) if tb else (cols,3));c=arg("c",(3,))
        y=.75*((a.T if ta else a)@(b.T if tb else b))-.5*c
        node(kind,["a","b","c"],alpha=.75,beta=-.5,transA=ta,transB=tb)
    elif kind in ("Sum","Mean","Where","Concat"):
        a=arg("a",(rows,cols));b=arg("b",(rows,cols) if kind=="Concat" else (cols,))
        if kind=="Where":
            mask=rng.normal(size=(rows,cols))>0;const("mask",mask)
            y=torch.where(torch.from_numpy(mask),a,b);node(kind,["mask","a","b"])
        elif kind=="Concat":y=torch.cat([a,b],dim=1);node(kind,["a","b"],axis=1)
        else:y=(a+b)/(2 if kind=="Mean" else 1);node(kind,["a","b"])
    elif kind=="Tile":
        x=arg("x",(rows,cols));y=x.repeat(2,3);const("reps",np.array([2,3],np.int64));node(kind,["x","reps"])
    elif kind.startswith("Reduce"):
        x=arg("x",(rows,cols),-.5,1.5) if kind!="ReduceLogSum" else arg("x",(rows,cols))
        keep=bool(seed%2)
        if kind=="ReduceProd" and seed%3:
            with torch.no_grad():
                x[0,0]=0
                if seed%3==2:x[0,1]=0
        fn={"ReduceProd":torch.prod,"ReduceMax":torch.amax,"ReduceMin":torch.amin,
            "ReduceL1":lambda x,**kw:torch.sum(x.abs(),**kw),
            "ReduceL2":lambda x,**kw:torch.linalg.vector_norm(x,dim=kw["dim"],keepdim=kw["keepdim"]),
            "ReduceLogSum":lambda x,**kw:torch.log(torch.sum(x,**kw)),"ReduceLogSumExp":torch.logsumexp}[kind]
        y=fn(x,dim=1,keepdim=keep);node(kind,["x"],axes=[1],keepdims=int(keep))
    elif kind in EXTRA_UNARY:
        low,high=(-.85,.85) if kind in ("Asin","Acos","Atanh","Tan") else (1.1,3.) if kind=="Acosh" else (-4.,4.)
        x=arg("x",(rows,cols),low,high);y=EXTRA_UNARY[kind](x);node(kind,["x"])
    elif kind=="Reshape":
        x=arg("x",(2,rows,cols));y=x.reshape(cols,-1)
        const("dims",np.array([cols,-1],np.int64));node("Reshape",["x","dims"])
    else:
        x=arg("x",(rows,cols))
        if kind in ("Softmax","LogSoftmax"):
            y=(torch.softmax if kind=="Softmax" else torch.log_softmax)(x,dim=-1);node(kind,["x"],axis=-1)
        else:
            fn={"Sin":torch.sin,"Cos":torch.cos,"Tanh":torch.tanh,"Sigmoid":torch.sigmoid,"Relu":torch.relu,
                "Softplus":F.softplus,"Exp":torch.exp,"Log":torch.log,"Sqrt":torch.sqrt,"Erf":torch.erf,
                "Abs":torch.abs,"Neg":torch.neg,"Reciprocal":torch.reciprocal}[kind]
            y=fn(x);node(kind,["x"])
    probe=torch.tensor(rng.normal(size=tuple(y.shape)).astype("float32"))
    const("probe",probe.numpy());node("Mul",["z","probe"],"y")
    (y*probe).sum().backward()
    def value(name,shape):return h.make_tensor_value_info(name,onnx.TensorProto.FLOAT,list(shape))
    graph=h.make_graph(nodes,kind,[value(k,t.shape) for k,t in tensors.items()],[value("y",y.shape)],consts)
    m=h.make_model(graph,opset_imports=[h.make_opsetid("",17)])
    onnx.checker.check_model(m);onnx.save(m,root/"model.onnx")
    for i,t in enumerate(tensors.values()):
        for label,v in (("input",t.detach()),("gradient",t.grad)):
            (root/f"{label}_{i}.pb").write_bytes(nh.from_array(v.numpy()).SerializeToString())

if __name__=="__main__":
    kinds="conv attention matmul layer shared Add Sub Mul Div Pow ReduceMean ReduceSum ReduceSumSquare Reshape Softmax LogSoftmax Sin Cos Tanh Sigmoid Relu Softplus Exp Log Sqrt Erf Abs Neg Reciprocal".split()
    kinds+=list(EXTRA_UNARY)+"Gemm Sum Mean Where Concat Tile ReduceProd ReduceMax ReduceMin ReduceL1 ReduceL2 ReduceLogSum ReduceLogSumExp".split()
    for kind in kinds:
        for seed in range(10):fixture(kind,seed)
    print(f"Wrote {len(kinds)*10} PyTorch gradient cases")
