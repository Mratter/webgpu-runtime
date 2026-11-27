import init,{BrowserRuntime,BrowserModel,BrowserTrainer,float_tensor,integer_tensor,next_token,preview} from './pkg/tensor_runtime.js';
import {Tokenizer} from './tokenizer.js';
import {audioSamples,logMel} from './audio.js';

let runtime;
const byId=id=>document.getElementById(id);
const cache=new Map();
async function request(path,format){
    const res=await fetch(path);
    if(!res.ok)throw Error(path+' returned '+res.status+'. Run scripts/fetch_models.py and scripts/build_web.ps1.');
    return format==='json'?res.json():new Uint8Array(await res.arrayBuffer());
}
async function model(path,output){
    if(!cache.has(path))cache.set(path,new BrowserModel(await request('models/'+path),output));
    return cache.get(path);
}
async function tokenizer(name){
    if(!cache.has(name))cache.set(name,new Tokenizer(await request('models/'+name+'/tokenizer.json','json')));
    return cache.get(name);
}
function wire(buttonId,statusId,run){
    const button=byId(buttonId),status=byId(statusId);
    button.onclick=async()=>{
        const buttons=[...document.querySelectorAll('button')];buttons.forEach(b=>b.disabled=true);
        status.textContent='Loading';
        try{
            await init();runtime??=await BrowserRuntime.open();
            await run(status);
            status.textContent='Completed on '+runtime.adapter;
        }catch(e){status.textContent='Failed: '+(e.message??e);}
        finally{buttons.forEach(b=>b.disabled=false);}
    };
}
wire('run','status',async()=>{
    const [m,...inputs]=await Promise.all(['model.onnx','input_0.pb','input_1.pb'].map(p=>request('fixtures/'+p)));
    const [output]=await runtime.run(m,inputs);
    byId('values').textContent=preview(output);
});
wire('generate','text-status',async status=>{
    const tok=await tokenizer('gpt2');
    const ids=tok.encode(byId('prompt').value);
    if(!ids.length || ids.length>1008)throw Error('Enter a prompt between 1 and 1,008 tokens.');
    const graph=await model('gpt2/model.onnx','logits');
    const empty=float_tensor([1,12,0,64],[]);
    const count=Number(byId('count').value);
    if(!Number.isInteger(count)||count<1||count>16)throw Error('Choose 1 to 16 new tokens.');
    byId('generated').textContent=tok.decode(ids);
    for(let step=0;step<count;step++){
        status.textContent='Generating token '+(step+1);
        const inputs=graph.inputs.map(name=>{
            if(name==='input_ids')return integer_tensor([1,ids.length],ids);
            if(name==='attention_mask')return integer_tensor([1,ids.length],ids.map(()=>1));
            if(name==='position_ids')return integer_tensor([1,ids.length],ids.map((_,i)=>i));
            if(name.startsWith('past_key_values'))return empty;
            throw Error('Unknown GPT-2 input '+name);
        });
        const token=next_token(await graph.predict(runtime,inputs),50257);
        if(token===50256)break;
        ids.push(token);byId('generated').textContent=tok.decode(ids);
    }
});
wire('transcribe','audio-status',async status=>{
    const file=byId('clip').files[0] ?? new Blob([await request('models/whisper-tiny/jfk.flac')]);
    const cfg=await request('models/whisper-tiny/preprocessor_config.json','json');
    const features=logMel(await audioSamples(file,cfg),cfg);
    status.textContent='Encoding audio';
    const encoder=await model('whisper-tiny/encoder_model.onnx','last_hidden_state');
    const hidden=await encoder.predict(runtime,[float_tensor([1,cfg.feature_size,cfg.nb_max_frames],features)]);
    const decoder=await model('whisper-tiny/decoder_model.onnx','logits');
    const tok=await tokenizer('whisper-tiny');
    const ids=[50258,50259,50359,50363];
    byId('transcript').textContent='';
    for(let step=0;step<96;step++){
        status.textContent='Decoding word pieces ('+(step+1)+')';
        const token=next_token(await decoder.predict(runtime,[integer_tensor([1,ids.length],ids),hidden]),50258);
        if(token===50257)break;
        ids.push(token);byId('transcript').textContent=tok.decode(ids.slice(4));
    }
});

wire('train','train-status',async status=>{
    const cfg=await request('tinylm/train.json','json');
    const batch=step=>Promise.all(cfg.input_names.map((_,i)=>request('tinylm/batch'+step+'/input_'+i+'.pb')));
    const first=await batch(0), bytes=await request('tinylm/model.onnx');
    status.textContent='Preparing gradients';
    const trainer=await BrowserTrainer.open(runtime,bytes,cfg.parameters,first,cfg.lr);
    const losses=[],table=byId('loss-table'),canvas=byId('loss-chart'),ctx=canvas.getContext('2d');
    table.tBodies[0].replaceChildren();table.hidden=false;canvas.hidden=false;
    try {
        const steps=byId('duration').value==='all'?cfg.steps:Math.min(3,cfg.steps);
        const reference=cfg.losses.slice(0,steps);
        for(let step=0;step<steps;step++){
            status.textContent='Training step '+(step+1)+' of '+steps;
            const loss=await trainer.step(runtime,step===0?first:await batch(step));losses.push(loss);
            const row=table.tBodies[0].insertRow();
            for(const val of [step+1,loss,cfg.losses[step]])row.insertCell().textContent=String(val);
            const lo=Math.min(...losses,...reference)-.01,hi=Math.max(...losses,...reference)+.01;
            ctx.clearRect(0,0,canvas.width,canvas.height);
            for(const [curve,color] of [[reference,'#929caa'],[losses,'#126877']]){
                ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=3;
                curve.forEach((v,i)=>{const x=8+i*624/Math.max(1,steps-1),y=8+(hi-v)*164/(hi-lo);
                    if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});
                ctx.stroke();
            }
            await new Promise(requestAnimationFrame);
        }
    } finally{trainer.free();}
});
