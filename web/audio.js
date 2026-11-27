export async function audioSamples(file, config) {
    const ctx=new AudioContext({sampleRate:config.sampling_rate});
    try {
        const buffer=await ctx.decodeAudioData(await file.arrayBuffer());
        const mono=new Float32Array(Math.min(buffer.length,config.n_samples));
        for(let c=0;c<buffer.numberOfChannels;c++){
            const x=buffer.getChannelData(c);
            for(let i=0;i<mono.length;i++) mono[i]+=x[i]/buffer.numberOfChannels;
        }
        return mono;
    } finally {await ctx.close();}
}

export function logMel(pcm,cfg) {
    const n=cfg.n_fft, bins=n/2+1, frames=cfg.nb_max_frames;
    const real=new Float32Array(n*bins), imag=new Float32Array(n*bins);
    for(let k=0;k<bins;k++) for(let j=0;j<n;j++){
        const hann=0.5-0.5*Math.cos(2*Math.PI*j/n), angle=2*Math.PI*j*k/n;
        real[k*n+j]=hann*Math.cos(angle);imag[k*n+j]=hann*Math.sin(angle);
    }
    const filters=cfg.mel_filters.map(row=>row.flatMap((w,i)=>w?[[i,w]]:[]));
    const out=new Float32Array(filters.length*frames).fill(-10);
    const window=new Float32Array(n), power=new Float32Array(bins);
    let peak=-10;
    for(let f=0;f<frames;f++){
        if(f*cfg.hop_length-n/2>=pcm.length) break;
        for(let j=0;j<n;j++){
            let t=Math.abs(f*cfg.hop_length+j-n/2);
            if(t>=cfg.n_samples)t=2*cfg.n_samples-2-t;
            window[j]=pcm[t]??0;
        }
        for(let k=0;k<bins;k++){
            let a=0,b=0;const offset=k*n;
            for(let j=0;j<n;j++){a+=window[j]*real[offset+j];b+=window[j]*imag[offset+j];}
            power[k]=a*a+b*b;
        }
        for(let m=0;m<filters.length;m++){
            let sum=0;for(const [k,w] of filters[m])sum+=w*power[k];
            const x=Math.log10(Math.max(sum,1e-10));out[m*frames+f]=x;peak=Math.max(peak,x);
        }
    }
    for(let i=0;i<out.length;i++)out[i]=(Math.max(out[i],peak-8)+4)/4;
    return out;
}
