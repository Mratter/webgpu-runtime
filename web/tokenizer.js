// GPT-2's reversible byte alphabet is shared by the Whisper vocabulary.
export class Tokenizer {
    constructor(json) {
        this.vocab = json.model.vocab;
        this.tokens = new Map(Object.entries(this.vocab).map(([s,i])=>[i,s]));
        this.ranks = new Map(json.model.merges.map((m,i)=>[Array.isArray(m)?m.join(' '):m,i]));
        this.bytes = [];
        this.reverse = new Map();
        let extra=256;
        for(let b=0;b<256;b++){
            const visible=(b>=33 && b<=126)||(b>=161 && b<=172)||b>=174;
            const letter=String.fromCodePoint(visible?b:extra++);
            this.bytes[b]=letter;
            this.reverse.set(letter,b);
        }
    }
    encode(text) {
        const ids=[], encoder=new TextEncoder();
        for (const [piece] of text.matchAll(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu)){
            let parts=Array.from(encoder.encode(piece),b=>this.bytes[b]);
            while(parts.length>1){
                let best=Infinity, left, right;
                for(let i=0;i+1<parts.length;i++){
                    const rank=this.ranks.get(parts[i]+' '+parts[i+1]);
                    if(rank<best){best=rank;left=parts[i];right=parts[i+1];}
                }
                if(best===Infinity) break;
                const merged=[];
                for(let i=0;i<parts.length;i++){
                    if(parts[i]===left && parts[i+1]===right){merged.push(left+right);i++;}
                    else merged.push(parts[i]);
                }
                parts=merged;
            }
            ids.push(...parts.map(s=>this.vocab[s]));
        }
        return ids;
    }
    decode(ids) {
        const bytes=[];
        for(const id of ids) {
            const token=this.tokens.get(id);
            if(token!==undefined) for(const c of token) bytes.push(this.reverse.get(c));
        }
        return new TextDecoder().decode(Uint8Array.from(bytes));
    }
}
