// Replay of Jeanny's trick-1 decision (see SEARCH_NOISE.md) with the PHONE engine.
// Usage: node tools/phone_replay.js <folder with engine.js, qnet.json, belief.json> <lilyCall 0|2> <duCall 0|1> <worlds> <runs>
// e.g.   node tools/phone_replay.js phone 2 1 30 60
const path=require('path'),fs=require('fs');const dir=process.argv[2];const E=require(path.join(dir,'engine.js'));
function load(f){const j=JSON.parse(fs.readFileSync(path.join(dir,f)));const b=Buffer.from(j.fp16_base64,'base64');return new E.MLP(b.buffer.slice(b.byteOffset,b.byteOffset+b.length),j.dims);}
E.NETS.q=load('qnet.json');E.NETS.belief=load('belief.json');
const S={C:0,S:1,H:2,D:3},R={'9':0,'10':1,J:2,Q:3,K:4,A:5};const pc=s=>S[s.slice(-1)]*6+R[s.slice(0,-1)];
const H=['AS QS 10H 9S 9C JH','KD 9D QC KS 10C JC','JD KH 9H 10S KC AC','JS AD AH QH QD 10D'].map(h=>h.split(' ').map(pc));
const [lc,du,n,runs]=process.argv.slice(3).map(Number);
const d=new E.Deal(2,Math.random);d.full_hands=H.map(h=>h.slice());d.hands=H.map(h=>h.slice(0,3));d.match_scores=[9,6];d.step(27);
for(const c of ['JS','AS','KD']){if(d.phase==='call')d.step(28+(d.current===3?lc:d.current===0?du:0));d.step(pc(c));}
const info=d.info(2);let jd=0;for(let i=0;i<runs;i++){if(new E.SearchBot(n,1e9).act(info)===pc('JD'))jd++;}
console.log(`phone engine lily=${lc} du=${du} worlds=${n}: J♦ ${jd}/${runs}`);
