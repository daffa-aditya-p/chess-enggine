/* The neural inference bridge is intentionally JS; chess and MCTS run in engine.wasm. */
const CDN='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const cache=new Map(),CACHE_LIMIT=4096;
const batchPerf=new Map();let lastInferMs=0;
let e,session,provider='—',runtimeBase,ready=false,busy=false,stop=false,queue=Promise.resolve();
let nnueBins={v1:null,v2:null},loadedNnueVer=null;
const sq=s=>s.charCodeAt(0)-97+(+s[1]-1)*8;
const square=n=>'abcdefgh'[n&7]+(1+(n>>3));
const pack=s=>sq(s.slice(0,2))|(sq(s.slice(2,4))<<6)|(' nbrq'.indexOf(s[4]||' ')<<12);
const unpack=m=>square(m&63)+square((m>>6)&63)+(' nbrq'[(m>>12)&7]||' ').trim();
const ints=(p,n)=>new Int32Array(e.memory.buffer,p,n),floats=(p,n)=>new Float32Array(e.memory.buffer,p,n),bytes=()=>new Uint8Array(e.memory.buffer);
const send=(type,obj={})=>postMessage({type,...obj});
function setFen(s){if(typeof s!=='string'||s.length>=255)throw Error('FEN terlalu panjang');let p=e.fen_ptr();bytes().fill(0,p,p+256);bytes().set(new TextEncoder().encode(s),p);if(!e.set_fen())throw Error('FEN tidak valid');}
function fen(){const n=e.get_fen();return new TextDecoder().decode(bytes().subarray(e.fen_ptr(),e.fen_ptr()+n));}
function legal(){const n=e.legal_moves();return Array.from(ints(e.moves_ptr(),n),unpack);}
function move(s){if(!/^[a-h][1-8][a-h][1-8][nbrq]?$/.test(s)||!e.make_move(pack(s)))throw Error('Langkah ilegal: '+s);}
function state(){send('state',{fen:fen(),legal:legal(),status:e.status()});}
async function loadRuntime(prefer){let local=new URL('./vendor/',self.location.href).href;try{let r=await fetch(local+'ort.wasm.min.js');if(!r.ok||!(r.headers.get('content-type')||'').match(/javascript|octet-stream/))throw Error();runtimeBase=local;}catch{runtimeBase=CDN;}
 const gpu=prefer!=='wasm'&&!!self.navigator.gpu;try{importScripts(runtimeBase+(gpu?'ort.webgpu.min.js':'ort.wasm.min.js'));}catch(err){if(!gpu)throw err;importScripts(runtimeBase+'ort.min.js');}
 ort.env.wasm.wasmPaths=runtimeBase;ort.env.wasm.numThreads=self.crossOriginIsolated?Math.max(1,Math.min(4,Math.floor((navigator.hardwareConcurrency||2)/2))):1;ort.env.wasm.proxy=false;
 const model=new URL('./pawn.onnx',self.location.href).href;const opts={graphOptimizationLevel:'all'};
 if(gpu){try{session=await ort.InferenceSession.create(model,{...opts,executionProviders:['webgpu','wasm']});provider='WebGPU + WASM fallback';await probe();return;}catch(err){send('notice',{message:'WebGPU tidak cocok: beralih ke WASM. '+err.message});if(session){await session.release().catch(()=>{});session=null;}}}
 session=await ort.InferenceSession.create(model,{...opts,executionProviders:['wasm']});provider='WASM SIMD · '+ort.env.wasm.numThreads+' thread';await probe();}
async function probe(){if(!session.inputNames.includes('planes')||!session.outputNames.includes('policy_logits')||!session.outputNames.includes('scalar_bin_logits'))throw Error('I/O model tidak sesuai spesifikasi');e.encode_game();for(const b of [1,2]){let x=new Float32Array(b*1280);for(let i=0;i<b;i++)x.set(floats(e.input_ptr(),1280),i*1280);let out=await session.run({planes:new ort.Tensor('float32',x,[b,20,8,8])},['policy_logits','scalar_bin_logits']);try{checkOut(out,b);}finally{for(const t of Object.values(out))t.dispose?.();}}}
function checkOut(out,b){const p=out.policy_logits,v=out.scalar_bin_logits;if(p.dims[0]!==b||p.dims[1]!==1858||v.dims[0]!==b||v.dims[1]!==64||p.data.length!==b*1858||v.data.length!==b*64)throw Error('Shape output salah');if(!p.data.every(Number.isFinite)||!v.data.every(Number.isFinite))throw Error('Output model NaN/Infinity');}
function ensureNnue(preferVer='v2'){
  if(!e||typeof e.nnue_ptr!=='function')return null;
  const target=nnueBins[preferVer]?preferVer:(nnueBins.v2?'v2':(nnueBins.v1?'v1':null));
  if(!target)return null;
  if(loadedNnueVer===target&&e.nnue_ready()===1)return target;
  const nb=nnueBins[target];
  if(nb.byteLength>e.nnue_max_bytes())return null;
  bytes().set(nb,e.nnue_ptr());
  const ok=e.nnue_load(nb.byteLength)===1;
  if(ok){
    loadedNnueVer=target;
    if(typeof e.knight_tt_clear==='function')e.knight_tt_clear();
    return target;
  }
  return null;
}
async function fetchNnueBin(url){
  try{
    const r=await fetch(url,{cache:'no-cache'});
    if(!r||!r.ok)return null;
    const nb=new Uint8Array(await r.arrayBuffer());
    return nb.byteLength>64&&nb.byteLength<=e.nnue_max_bytes()?nb:null;
  }catch{return null;}
}
async function init(prefer){
  send('notice',{message:'Memuat engine WASM & Knight-NNUE (v1 & v2)…'});
  const [w,m]=await Promise.all([fetch('./engine.wasm'),fetch('./move_map.json')]);
  if(!w.ok||!m.ok)throw Error('File engine atau move map tidak ditemukan');
  e=(await WebAssembly.instantiate(await w.arrayBuffer(),{})).instance.exports;
  const map=(await m.json()).idx_to_move;
  if(map.length!==1858||new Set(map).size!==1858)throw Error('Move map tidak valid');
  const a=ints(e.map_ptr(),32768);a.fill(-1);map.forEach((s,i)=>{a[pack(s)]=i;});
  nnueBins={v1:null,v2:null};loadedNnueVer=null;
  if(typeof e.nnue_ptr==='function'){
    const [b1,b2]=await Promise.all([fetchNnueBin('./knight-nnue-v1.bin'),fetchNnueBin('./knight-nnue-v2.bin')]);
    nnueBins.v1=b1;
    nnueBins.v2=b2||await fetchNnueBin('./knight-nnue.bin');
    ensureNnue('v2');
  }
  e.new_game();
  send('notice',{message:'Memuat model ONNX (~19 MB)…'});
  await loadRuntime(prefer);
  const nnVers={v1:!!nnueBins.v1,v2:!!nnueBins.v2};
  const nnueOk=nnVers.v1||nnVers.v2;
  const tag=nnVers.v1&&nnVers.v2?'Knight-NNUE v1+v2':nnVers.v2?'Knight-NNUE v2':nnVers.v1?'Knight-NNUE v1':'';
  if(tag)provider+=' · '+tag;
  ready=true;
  send('ready',{provider,nnue:nnueOk,nnueVersions:nnVers});
  state();
}
// Exact feature key (no history-blind transposition sharing). Cache only sparse legal probabilities.
function featureKey(x,off){let key=[];for(let plane=0;plane<17;plane++){if(plane>=12&&plane<=15){key.push(x[off+plane*64]);continue;}for(let half=0;half<2;half++){let mask=0;for(let j=0;j<32;j++)if(x[off+plane*64+half*32+j])mask|=1<<j;key.push(mask);}}for(let plane=17;plane<20;plane++)key.push(x[off+plane*64]);return key.join(',');}
async function evaluate(b){lastInferMs=0;const x=floats(e.input_ptr(),b*1280).slice(),pr=floats(e.policy_ptr(),b*1858),val=floats(e.value_ptr(),b),ids=ints(e.legal_indices_ptr(),b*257);pr.fill(0);const missing=[],keys=[];for(let s=0;s<b;s++){const key=featureKey(x,s*1280);keys[s]=key;const hit=cache.get(key);const n=ids[s*257];if(hit&&hit.moves.length===n&&hit.moves.every((id,j)=>id===ids[s*257+j+1])){for(let j=0;j<n;j++)pr[s*1858+hit.moves[j]]=hit.probs[j];val[s]=hit.value;cache.delete(key);cache.set(key,hit);}else missing.push(s);}
 if(missing.length){const input=new Float32Array(missing.length*1280);missing.forEach((s,k)=>input.set(x.subarray(s*1280,(s+1)*1280),k*1280));const t=performance.now();let out=await session.run({planes:new ort.Tensor('float32',input,[missing.length,20,8,8])},['policy_logits','scalar_bin_logits']);lastInferMs=performance.now()-t;try{checkOut(out,missing.length);const p=out.policy_logits.data,v=out.scalar_bin_logits.data;for(let k=0;k<missing.length;k++){const s=missing[k],n=ids[s*257];let max=-Infinity,sum=0;const moves=Int32Array.from(ids.subarray(s*257+1,s*257+1+n)),probs=new Float32Array(n);for(const id of moves){if(id<0||id>=1858)throw Error('Legal move tidak ada di map');max=Math.max(max,p[k*1858+id]);}for(let j=0;j<n;j++){const z=Math.exp(p[k*1858+moves[j]]-max);probs[j]=z;sum+=z;}for(let j=0;j<n;j++)pr[s*1858+moves[j]]=probs[j]/=sum;let mx=-Infinity,tot=0,exp=0;for(let j=0;j<64;j++)mx=Math.max(mx,v[k*64+j]);for(let j=0;j<64;j++){const z=Math.exp(v[k*64+j]-mx);tot+=z;exp+=z*j/63;}val[s]=2*exp/tot-1;cache.set(keys[s],{moves,probs,value:val[s]});if(cache.size>CACHE_LIMIT)cache.delete(cache.keys().next().value);}}finally{for(const t of Object.values(out))t.dispose?.();}}
 if(e.commit()!==0)throw Error('WASM menolak output inferensi');return missing.length;}
function report(start,batches,final=false){let n=e.root_stats(),a=ints(e.stats_ptr(),n*4),f=floats(e.floats_ptr(),n*3),rows=[];for(let j=0;j<n;j++)rows.push({move:unpack(a[j*4]),visits:a[j*4+1],solved:a[j*4+2],blocked:!!a[j*4+3],prior:f[j*3],score:(f[j*3+1]+1)/2});rows.sort((a,b)=>Number(a.blocked)-Number(b.blocked)||(b.solved===-1)-(a.solved===-1)||b.visits-a.visits||b.prior-a.prior);const best=final?e.audited_best():e.best_move();const depth=e.audit_depth(),verified=depth>=0,ar=ints(e.audit_ptr(),e.audit_rows()*3),auditMap=new Map();if(verified)for(let i=0;i<ar.length;i+=3)auditMap.set(unpack(ar[i]),ar[i+1]);for(const row of rows)row.tactical=verified?auditMap.get(row.move):null;const original=final&&e.audit_original()?unpack(e.audit_original()):null;if(final&&best){const chosen=unpack(best);const i=rows.findIndex(r=>r.move===chosen);if(i>0)rows.unshift(rows.splice(i,1)[0]);}const ms=performance.now()-start,sims=e.simulations_count();return {guard:{depth,verified,nodes:e.audit_nodes(),original,changed:!!(original&&best&&original!==unpack(best)),gap:e.audit_gap(),rejected:e.audit_rejected(),final},rows:rows.slice(0,8),sims,evals:e.eval_count(),nodes:e.node_count(),depth:Math.max(0,e.depth_count()-1),ms,nps:Math.round(sims*1000/Math.max(1,ms)),batches,score:e.forced_distance()?1:n?(f[2]+1)/2:.5,mate:e.forced_distance(),best:best?unpack(best):null};}
// Learn actual on-device latency during search, not a synthetic warm-up benchmark.
function chooseBatch(remaining,cap,auto){const choices=[1,4,8,16].filter(n=>n<=cap);if(!auto)return cap;const known=choices.filter(n=>batchPerf.has(n)&&batchPerf.get(n)<remaining*.92);const unknown=choices.filter(n=>!batchPerf.has(n));if(unknown.length&&remaining>Math.max(150,(batchPerf.get(1)||40)*unknown[0]*1.2))return unknown[0];return known.sort((a,b)=>b/batchPerf.get(b)-a/batchPerf.get(a))[0]||1;}
async function verifyRoot(deadline){for(let level=0;level<=3&&!stop;level++){if(level>0&&performance.now()>=deadline)break;const budget=[800,2400,7000,12000][level];let result=1;while(result===1&&!stop&&performance.now()<deadline){result=e.audit_step(level,budget);if(performance.now()>=deadline)break;}if(result!==0)break;await new Promise(r=>setTimeout(r,0));}}
async function search(opts={}){if(e.status())return {best:null};if(opts.hybrid!==false)ensureNnue('v2');busy=true;stop=false;const nodes=Math.max(1,Math.min(10000,Number(opts.nodes)||512)),ms=Math.max(100,Math.min(300000,Number(opts.ms)||10000)),auto=opts.batch==='auto'||Number(opts.batch)===0,cap=auto?16:Math.max(1,Math.min(16,Number(opts.batch)||8));const b=opts.hybrid===false?0:.12;let start=performance.now(),last=start,yielded=start,batches=0,empty=0,actual=0,selectedBatch=1;e.search_start(1.65,b,opts.hybrid===false?0:1);try{if(opts.hybrid!==false&&!e.search_done())await verifyRoot(start+Math.max(40,ms*.25));while(!stop&&!e.search_done()&&e.simulations_count()<nodes){const elapsed=performance.now()-start,remaining=ms-elapsed;if(remaining<=0&&e.simulations_count()>0)break;selectedBatch=chooseBatch(remaining,cap,auto);if(e.simulations_count()>0&&auto&&remaining>0&&batchPerf.has(1)&&remaining<batchPerf.get(1)*.8)break;let k=e.prepare(Math.min(selectedBatch,Math.max(1,nodes-e.simulations_count())));if(k){const count=await evaluate(k);actual+=count;batches++;empty=0;if(count===k&&lastInferMs>0){const prev=batchPerf.get(k);batchPerf.set(k,prev===undefined?lastInferMs:prev*.65+lastInferMs*.35);}}else if(++empty>32)break;let now=performance.now();if(now-last>250){send('info',{...report(start,batches),evals:actual,batch:selectedBatch});last=now;}if(now-yielded>=16||empty){await new Promise(r=>setTimeout(r,0));yielded=performance.now();}}const r={...report(start,batches,true),evals:actual,batch:selectedBatch};send('info',r);return r;}catch(err){e.abort_batch();throw err;}finally{busy=false;}}
async function uci(line){let parts=line.trim().split(/\s+/),cmd=parts[0];const out=s=>send('uci',{line:s});if(cmd==='uci'){out('id name Pawn Turbo Sentinel 1.2');out('id author Daffaadityp / Pawn Turbo');out('uciok');}else if(cmd==='isready')out('readyok');else if(cmd==='ucinewgame'){e.new_game();state();}else if(cmd==='position'){let i=parts.indexOf('moves');if(parts[1]==='startpos')e.new_game();else if(parts[1]==='fen')setFen(parts.slice(2,i<0?undefined:i).join(' '));else throw Error('position syntax');if(i>=0)for(const m of parts.slice(i+1))move(m);state();}else if(cmd==='go'){const opt=k=>parts.includes(k)?Number(parts[parts.indexOf(k)+1]):undefined;const time=opt(e.turn()?'btime':'wtime'),inc=opt(e.turn()?'binc':'winc')||0;let r=await search({nodes:opt('nodes')||10000,ms:opt('movetime')||(time?Math.min(time*.1,time/30+inc*.7):10000),batch:'auto'});out(`info depth ${r.depth||0} nodes ${r.sims||0} nps ${r.nps||0} time ${Math.round(r.ms||0)} pv ${r.best||''}`);out('bestmove '+(r.best||'0000'));}else if(cmd==='stop')stop=true;else if(cmd==='quit')close();}
async function knightSearch(opts={}){if(e.status())return {best:null};if(typeof e.knight_prepare!=='function')throw Error('Engine WASM tidak mendukung Knight-NNUE');const reqVer=opts.version==='v1'?'v1':'v2';const usedVer=ensureNnue(reqVer);if(!usedVer||e.nnue_ready()!==1)throw Error(`Knight-NNUE ${reqVer} belum termuat`);busy=true;stop=false;const ms=Math.max(100,Math.min(30000,Number(opts.ms)||500));const maxDepth=Math.max(1,Math.min(14,Number(opts.maxDepth??12)));const start=performance.now(),deadline=start+ms;e.knight_prepare();try{if(!e.forced_distance()){const budgets=[2000000,2000000,2000000,2000000,2000000,2000000];for(let d=1;d<=maxDepth&&!stop;d++){const rem=deadline-performance.now();if(d>1&&rem<=0)break;const estBudget=d<=2?20000:Math.max(2000,Math.min(budgets[Math.min(5,d-1)],Math.round(Math.max(25,rem)*65)));const ok=e.knight_iter_depth(d,estBudget);if(!ok&&d>1)break;await new Promise(r=>setTimeout(r,0));}}const best=e.knight_pick_best(),depth=e.knight_depth_done(),nodes=e.knight_nodes(),cp=e.forced_distance()?30000:e.knight_best_cp();const nr=e.audit_rows(),ar=ints(e.audit_ptr(),nr*3),rows=[];for(let i=0;i<nr;i++)rows.push({move:unpack(ar[i*3]),visits:depth,solved:0,blocked:!!ar[i*3+2],prior:0,score:1/(1+Math.exp(-ar[i*3+1]/400)),tactical:ar[i*3+1]});rows.sort((a,b)=>Number(a.blocked)-Number(b.blocked)||(b.tactical??-32000)-(a.tactical??-32000));const dt=performance.now()-start,score=1/(1+Math.exp(-cp/400));const r={engine:'knight-'+usedVer,version:usedVer,guard:{depth:depth-1,verified:depth>=1,nodes,original:null,changed:false,gap:0,rejected:0,final:true},rows:rows.slice(0,8),sims:nodes,evals:nodes,nodes,depth,ms:dt,nps:Math.round(nodes*1000/Math.max(1,dt)),batches:0,batch:'NNUE '+usedVer,score,mate:e.forced_distance(),knightCp:cp,best:best?unpack(best):null};send('info',r);return r;}finally{busy=false;}}
async function handle(m){if(m.type==='init'){await init(m.prefer);return;}if(!ready)throw Error('Engine belum siap');switch(m.type){case 'new':e.new_game();state();break;case 'fen':setFen(m.fen);state();break;case 'move':move(m.move);state();break;case 'undo':for(let i=0;i<Math.max(1,Math.min(2,m.count||1));i++)e.undo();state();break;case 'search':{const r=await search(m);send('best',r);break;}case 'knight_search':{const r=await knightSearch(m);send('best',r);break;}case 'uci':await uci(m.line);break;case 'perft':send('perft',{depth:m.depth,nodes:e.perft(m.depth)});break;}}
onmessage=({data:m})=>{if(m.type==='stop'||(m.type==='uci'&&m.line.trim()==='stop')){stop=true;return;}queue=queue.then(()=>handle(m)).catch(err=>send('error',{message:err.message||String(err)}));};
