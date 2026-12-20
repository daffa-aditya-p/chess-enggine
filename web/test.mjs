import fs from 'node:fs'; import assert from 'node:assert/strict';
const {instance}=await WebAssembly.instantiate(fs.readFileSync(new URL('./engine.wasm',import.meta.url)),{});const e=instance.exports;const mem=e.memory.buffer;
const bytes=new Uint8Array(mem), ints=(p,n)=>new Int32Array(mem,p,n), floats=(p,n)=>new Float32Array(mem,p,n);const sq=s=>s.charCodeAt(0)-97+(Number(s[1])-1)*8;const pack=s=>sq(s.slice(0,2))|(sq(s.slice(2,4))<<6)|((' nbrq'.indexOf(s[4]||' '))<<12);const map=ints(e.map_ptr(),32768);map.fill(-1);const mm=JSON.parse(fs.readFileSync(new URL('./move_map.json',import.meta.url)));mm.idx_to_move.forEach((m,i)=>map[pack(m)]=i);assert.equal(new Set(mm.idx_to_move).size,1858);
function fen(s){bytes.fill(0,e.fen_ptr(),e.fen_ptr()+256);bytes.set(new TextEncoder().encode(s),e.fen_ptr());assert.equal(e.set_fen(),1,s)}
function legal(){return Array.from(ints(e.moves_ptr(),e.legal_moves()))} // argument eval pointer before count okay
function step(s){assert.equal(e.make_move(pack(s)),1,s)}
const tests=[['start','rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',[20,400,8902,197281]],['kiwipete','r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',[48,2039,97862]],['endgame EP','8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',[14,191,2812,43238]],['promotions','r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1',[6,264,9467]],['checks','rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',[44,1486,62379]]];
for(const [name,f,ns] of tests){fen(f);for(let i=0;i<ns.length;i++){let r=e.perft(i+1);assert.equal(r,ns[i],`${name} d${i+1}`);console.log(name,i+1,r)}}
e.new_game();e.encode_game();let a=floats(e.input_ptr(),1280);assert.equal(a[8],1);assert.equal(a[6*64+48],1);step('e2e4');e.encode_game();assert.equal(a[8],1);assert.equal(a[6*64+36],1);assert.equal(a[16*64+44],1);assert.equal(e.undo(),1);assert.equal(e.perft(2),400);
// threefold repetition, and undo
for(let j=0;j<2;j++)for(const m of ['g1f3','g8f6','f3g1','f6g8'])step(m);assert.equal(e.status(),2);assert.equal(e.undo(),1);assert.equal(e.status(),0);
// mapping coverage: check each selected leaf, synthetic probabilities test the tree (NOT model inference)
function search(n=128){e.search_start(1.65,0,1);let maxBatch=0;for(let i=0;i<500&&e.simulations_count()<n&&!e.search_done();i++){let b=e.prepare(8);maxBatch=Math.max(maxBatch,b);if(!b)continue;let p=floats(e.policy_ptr(),b*1858),v=floats(e.value_ptr(),b);p.fill(0);v.fill(0);let l=ints(e.legal_indices_ptr(),b*257);for(let s=0;s<b;s++)for(let j=0;j<l[s*257];j++){let idx=l[s*257+j+1];assert.ok(idx>=0&&idx<1858);p[s*1858+idx]=1/l[s*257];}assert.equal(e.commit(),0);}return {best:e.best_move(),maxBatch,sims:e.simulations_count()};}
e.new_game();let r=search();assert.ok(r.maxBatch>=8&&r.sims>=128);assert.ok(legal().includes(r.best));console.log('synthetic MCTS',r);
fen('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1');r=search(256);step(mm.idx_to_move[map[r.best]]);assert.equal(e.status(),-1);console.log('mate solver passed');
console.log('ALL TESTS PASSED');
