import fs from 'node:fs';import assert from 'node:assert/strict';import {performance} from 'node:perf_hooks';
const {instance}=await WebAssembly.instantiate(fs.readFileSync(new URL('./engine.wasm',import.meta.url)),{});const e=instance.exports;const bytes=new Uint8Array(e.memory.buffer),ints=(p,n)=>new Int32Array(e.memory.buffer,p,n),floats=(p,n)=>new Float32Array(e.memory.buffer,p,n);const sq=s=>s.charCodeAt(0)-97+(+s[1]-1)*8;const pack=s=>sq(s.slice(0,2))|(sq(s.slice(2,4))<<6)|((' nbrq'.indexOf(s[4]||' '))<<12);const unpack=m=>'abcdefgh'[m&7]+(1+((m&63)>>3))+'abcdefgh'[(m>>6)&7]+(1+((m>>9)&7))+(' nbrq'[(m>>12)&7]||'').trim();const map=ints(e.map_ptr(),32768);map.fill(-1);const mm=JSON.parse(fs.readFileSync(new URL('./move_map.json',import.meta.url))).idx_to_move;mm.forEach((m,i)=>map[pack(m)]=i);
function fen(s){bytes.fill(0,e.fen_ptr(),e.fen_ptr()+256);bytes.set(new TextEncoder().encode(s),e.fen_ptr());assert.equal(e.set_fen(),1,s);}
function current(){let n=e.get_fen();return new TextDecoder().decode(bytes.slice(e.fen_ptr(),e.fen_ptr()+n));}
function audit(level,budget=20000){let r=1;while(r===1)r=e.audit_step(level,budget);return r;}
function scores(){let n=e.audit_rows(),a=ints(e.audit_ptr(),n*3);return Object.fromEntries(Array.from({length:n},(_,i)=>[unpack(a[3*i]),a[3*i+1]]));}
function biased(m){const b=e.prepare(1);assert.equal(b,1);const p=floats(e.policy_ptr(),1858);p.fill(0);p[map[pack(m)]]=1;floats(e.value_ptr(),1)[0]=.9;assert.equal(e.commit(),0);assert.equal(e.best_move(),pack(m));}
function test(f,bad){fen(f);e.search_start(1.65,.12,1);assert.equal(e.forced_distance(),0);const originalFen=current();biased(bad);assert.equal(audit(0),0);assert.equal(audit(1),0);const sc=scores(),best=unpack(e.audited_best());assert.notEqual(best,bad);assert.ok(e.audit_gap()>=160);assert.equal(current(),originalFen);console.log('VETO',bad,'->',best,'bad score',sc[bad],'chosen score',sc[best],'gap',e.audit_gap(),'nodes',e.audit_nodes());return {sc,best};}
// Hanging queen, hanging rook, and tactical capture opportunity against an unguarded queen.
test('3r2k1/8/8/8/8/8/8/3Q2K1 w - - 0 1','d1d2');
test('3r2k1/8/8/8/8/8/8/3R2K1 w - - 0 1','d1d2');
test('3q2k1/8/8/8/8/8/8/3R2K1 w - - 0 1','g1h2');
// Incomplete deeper round cannot replace the previous complete results.
const old=scores();assert.equal(audit(2,1),-2);assert.equal(e.audit_depth(),1);assert.deepEqual(scores(),old);
// Guard off preserves the policy choice.
fen('3r2k1/8/8/8/8/8/8/3Q2K1 w - - 0 1');e.search_start(1.65,0,0);biased('d1d2');assert.equal(e.audit_step(0,1000),-1);assert.equal(e.audited_best(),pack('d1d2'));
// Black-to-move mirror and canonical map: inspect tactical scores without policy bias.
fen('3q2k1/8/8/8/8/8/8/3R2K1 b - - 0 1');e.search_start(1.65,.12,1);assert.equal(audit(1),0);let sc=scores();assert.ok(sc.d8d1-sc.d8d7>500);console.log('Black perspective OK',sc.d8d1,sc.d8d7);
// Replay the user's latest match through 47...Be5, then check 48.Rd7.
e.new_game();const game='c2c4 g7g6 g1f3 f8g7 d2d4 d7d6 b1c3 c8g4 c1g5 g8f6 g5f4 e8g8 e2e3 c7c5 d1b3 c5d4 f3d4 d8c8 f2f3 g4d7 e3e4 e7e5 d4e2 e5f4 a2a3 b8c6 g2g3 c6d4 e2d4 c8c5 d4e2 d7e6 b3b5 f4g3 e2g3 f8c8 e1e2 f6d7 c3d5 d7e5 b5c5 c8c5 b2b4 a7a5 b4c5 d6c5 f3f4 e5c4 e2d3 g7a1 d3c4 a1d4 f4f5 e6d5 e4d5 d4f2 g3e4 f2d4 f5g6 h7g6 c4b3 g8f8 e4g3 d4e3 b3c4 e3f2 g3e2 b7b6 e2c3 a8b8 c4b5 f8e7 a3a4 c5c4 b5c4 e7d6 c3d1 f2e1 c4b5 d6e5 d1c3 e1c3 f1g2 b8f8 b5b6 e5d4 d5d6 f8d8 b6b5 d8d6 h1f1 d4d3 f1f7 c3e5'.split(' ');for(const m of game)assert.equal(e.make_move(pack(m)),1,m);const before=current();e.search_start(1.65,.12,1);biased('f7d7');const t=performance.now();assert.equal(audit(0),0);assert.equal(audit(1),0);const result=unpack(e.audited_best());sc=scores();assert.equal(current(),before);console.log('User game move 48:',before,'original f7d7',sc.f7d7,'selected',result,sc[result],'elapsed ms',Math.round(performance.now()-t));assert.notEqual(result,'f7d7');
console.log('ALL SENTINEL TESTS PASSED (synthetic policy; no real ONNX inference)');
