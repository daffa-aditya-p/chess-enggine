const $=id=>document.getElementById(id);const glyph={p:'♟︎',n:'♞',b:'♝',r:'♜',q:'♛',k:'♚',P:'♟︎',N:'♞',B:'♝',R:'♜',Q:'♛',K:'♚'};let worker,ready=false,busy=false,pending=false,auto=false,human='w',orientation='w',position=null,legal=[],selected=null,last=null,history=[],gameStatus=0,promotion=[],mode='play',searchKind='move',generation=0,afterStop=null;
let sfBusy=false,nnueReady=false,nnueVersions={v1:false,v2:false},sfInfo={available:false,engine_name:'Stockfish',min_elo:1320,max_elo:3190};
const bench={active:false,paused:false,runId:0,game:0,nextGame:0,nextColor:'w',totalGames:2,pawnColor:'w',playerA:'pawn',playerAMode:'Seimbang',playerAKnightCfg:'500,6',opponent:'stockfish',oppLevel:'128,3000',oppModeName:'Cepat',oppHybrid:true,oppKnightCfg:'500,6',openingMode:'suite',customStartFen:'',gameStartFen:'',openingName:'Startpos',wins:0,draws:0,losses:0,logs:[],elo:1500,limitStrength:true,movetime:500};
const BENCH_OPENINGS=[
  {name:'Italian Game',fen:'r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4'},
  {name:'Ruy Lopez',fen:'r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4'},
  {name:'Sicilian Defense',fen:'rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4'},
  {name:'French Defense',fen:'rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4'},
  {name:'Caro-Kann Defense',fen:'rnbqkbnr/pp2pppp/2p5/8/3Pp3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4'},
  {name:"Queen's Gambit Declined",fen:'rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4'},
  {name:'Slav Defense',fen:'rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 2 4'},
  {name:"King's Indian Defense",fen:'rnbqk2r/ppppppbp/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4'},
  {name:'Nimzo-Indian Defense',fen:'rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4'},
  {name:'English Opening',fen:'r1bqkb1r/pppp1ppp/2n2n2/4p3/2P5/2N2N2/PP1PPPPP/R1BQKB1R w KQkq - 4 4'},
  {name:'Scotch Game',fen:'r1bqkbnr/pppp1ppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4'},
  {name:'Grunfeld Defense',fen:'rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq d6 0 4'}
];
const defaultFen='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
function send(type,o={}){worker.postMessage({type,...o});}function turn(){return position?.split(' ')[1]||'w';}function square(i){return 'abcdefgh'[i%8]+(Math.floor(i/8)+1);}function boardMap(fen){let m={};fen.split(' ')[0].split('/').forEach((r,y)=>{let x=0;for(const c of r){if(/\d/.test(c))x+=+c;else{m['abcdefgh'[x++]+(8-y)]=c;}}});return m;}
function parseKnightCfg(raw){const [msStr,dStr]=String(raw||'500,6').split(',');return {ms:Math.max(50,Number(msStr)||500),maxDepth:Math.max(1,Math.min(14,Number(dStr)||6))};}
function isKnightType(t){return t==='knight-v1'||t==='knight-v2'||t==='knight';}
function knightVerOf(t){return t==='knight-v1'?'v1':'v2';}
function knightShortName(t){return t==='knight-v1'?'Knight v1':'Knight v2';}
function knightDisplayName(t){return t==='knight-v1'?'Knight-NNUE v1.0':'Knight-NNUE v2.0';}
function isEngineReady(t){if(t==='pawn')return true;if(t==='knight-v1')return !!nnueVersions.v1;if(t==='knight-v2')return !!nnueVersions.v2;if(t==='knight')return nnueReady;return !!sfInfo.available;}
function mainEngineType(){const v=$('mainModel')?.value;return v==='knight-v1'?'knight-v1':v==='knight-v2'?'knight-v2':'pawn';}
function render(){const m=boardMap(position||defaultFen),target=new Set(legal.filter(x=>x.startsWith(selected||'!')).map(x=>x.slice(2,4)));const b=$('board');b.replaceChildren();for(let j=0;j<64;j++){let row=j>>3,col=j&7,idx=orientation==='w'?(7-row)*8+col:row*8+7-col,s=square(idx),piece=m[s];const el=document.createElement('button');el.className=`sq ${(Math.floor(idx/8)+idx%8)%2?'light':'dark'}${selected===s?' selected':''}${target.has(s)?' target':''}${piece?' occupied':''}${last&&(last.slice(0,2)===s||last.slice(2,4)===s)?' last':''}`;el.setAttribute('aria-label',s+(piece?' '+piece:''));if(piece){const sp=document.createElement('span');sp.className='piece'+(piece===piece.toUpperCase()?' white':'');sp.textContent=glyph[piece];el.append(sp);}if(col===0){const sp=document.createElement('span');sp.className='coord';sp.textContent=s[1];el.append(sp);}if(row===7){const sp=document.createElement('span');sp.className='coord file';sp.textContent=s[0];el.append(sp);}el.onclick=()=>click(s);b.append(el);}const mt=mainEngineType();const mainAi=isKnightType(mt)?knightDisplayName(mt):'Pawn 1.0';const name=c=>bench.active?(c===bench.pawnColor?playerALabel(true):oppLabel(true)):auto?mainAi:c===human?'Kamu':mainAi;$('bottomPlayer').textContent=name(orientation);$('topPlayer').textContent=name(orientation==='w'?'b':'w');$('bottomColor').textContent=orientation==='w'?'Putih':'Hitam';$('topColor').textContent=orientation==='w'?'Hitam':'Putih';$('history').textContent=history.map((m,i)=>(i%2?'':`${i/2+1}. `)+m).join(' ')||'—';}
function controls(){const lock=!ready||pending||busy||sfBusy||bench.active;const aType=mainEngineType(),aReady=isEngineReady(aType);const oppType=benchOppType(false),nextType=benchOppType(true);const oppReady=isEngineReady(oppType);const nextReady=isEngineReady(nextType);for(const k of ['white','black','undo','analyse','selfplay','loadFen','resume'])$(k).disabled=lock||(k!=='undo'&&k!=='loadFen'&&!aReady);$('stop').disabled=!busy&&!sfBusy&&!bench.active;$('reload').disabled=busy||pending||sfBusy||bench.active;if($('benchStart')){$('benchStart').disabled=lock||!aReady||!oppReady;$('benchmarkQuick').disabled=lock||!aReady||!oppReady;if($('benchNext'))$('benchNext').disabled=lock||!isEngineReady(bench.playerA)||!nextReady||!bench.paused;$('benchStop').disabled=!bench.active&&!sfBusy&&!bench.paused;$('benchReset').disabled=bench.active||sfBusy;}}
function status(s){$('status').textContent=s;controls();}function normalStatus(){if(gameStatus===2)return status('Seri — aturan remis atau stalemate.');if(gameStatus===-1)return status('Skakmat! '+(turn()==='w'?'Hitam':'Putih')+' menang.');if(bench.active)return status(`Benchmark Game ${bench.game}/${bench.totalGames} · Giliran ${turn()===bench.pawnColor?playerALabel(true):oppLabel(true)} · ${turn()==='w'?'Putih':'Hitam'}`);const mt=mainEngineType();const aiName=isKnightType(mt)?knightDisplayName(mt):'Pawn 1.0';return status((turn()===human&&!auto?'Giliran kamu':'Giliran '+aiName)+' · '+(turn()==='w'?'Putih':'Hitam'));}
function click(s){if(!ready||busy||pending||auto||sfBusy||bench.active||gameStatus||turn()!==human)return;let m=boardMap(position),own=p=>p&&(human==='w'?p===p.toUpperCase():p===p.toLowerCase());if(own(m[s])){selected=selected===s?null:s;render();return;}if(!selected)return;const choices=legal.filter(x=>x.startsWith(selected+s));if(choices.length>1){promotion=choices;$('promotion').hidden=false;return;}if(choices.length===1)play(choices[0]);else{selected=null;render();}}
function play(m){selected=null;last=m;history.push(m);pending=true;send('move',{move:m});controls();}
function requestSearch(kind='move',override=null){if(!ready||busy||pending||gameStatus)return;busy=true;searchKind=kind;const engType=override?.engine||mainEngineType();if(isKnightType(engType)){const ver=knightVerOf(engType);const cfg=parseKnightCfg(override?.knightCfg||$('knightStrength')?.value||'500,6');const who=override?.label||knightDisplayName(engType);status(`${who} berpikir (${cfg.ms}ms / d${cfg.maxDepth})…`);send('knight_search',{version:ver,ms:cfg.ms,maxDepth:cfg.maxDepth});return;}const [nodes,ms]=(override?.level||$('level').value).split(',').map(Number);const hybrid=override?.hybrid??$('hybrid').checked;const who=override?.label||'Pawn 1.0';status(`${who} sedang berpikir…`);send('search',{nodes,ms,batch:$('batch').value,hybrid});}
function maybeSearch(){if(bench.active){benchStep();return;}if(!gameStatus&&(auto||turn()!==human)&&mode==='play')requestSearch();}
function clear(){selected=null;last=null;history=[];promotion=[];$('promotion').hidden=true;for(const id of ['sims','nps','evals','depth','time','score','activeBatch','mate'])$(id).textContent='—';$('candidates').replaceChildren();$('guardStatus').textContent='Menunggu analisis.';$('evalFill').style.height='50%';}
function reset(c){bench.active=false;bench.paused=false;human=c;orientation=c;auto=false;mode='play';clear();pending=true;send('new');controls();}
function report(m){if(!m.rows)return;const g=m.guard;if(g){if(String(m.engine||'').startsWith('knight')){$('guardStatus').textContent=`Knight-NNUE ${m.version||''} · depth ${m.depth||0} · ${m.nodes?.toLocaleString('id-ID')||0} node · ${Number.isFinite(m.knightCp)?(m.knightCp>=0?'+':'')+(m.knightCp/100).toFixed(2):'—'} cp`; }else{$('guardStatus').textContent=g.changed?`VETO ${g.original} → ${m.best} · gap ${g.gap} cp · ${g.nodes} node taktis`:g.verified?`${g.final?'Verifikasi selesai':'Verifikasi aktif'} · ${g.depth+1} ply + quiescence · ${g.nodes} node taktis · ${g.rejected||0} kandidat di luar toleransi`:m.mate?'Mate terbukti — tidak perlu veto.':'Belum ada satu putaran verifikasi lengkap (atau guard nonaktif).';}}for(const k of ['sims','nps','evals','depth'])$(k).textContent=m[k]?.toLocaleString('id-ID')??'—';$('time').textContent=(m.ms/1000).toFixed(1)+'s';$('activeBatch').textContent=m.batch||'—';$('mate').textContent=m.mate?'M'+m.mate:'—';$('score').textContent=(m.score*100).toFixed(1)+'%';$('evalFill').style.height=((turn()==='w'?m.score:1-m.score)*100).toFixed(1)+'%';const list=$('candidates');list.replaceChildren();const max=Math.max(1,...m.rows.map(x=>x.visits));for(const x of m.rows){let row=document.createElement('div');row.className='candidate';let move=document.createElement('strong');move.textContent=x.move;let bar=document.createElement('div');bar.className='bar';let fill=document.createElement('i');fill.style.width=(100*x.visits/max)+'%';bar.append(fill);let score=document.createElement('span');score.textContent=x.blocked?'× mate':x.solved===-1?'mate':(x.score*100).toFixed(0)+'%'+(Number.isFinite(x.tactical)?' / '+x.tactical+'cp':'');let visits=document.createElement('span');visits.textContent=x.visits;row.append(move,bar,score,visits);list.append(row);}}
function start(){generation++;let g=generation;worker?.terminate();ready=busy=pending=auto=sfBusy=false;nnueReady=false;nnueVersions={v1:false,v2:false};bench.active=false;bench.paused=false;bench.runId++;position=defaultFen;human=orientation='w';gameStatus=0;mode='play';afterStop=null;clear();render();status('Memuat engine…');$('backend').textContent='Loading';worker=new Worker('./engine-worker.js?v=28');worker.onerror=e=>{if(g!==generation)return;busy=pending=sfBusy=false;bench.active=false;status('Worker gagal: '+e.message);};worker.onmessage=({data:m})=>{if(g!==generation)return;switch(m.type){case 'notice':status(m.message);break;case 'ready':ready=true;nnueReady=!!m.nnue;nnueVersions=m.nnueVersions||{v1:false,v2:!!m.nnue};$('backend').textContent=m.provider;updateBenchLabels();controls();break;case 'state':position=m.fen;legal=m.legal;gameStatus=m.status;pending=false;$('fen').value=position;render();normalStatus();maybeSearch();break;case 'info':report(m);break;case 'best':busy=false;report(m);if(afterStop){const f=afterStop;afterStop=null;f();break;}if(m.best&&searchKind==='move'&&!gameStatus)play(m.best);else normalStatus();break;case 'error':busy=pending=auto=sfBusy=false;bench.active=false;afterStop=null;status('Error: '+m.message);break;case 'uci':$('uciLog').textContent+=m.line+'\n';$('uciLog').scrollTop=$('uciLog').scrollHeight;if(m.line.startsWith('bestmove')){busy=false;normalStatus();}break;}};send('init',{prefer:$('runtime').value});}
$('white').onclick=()=>reset('w');$('black').onclick=()=>reset('b');$('flip').onclick=()=>{orientation=orientation==='w'?'b':'w';render();};$('undo').onclick=()=>{auto=false;mode='play';if(history.length){const count=Math.min(history.length,turn()===human?2:1);history.splice(-count);last=history.at(-1)||null;pending=true;send('undo',{count});controls();}else status('Tidak ada langkah untuk di-undo.');};$('analyse').onclick=()=>{auto=false;mode='analysis';requestSearch('analyse');};$('selfplay').onclick=()=>{auto=true;mode='play';requestSearch();render();};$('stop').onclick=()=>{if(bench.active||sfBusy){stopBenchmark();return;}auto=false;mode='analysis';searchKind='analyse';send('stop');status('Menghentikan setelah batch aktif…');};$('reload').onclick=start;$('loadFen').onclick=()=>{const f=$('fen').value.trim();mode='play';auto=false;human=orientation=f.split(/\s+/)[1]==='b'?'b':'w';clear();pending=true;send('fen',{fen:f});controls();};$('resume').onclick=()=>{mode='play';normalStatus();maybeSearch();};$('copyFen').onclick=async()=>{try{await navigator.clipboard.writeText(position);status('FEN disalin.');}catch{ $('fen').select();status('Pilih dan salin FEN secara manual.'); }};document.querySelectorAll('[data-promo]').forEach(b=>b.onclick=()=>{let m=promotion.find(x=>x.endsWith(b.dataset.promo));$('promotion').hidden=true;if(m)play(m);});$('cancelPromo').onclick=()=>{$('promotion').hidden=true;promotion=[];};$('uciForm').onsubmit=ev=>{ev.preventDefault();let line=$('uciInput').value.trim();if(!line||!ready)return;if(busy&&line!=='stop')return;mode='analysis';auto=false;$('uciLog').textContent+='> '+line+'\n';if(line.startsWith('go ')){busy=true;controls();}send('uci',{line});$('uciInput').value='';};start();if('serviceWorker' in navigator&&location.protocol!=='file:')navigator.serviceWorker.register('./sw.js?v=28',{updateViaCache:'none'}).then(reg=>reg.update().catch(()=>{})).catch(()=>{});


// === Stockfish Engine & Benchmark Module (additive) ===
function pawnModeShort(){const o=$('level')?.selectedOptions?.[0];return o?o.textContent.split('·')[0].trim():'Seimbang';}
function benchOppType(useBench=true){const v=useBench&&(bench.active||bench.paused)?bench.opponent:$('benchOpponent')?.value;return v==='pawn'?'pawn':v==='knight-v1'?'knight-v1':v==='knight-v2'?'knight-v2':v==='knight'?'knight-v2':'stockfish';}
function isPawnOpp(useBench=true){return benchOppType(useBench)==='pawn';}
function knightLabelFromSelect(id){const o=$(id)?.selectedOptions?.[0];return o?o.textContent.split('·')[0].trim():'Kuat';}
function playerAKnightShort(useBench=true){if(useBench&&(bench.active||bench.paused)){const c=parseKnightCfg(bench.playerAKnightCfg);return `${c.ms}ms/d${c.maxDepth}`;}return knightLabelFromSelect('knightStrength');}
function knightModeShort(useBench=true){if(useBench&&(bench.active||bench.paused)){const c=parseKnightCfg(bench.oppKnightCfg);return `${c.ms}ms/d${c.maxDepth}`;}return knightLabelFromSelect('oppKnightMs');}
function playerALabel(useBench=true){const t=useBench&&(bench.active||bench.paused)?bench.playerA:mainEngineType();return isKnightType(t)?`${knightShortName(t)} (${playerAKnightShort(useBench)})`:`Pawn A (${useBench&&(bench.active||bench.paused)?(bench.playerAMode||pawnModeShort()):pawnModeShort()})`;}
function oppModeShort(useBench=true){if(useBench&&(bench.active||bench.paused))return bench.oppModeName||'Cepat';const o=$('oppPawnLevel')?.selectedOptions?.[0];return o?o.textContent.split('·')[0].trim():'Cepat';}
function sfLabel(useBench=true){const lim=useBench&&(bench.active||bench.paused)?bench.limitStrength:$('sfLimitStrength')?.checked;const elo=useBench&&(bench.active||bench.paused)?bench.elo:Number($('sfElo')?.value||1500);return lim?`Elo ${elo}`:'Max';}
function oppLabel(useBench=true){
  const t=benchOppType(useBench);
  if(t==='pawn'){
    const hyb=useBench&&(bench.active||bench.paused)?bench.oppHybrid:$('oppPawnHybrid')?.checked;
    return `Pawn B (${oppModeShort(useBench)}${hyb===false?' · No-Sentinel':''})`;
  }
  if(isKnightType(t))return `${knightShortName(t)} (${knightModeShort(useBench)})`;
  return `Stockfish (${sfLabel(useBench)})`;
}
function updateBenchLabels(){
  const aType=mainEngineType();
  const aIsKnight=isKnightType(aType);
  if($('knightStrengthWrap'))$('knightStrengthWrap').hidden=!aIsKnight;
  if($('pawnLevelWrap'))$('pawnLevelWrap').hidden=aIsKnight;
  if($('pawnBatchWrap'))$('pawnBatchWrap').hidden=aIsKnight;
  if($('pawnHybridWrap'))$('pawnHybridWrap').hidden=aIsKnight;
  const aHyb=$('hybrid')?.checked;
  if($('benchPawnLabel'))$('benchPawnLabel').textContent=aIsKnight?`${knightDisplayName(aType)} · ${playerAKnightShort(false)}`:`Pawn 1.0 · ${pawnModeShort()}${aHyb===false?' (No-Sentinel)':''}`;
  const oppType=benchOppType(false);
  const pawnMode=oppType==='pawn',knightMode=isKnightType(oppType);
  if($('sfSettingsBox'))$('sfSettingsBox').hidden=pawnMode||knightMode;
  if($('sfTimeWrap'))$('sfTimeWrap').hidden=pawnMode||knightMode;
  if($('oppPawnBox'))$('oppPawnBox').hidden=!pawnMode;
  if($('oppKnightBox'))$('oppKnightBox').hidden=!knightMode;
  if($('oppKnightLabel')&&knightMode)$('oppKnightLabel').firstChild.textContent=`Kekuatan ${knightDisplayName(oppType)} (Lawan)`;
  if($('benchOppLossLabel'))$('benchOppLossLabel').textContent=pawnMode?'Kalah (Pawn B)':knightMode?`Kalah (${knightShortName(oppType)})`:'Kalah (SF)';
  if($('benchEloLabel'))$('benchEloLabel').textContent=(pawnMode||knightMode)?'Selisih ΔElo':'Est. Perf Elo';
  if($('benchOppEvalLabel'))$('benchOppEvalLabel').textContent=pawnMode?'Mode Pawn B':knightMode?`Mode ${knightShortName(oppType)}`:'SF Depth / Eval';
  if(pawnMode&&$('benchSfEval')&&!bench.active)$('benchSfEval').textContent=oppModeShort(false);
  if(knightMode&&$('benchSfEval')&&!bench.active)$('benchSfEval').textContent=knightModeShort(false);
  const lim=$('sfLimitStrength')?.checked;
  const elo=Number($('sfElo')?.value||1500);
  if($('sfElo'))$('sfElo').disabled=!lim;
  if($('sfEloVal'))$('sfEloVal').textContent=lim?`${elo} Elo`:'Full Strength (Max)';
  document.querySelectorAll('.elo-presets button').forEach(btn=>{
    const v=btn.dataset.elo;
    btn.classList.toggle('active',v==='max'?!lim:(lim&&Number(v)===elo));
  });
  controls();
}
function formatSfEval(d){
  if(d.score_mate!==null&&d.score_mate!==undefined)return `d${d.depth||0} · M${d.score_mate}`;
  if(d.score_cp!==null&&d.score_cp!==undefined){const cp=(d.score_cp/100).toFixed(2);return `d${d.depth||0} · ${d.score_cp>=0?'+':''}${cp}`;}
  return `d${d.depth||0}`;
}
function updateBenchScoreboard(){
  $('benchWins').textContent=bench.wins;
  $('benchDraws').textContent=bench.draws;
  $('benchLosses').textContent=bench.losses;
  const total=bench.wins+bench.draws+bench.losses;
  if(!total){
    $('benchScorePct').textContent='—';
    $('benchPerfElo').textContent='—';
  }else{
    const score=(bench.wins+0.5*bench.draws)/total;
    $('benchScorePct').textContent=(score*100).toFixed(1)+'%';
    if(bench.opponent==='pawn'||isKnightType(bench.opponent)){
      if(score>=1)$('benchPerfElo').textContent='≥ +400';
      else if(score<=0)$('benchPerfElo').textContent='≤ -400';
      else{const diff=Math.round(-400*Math.log10(1/score-1));$('benchPerfElo').textContent=(diff>=0?'+':'')+diff;}
    }else if(!bench.limitStrength){
      $('benchPerfElo').textContent='vs Max';
    }else if(score>=1){
      $('benchPerfElo').textContent=`≥ ${bench.elo+400}`;
    }else if(score<=0){
      $('benchPerfElo').textContent=`≤ ${Math.max(400,bench.elo-400)}`;
    }else{
      const perf=Math.round(bench.elo-400*Math.log10(1/score-1));
      $('benchPerfElo').textContent=String(perf);
    }
  }
  $('benchLog').textContent=bench.logs.length?bench.logs.join('\n'):'Belum ada game benchmark.';
}
async function checkStockfish(){
  const pill=$('sfStatus');
  if(!pill)return;
  try{
    const r=await fetch('/api/stockfish/status',{cache:'no-store'});
    const d=await r.json();
    sfInfo=d;
    if(d.available){
      pill.textContent=`${d.engine_name||'Stockfish'} · Siap`;
      pill.classList.remove('err');
      if($('sfElo')){
        $('sfElo').min=String(d.min_elo||1320);
        $('sfElo').max=String(d.max_elo||3190);
        const cur=Number($('sfElo').value);
        if(cur<d.min_elo)$('sfElo').value=String(d.min_elo);
        if(cur>d.max_elo)$('sfElo').value=String(d.max_elo);
      }
      updateBenchLabels();
    }else{
      pill.textContent='Stockfish tidak ditemukan';
      pill.classList.add('err');
      $('benchInfo').textContent=d.error||'Jalankan lewat python3 serve.py dan pastikan pkg install stockfish sudah terpasang.';
    }
  }catch{
    sfInfo={available:false,engine_name:null,min_elo:1320,max_elo:3190};
    pill.textContent='Backend serve.py offline';
    pill.classList.add('err');
    $('benchInfo').textContent='Endpoint /api/stockfish tidak merespons. Jalankan server via python3 serve.py.';
  }
  controls();
}
async function launchBenchGame(runId){
  if(!bench.active||runId!==bench.runId)return;
  if(bench.openingMode==='suite'){
    const op=BENCH_OPENINGS[Math.floor((bench.game-1)/2)%BENCH_OPENINGS.length];
    bench.gameStartFen=op.fen;
    bench.openingName=op.name;
  }else if(bench.openingMode==='current'&&bench.customStartFen){
    bench.gameStartFen=bench.customStartFen;
    bench.openingName='Custom FEN';
  }else{
    bench.gameStartFen=defaultFen;
    bench.openingName='Startpos';
  }
  $('benchInfo').textContent=`Game ${bench.game}/${bench.totalGames} · ${bench.openingName} · ${playerALabel(true)} (${bench.pawnColor==='w'?'Putih':'Hitam'}) vs ${oppLabel(true)}`;
  if(bench.opponent==='pawn'){
    $('benchSfEval').textContent=bench.oppModeName;
  }else if(isKnightType(bench.opponent)){
    $('benchSfEval').textContent=knightModeShort(true);
  }else{
    try{
      await fetch('/api/stockfish/newgame',{method:'POST'});
    }catch{}
  }
  if(!bench.active||runId!==bench.runId)return;
  auto=false;mode='play';orientation=bench.pawnColor;human=bench.pawnColor;
  clear();pending=true;
  if(bench.gameStartFen!==defaultFen)send('fen',{fen:bench.gameStartFen});
  else send('new');
  controls();
}
async function requestStockfishMove(runId){
  if(!bench.active||runId!==bench.runId||sfBusy||pending||gameStatus)return;
  sfBusy=true;
  status(`Benchmark Game ${bench.game}/${bench.totalGames} · Stockfish (${sfLabel()}) berpikir…`);
  try{
    const r=await fetch('/api/stockfish/move',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        fen:position,
        moves:history,
        startFen:bench.gameStartFen||defaultFen,
        elo:bench.elo,
        limitStrength:bench.limitStrength,
        movetime:bench.movetime,
        threads:1
      })
    });
    const raw=await r.text();
    let d={};
    try{d=JSON.parse(raw);}catch{throw Error(`Respon server tidak valid (HTTP ${r.status}). Pastikan python serve.py sudah direstart.`);}
    sfBusy=false;
    if(!bench.active||runId!==bench.runId){controls();return;}
    if(!r.ok||!d.ok||!d.bestmove){
      throw Error(d.error||'Stockfish tidak mengembalikan langkah valid');
    }
    if($('benchSfEval'))$('benchSfEval').textContent=formatSfEval(d);
    if(!legal.includes(d.bestmove)){
      throw Error(`Langkah Stockfish tidak legal di posisi saat ini: ${d.bestmove}`);
    }
    play(d.bestmove);
  }catch(err){
    sfBusy=false;
    if(bench.active&&runId===bench.runId){
      bench.active=false;
      $('benchInfo').textContent='Benchmark berhenti karena error: '+err.message;
      status('Stockfish error: '+err.message);
    }
    controls();
  }
}
function finishBenchGame(){
  const runId=bench.runId;
  let outcome='draw',tag='SERI (½-½)',reason='Remis / Stalemate';
  if(gameStatus===-1){
    const winner=turn()==='w'?'b':'w';
    reason='Skakmat';
    if(winner===bench.pawnColor){outcome='win';tag='MENANG (1-0)';}
    else{outcome='loss';tag='KALAH (0-1)';}
  }else if(history.length>=300){
    reason='Batas 300 ply';
  }
  if(outcome==='win')bench.wins++;
  else if(outcome==='loss')bench.losses++;
  else bench.draws++;
  const colorLabel=bench.pawnColor==='w'?'Putih':'Hitam';
  const oppText=oppLabel(true);
  const opTag=bench.openingName?` · ${bench.openingName}`:'';
  const summary=`G${bench.game}${opTag} · ${playerALabel(true)} (${colorLabel}) vs ${oppText} · ${tag} · ${history.length} ply · ${reason}`;
  bench.logs.push(summary);
  const oppKCfg=parseKnightCfg(bench.oppKnightCfg);
  const oppIsK=isKnightType(bench.opponent);
  saveBenchRecord({
    game:bench.game,
    opening:bench.openingName||'Startpos',
    startFen:bench.gameStartFen||defaultFen,
    playerAType:bench.playerA,
    playerALabel:playerALabel(true),
    opponentType:bench.opponent,
    oppLabel:oppText,
    oppMode:bench.opponent==='pawn'?bench.oppModeName:oppIsK?`${oppKCfg.ms}ms/d${oppKCfg.maxDepth}`:null,
    oppHybrid:bench.opponent==='pawn'?bench.oppHybrid:null,
    pawnMode:bench.playerAMode||pawnModeShort(),
    pawnColor:bench.pawnColor,
    hybrid:isKnightType(bench.playerA)?null:!!$('hybrid')?.checked,
    sfEngine:bench.opponent==='pawn'?'Pawn 1.0':oppIsK?knightDisplayName(bench.opponent):(sfInfo.engine_name||'Stockfish'),
    sfElo:(bench.opponent==='pawn'||oppIsK)?null:(bench.limitStrength?bench.elo:null),
    sfLimitStrength:(bench.opponent==='pawn'||oppIsK)?false:bench.limitStrength,
    sfMovetime:bench.opponent==='pawn'?null:oppIsK?oppKCfg.ms:bench.movetime,
    outcome,
    tag,
    reason,
    plies:history.length,
    moves:history.slice(),
    finalFen:position||defaultFen,
    summary
  });
  updateBenchScoreboard();
  if(bench.game<bench.totalGames&&bench.active){
    const nextG=bench.game+1;
    const nextC=bench.pawnColor==='w'?'b':'w';
    if($('benchPauseAfter')?.checked){
      bench.active=false;
      bench.paused=true;
      bench.nextGame=nextG;
      bench.nextColor=nextC;
      mode='analysis';
      if($('benchNext'))$('benchNext').textContent=`Lanjut Game ${nextG}/${bench.totalGames}`;
      $('benchInfo').textContent=`Game ${bench.game}/${bench.totalGames} selesai (${tag} · ${reason}). Dijeda untuk analisis — klik "Lanjut Game ${nextG}/${bench.totalGames}" jika siap.`;
      status(`Benchmark dijeda setelah Game ${bench.game}/${bench.totalGames} (${tag}). Kamu bisa analisis posisi sekarang.`);
      controls();
    }else{
      bench.game=nextG;
      bench.pawnColor=nextC;
      $('benchInfo').textContent=`Selesai G${bench.game-1} (${tag}). Memulai Game ${bench.game}/${bench.totalGames}…`;
      setTimeout(()=>launchBenchGame(runId),600);
    }
  }else{
    bench.active=false;
    bench.paused=false;
    if($('benchNext'))$('benchNext').textContent='Lanjut Game Berikutnya';
    const total=bench.wins+bench.draws+bench.losses;
    const pct=total?((bench.wins+0.5*bench.draws)*100/total).toFixed(1):'0.0';
    $('benchInfo').textContent=`Benchmark selesai! ${playerALabel(true)} vs ${oppLabel(true)}: ${bench.wins}M-${bench.draws}S-${bench.losses}K (${pct}%)`;
    status('Benchmark selesai. Silakan analisis posisi akhir.');
    controls();
  }
}
function benchStep(){
  if(!bench.active)return;
  if(gameStatus!==0||history.length>=300){finishBenchGame();return;}
  if(turn()===bench.pawnColor){
    requestSearch('move',{engine:bench.playerA,knightCfg:bench.playerAKnightCfg,label:playerALabel(true)});
  }else if(bench.opponent==='pawn'){
    requestSearch('move',{engine:'pawn',level:bench.oppLevel,hybrid:bench.oppHybrid,label:oppLabel(true)});
  }else if(isKnightType(bench.opponent)){
    requestSearch('move',{engine:bench.opponent,knightCfg:bench.oppKnightCfg,label:oppLabel(true)});
  }else{
    requestStockfishMove(bench.runId);
  }
}
function startBenchmark(){
  const aEng=mainEngineType();
  const opp=benchOppType(false);
  if(!ready||!isEngineReady(aEng)||!isEngineReady(opp)||busy||pending||sfBusy||bench.active)return;
  bench.active=true;
  bench.paused=false;
  bench.runId++;
  bench.game=1;
  bench.playerA=aEng;
  bench.playerAMode=isKnightType(aEng)?playerAKnightShort(false):pawnModeShort();
  bench.playerAKnightCfg=$('knightStrength')?.value||'500,6';
  bench.opponent=opp;
  bench.oppLevel=$('oppPawnLevel')?.value||'128,3000';
  bench.oppModeName=oppModeShort(false);
  bench.oppHybrid=!!$('oppPawnHybrid')?.checked;
  bench.oppKnightCfg=$('oppKnightMs')?.value||'500,6';
  bench.totalGames=Math.max(1,Number($('benchGames').value)||2);
  bench.pawnColor=$('benchColor').value==='b'?'b':'w';
  bench.openingMode=$('benchOpenings')?.value||'suite';
  bench.customStartFen=position||defaultFen;
  bench.elo=Number($('sfElo').value)||1500;
  bench.limitStrength=$('sfLimitStrength').checked;
  bench.movetime=Number($('sfTime').value)||500;
  if($('benchNext'))$('benchNext').textContent='Lanjut Game Berikutnya';
  updateBenchLabels();
  controls();
  launchBenchGame(bench.runId);
}
function nextBenchmarkGame(){
  if(!bench.paused||!ready||!isEngineReady(bench.playerA)||!isEngineReady(bench.opponent)||busy||pending||sfBusy||bench.active)return;
  bench.paused=false;
  bench.active=true;
  bench.runId++;
  bench.game=bench.nextGame;
  bench.pawnColor=bench.nextColor;
  if($('benchNext'))$('benchNext').textContent='Lanjut Game Berikutnya';
  updateBenchLabels();
  controls();
  launchBenchGame(bench.runId);
}
function stopBenchmark(silent=false){
  const wasActive=bench.active||sfBusy||bench.paused;
  bench.active=false;
  bench.paused=false;
  bench.runId++;
  if($('benchNext'))$('benchNext').textContent='Lanjut Game Berikutnya';
  if(sfBusy){
    fetch('/api/stockfish/stop',{method:'POST'}).catch(()=>{});
  }
  if(busy){
    searchKind='analyse';
    send('stop');
  }
  if(!silent&&wasActive){
    $('benchInfo').textContent='Benchmark dihentikan oleh pengguna.';
    status('Benchmark dihentikan.');
  }
  controls();
}
function initStockfishUi(){
  $('level')?.addEventListener('change',updateBenchLabels);
  $('mainModel')?.addEventListener('change',()=>{updateBenchLabels();render();normalStatus();});
  $('knightStrength')?.addEventListener('change',updateBenchLabels);
  $('hybrid')?.addEventListener('change',updateBenchLabels);
  $('benchOpponent')?.addEventListener('change',updateBenchLabels);
  $('oppPawnLevel')?.addEventListener('change',updateBenchLabels);
  $('oppPawnHybrid')?.addEventListener('change',updateBenchLabels);
  $('oppKnightMs')?.addEventListener('change',updateBenchLabels);
  $('sfElo')?.addEventListener('input',updateBenchLabels);
  $('sfLimitStrength')?.addEventListener('change',updateBenchLabels);
  document.querySelectorAll('.elo-presets button').forEach(btn=>{
    btn.onclick=()=>{
      if(btn.dataset.elo==='max'){
        $('sfLimitStrength').checked=false;
      }else{
        $('sfLimitStrength').checked=true;
        $('sfElo').value=btn.dataset.elo;
      }
      updateBenchLabels();
    };
  });
  const on=(id,fn)=>{const el=$(id);if(el)el.onclick=fn;};
  on('benchStart',startBenchmark);
  on('benchNext',nextBenchmarkGame);
  on('benchmarkQuick',()=>{
    $('benchmarkPanel')?.scrollIntoView({behavior:'smooth',block:'nearest'});
    const aReady=isEngineReady(mainEngineType()),oppReady=isEngineReady(benchOppType(false));
    if(!bench.active&&ready&&aReady&&oppReady&&!busy&&!pending&&!sfBusy)startBenchmark();
  });
  on('benchStop',()=>stopBenchmark(false));
  on('benchReset',()=>{
    if(bench.active||sfBusy)return;
    bench.paused=false;
    bench.wins=bench.draws=bench.losses=0;bench.logs=[];
    if($('benchNext'))$('benchNext').textContent='Lanjut Game Berikutnya';
    if($('benchSfEval'))$('benchSfEval').textContent='—';
    if($('benchInfo'))$('benchInfo').textContent='Skor benchmark direset.';
    updateBenchScoreboard();
    controls();
  });
  on('benchExport',exportBenchHistory);
  on('benchClearSaved',clearBenchHistory);
  on('sfStatus',checkStockfish);
  updateBenchLabels();
  updateBenchScoreboard();
  loadBenchHistory();
  checkStockfish();
}
let benchSaved=[];
const BENCH_LS_KEY='pawn_bench_history_v1';
function formatBenchTime(iso){
  try{return new Date(iso).toLocaleString('id-ID',{day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit'});}catch{return iso||'';}
}
function renderBenchHistory(){
  const box=$('benchHistoryList'),meta=$('benchSavedMeta');
  if(!box||!meta)return;
  const w=benchSaved.filter(x=>x.outcome==='win').length;
  const d=benchSaved.filter(x=>x.outcome==='draw').length;
  const l=benchSaved.filter(x=>x.outcome==='loss').length;
  meta.textContent=benchSaved.length?`${benchSaved.length} game · ${w}M-${d}S-${l}K`:'0 game';
  box.replaceChildren();
  if(!benchSaved.length){
    const p=document.createElement('p');p.className='muted';p.textContent='Belum ada riwayat tersimpan.';box.append(p);return;
  }
  for(const item of benchSaved){
    const card=document.createElement('div');card.className='bench-item';
    const top=document.createElement('div');top.className='bench-item-top';
    const badge=document.createElement('span');badge.className='bench-badge '+(item.outcome||'draw');badge.textContent=item.tag||item.outcome||'—';
    const timeEl=document.createElement('span');timeEl.className='muted';timeEl.textContent=formatBenchTime(item.timestamp);
    top.append(badge,timeEl);
    const info=document.createElement('div');info.className='bench-item-meta';
    const cLbl=item.pawnColor==='b'?'Hitam':'Putih';
    const playerADisplay=item.playerALabel
      ?`${item.playerALabel} (${cLbl})`
      :`Pawn A (${item.pawnMode||'Seimbang'}, ${cLbl}${item.hybrid===false?' · No-Sentinel':''})`;
    const oppDisplay=(item.opponentType==='pawn'||isKnightType(item.opponentType))
      ?(item.oppLabel||`${item.sfEngine||'Pawn B'} (${item.oppMode||'Cepat'})`)
      :`${item.sfEngine||'Stockfish'} (${item.sfLimitStrength===false||item.sfElo==null?'Max':`Elo ${item.sfElo}`})`;
    const opPrefix=item.opening&&item.opening!=='Startpos'?`[${item.opening}] `:'';
    info.textContent=`${opPrefix}${playerADisplay} vs ${oppDisplay} · ${item.plies??0} ply · ${item.reason||''}`;
    const acts=document.createElement('div');acts.className='bench-item-actions';
    const btnPos=document.createElement('button');btnPos.type='button';btnPos.textContent='Muat Posisi';
    btnPos.onclick=()=>{
      if(!ready||busy||pending||sfBusy||bench.active||!item.finalFen)return;
      mode='analysis';auto=false;clear();pending=true;send('fen',{fen:item.finalFen});controls();
      $('benchInfo').textContent='Posisi akhir riwayat dimuat ke papan.';
    };
    const btnCopy=document.createElement('button');btnCopy.type='button';btnCopy.textContent='Salin Langkah';
    btnCopy.onclick=async()=>{
      const movesStr=(item.moves||[]).map((m,i)=>(i%2?'':`${i/2+1}. `)+m).join(' ');
      const text=`[${item.tag}] ${info.textContent}\nFEN: ${item.finalFen||''}\nMoves: ${movesStr}`;
      try{await navigator.clipboard.writeText(text);status('Riwayat & langkah disalin.');}catch{status('Gagal salin ke clipboard.');}
    };
    acts.append(btnPos,btnCopy);
    card.append(top,info,acts);
    box.append(card);
  }
}
async function loadBenchHistory(){
  try{
    const r=await fetch('/api/benchmark/history',{cache:'no-store'});
    if(r.ok){
      const d=await r.json();
      if(Array.isArray(d.items)){
        benchSaved=d.items;
        try{localStorage.setItem(BENCH_LS_KEY,JSON.stringify(benchSaved));}catch{}
        renderBenchHistory();
        return;
      }
    }
  }catch{}
  try{
    const cached=JSON.parse(localStorage.getItem(BENCH_LS_KEY)||'[]');
    if(Array.isArray(cached))benchSaved=cached;
  }catch{}
  renderBenchHistory();
}
async function saveBenchRecord(entry){
  const localItem={...entry,id:String(Date.now()),timestamp:new Date().toISOString()};
  benchSaved.unshift(localItem);
  try{localStorage.setItem(BENCH_LS_KEY,JSON.stringify(benchSaved.slice(0,500)));}catch{}
  renderBenchHistory();
  try{
    const r=await fetch('/api/benchmark/history',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(localItem)
    });
    if(r.ok){
      const d=await r.json();
      if(d.item&&benchSaved[0]?.id===localItem.id)benchSaved[0]=d.item;
      try{localStorage.setItem(BENCH_LS_KEY,JSON.stringify(benchSaved.slice(0,500)));}catch{}
      renderBenchHistory();
    }
  }catch{}
}
function exportBenchHistory(){
  const blob=new Blob([JSON.stringify(benchSaved,null,2)],{type:'application/json'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='pawn-benchmark-history.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
async function clearBenchHistory(){
  if(bench.active||sfBusy)return;
  if(!benchSaved.length)return;
  if(!confirm('Hapus semua riwayat benchmark yang tersimpan?'))return;
  benchSaved=[];
  try{localStorage.removeItem(BENCH_LS_KEY);}catch{}
  try{await fetch('/api/benchmark/history/clear',{method:'POST'});}catch{}
  renderBenchHistory();
  $('benchInfo').textContent='Semua riwayat tersimpan dihapus.';
}
initStockfishUi();
