// Pawn Turbo: freestanding C++20, compiled to wasm32. No external chess engine.
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif
using U=unsigned long long; using I=unsigned int; using S16=short; using I32=int; using I64=long long;
extern "C" void* memset(void* d,int v,unsigned long n){auto p=(unsigned char*)d;while(n--)*p++=v;return d;}
extern "C" void* memcpy(void* d,const void* s,unsigned long n){auto p=(unsigned char*)d;auto q=(const unsigned char*)s;while(n--)*p++=*q++;return d;}
static int mn(int a,int b){return a<b?a:b;} static int mx(int a,int b){return a>b?a:b;} static float absf(float x){return x<0?-x:x;}
static U bit(int s){return 1ULL<<s;} static int pop(U &x){int s=__builtin_ctzll(x);x&=x-1;return s;} static int cnt(U x){return __builtin_popcountll(x);} static int ab(int x){return x<0?-x:x;}
struct Pos {U b[12]; int turn,castle,ep,half,full;};
static U knight[64],king[64],pawn[2][64],rays[8][64]; static bool initialized; static const int dr[8]={1,-1,0,0,1,1,-1,-1},df[8]={0,0,1,-1,1,-1,1,-1};
static void init(){if(initialized)return;initialized=true;for(int s=0;s<64;s++){for(int t=0;t<64;t++){int r=t/8-s/8,f=t%8-s%8;if(ab(r)*ab(f)==2)knight[s]|=bit(t);if((r||f)&&ab(r)<=1&&ab(f)<=1)king[s]|=bit(t);if(ab(f)==1&&r==1)pawn[0][s]|=bit(t);if(ab(f)==1&&r==-1)pawn[1][s]|=bit(t);}for(int d=0;d<8;d++){int r=s/8+dr[d],f=s%8+df[d];while(r>=0&&r<8&&f>=0&&f<8){rays[d][s]|=bit(r*8+f);r+=dr[d];f+=df[d];}}}}
static U occ(const Pos&p,int c){U o=0;for(int k=0;k<6;k++)o|=p.b[c*6+k];return o;} static int piece(const Pos&p,int s){for(int k=0;k<12;k++)if(p.b[k]&bit(s))return k;return -1;}
static U ray(int s,U o,int start,int end){U a=0;for(int d=start;d<end;d++){U r=rays[d][s],hit=r&o;if(hit){int t=(dr[d]*8+df[d]>0)?__builtin_ctzll(hit):63-__builtin_clzll(hit);r^=rays[d][t];}a|=r;}return a;}
static bool attacked(const Pos&p,int s,int c){U o=occ(p,0)|occ(p,1);int k=c*6;return (pawn[1-c][s]&p.b[k])||(knight[s]&p.b[k+1])||(king[s]&p.b[k+5])||(ray(s,o,0,4)&(p.b[k+3]|p.b[k+4]))||(ray(s,o,4,8)&(p.b[k+2]|p.b[k+4]));}
static bool check(const Pos&p,int c){return !p.b[c*6+5]||attacked(p,__builtin_ctzll(p.b[c*6+5]),1-c);}
// Move bits: from 0..5, to 6..11, promotion 12..14 (1=N,2=B,3=R,4=Q).
static int mv(int a,int b,int pr=0){return a|(b<<6)|(pr<<12);} static int from(int m){return m&63;} static int to(int m){return (m>>6)&63;} static int promo(int m){return (m>>12)&7;}
static void rights(Pos&p,int s){if(s==0)p.castle&=~2;if(s==7)p.castle&=~1;if(s==56)p.castle&=~8;if(s==63)p.castle&=~4;}
static Pos play(Pos p,int m){int a=from(m),b=to(m),k=piece(p,a),v=piece(p,b),c=p.turn,base=c*6;int ep=p.ep;p.ep=-1;p.half++;if(k%6==0||v>=0)p.half=0;if(v>=0){p.b[v]&=~bit(b);rights(p,b);}p.b[k]&=~bit(a);p.b[base+(promo(m)?promo(m):k%6)]|=bit(b);if(k%6==0){if(b==ep&&v<0&&a%8!=b%8)p.b[(1-c)*6]&=~bit(b+(c?8:-8));if(ab(b-a)==16)p.ep=(a+b)/2;}if(k%6==5){p.castle&=c?3:12;if(ab(b-a)==2){int rf=b>a?a+3:a-4,rt=b>a?a+1:a-1;p.b[base+3]&=~bit(rf);p.b[base+3]|=bit(rt);}}if(k%6==3)rights(p,a);p.turn=1-c;p.full+=c;return p;}
static void add(const Pos&p,int*out,int&n,int a,int b,bool pn=false){if(p.b[(1-p.turn)*6+5]&bit(b))return;if(pn&&(b/8==0||b/8==7)){for(int q=1;q<=4;q++){int m=mv(a,b,q);if(!check(play(p,m),p.turn))out[n++]=m;}}else{int m=mv(a,b);if(!check(play(p,m),p.turn))out[n++]=m;}}
static int gen(const Pos&p,int*out){int n=0,c=p.turn,k=c*6;U own=occ(p,c),enemy=occ(p,1-c),o=own|enemy;for(int t=0;t<6;t++){U bb=p.b[k+t];while(bb){int s=pop(bb);if(t==0){int step=c?-8:8,b=s+step;if(b>=0&&b<64&&!(o&bit(b))){add(p,out,n,s,b,true);if(s/8==(c?6:1)&&!(o&bit(b+step)))add(p,out,n,s,b+step,true);}U a=pawn[c][s]&enemy;if(p.ep>=0&&(pawn[c][s]&bit(p.ep))&&(p.b[(1-c)*6]&bit(p.ep-step)))a|=bit(p.ep);while(a)add(p,out,n,s,pop(a),true);}else{U a=(t==1?knight[s]:t==5?king[s]:t==2?ray(s,o,4,8):t==3?ray(s,o,0,4):ray(s,o,0,8))&~own;while(a)add(p,out,n,s,pop(a));if(t==5&&s==(c?60:4)&&!check(p,c)){int mask=c?4:1;if((p.castle&mask)&&(p.b[k+3]&bit(s+3))&&!(o&(bit(s+1)|bit(s+2)))&&!attacked(p,s+1,1-c))add(p,out,n,s,s+2);if((p.castle&(mask*2))&&(p.b[k+3]&bit(s-4))&&!(o&(bit(s-1)|bit(s-2)|bit(s-3)))&&!attacked(p,s-1,1-c))add(p,out,n,s,s-2);}}}}return n;}
static bool dead(const Pos&p){if(p.b[0]|p.b[3]|p.b[4]|p.b[6]|p.b[9]|p.b[10])return false;U b=p.b[2]|p.b[8],n=p.b[1]|p.b[7];if(cnt(b|n)<=1)return true;return !n&&(!(b&0x55aa55aa55aa55aaULL)||!(b&0xaa55aa55aa55aa55ULL));}
static U mix(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static U hash(const Pos&p){U h=0;for(int k=0;k<12;k++)h^=mix(p.b[k]+0x9e3779b97f4a7c15ULL*(k+1));int ep=-1;if(p.ep>=0){U b=p.b[p.turn*6]&pawn[1-p.turn][p.ep];while(b){int s=pop(b);if(!check(play(p,mv(s,p.ep)),p.turn)){ep=p.ep;break;}}}return h^mix(1234567+p.castle+16*p.turn+32*(ep+1));}
static Pos game; static U history[2048];static int hn;static Pos saved[2048];static int gameMoves[256],gameN;static char text[256];static int mapping[32768];
static int canon(int m,int c){int a=from(m),b=to(m),pr=promo(m);if(c){a^=56;b^=56;}return mv(a,b,pr==4?0:pr);}
static void encode(const Pos&p,int reps,float*x){for(int i=0;i<1280;i++)x[i]=0;for(int k=0;k<12;k++){U b=p.b[(k/6==0?p.turn:1-p.turn)*6+k%6];while(b){int s=pop(b);x[k*64+(p.turn?s^56:s)]=1;}}for(int i=0;i<4;i++){int j=p.turn?(i^2):i;if(p.castle&(1<<j))for(int s=0;s<64;s++)x[(12+i)*64+s]=1;}if(p.ep>=0)x[1024+(p.turn?p.ep^56:p.ep)]=1;for(int s=0;s<64;s++){x[1088+s]=p.half/100.f;x[1152+s]=reps>=2;x[1216+s]=reps>=3;}}
static const char pcs[]="PNBRQKpnbrqk"; static const char startfen[]="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
static int parse(const char*s,Pos&p){p={};p.ep=-1;p.full=1;int rank=7,file=0;while(*s&&*s!=' '){char ch=*s++;if(ch=='/'){if(file!=8||rank==0)return 0;rank--;file=0;}else if(ch>='1'&&ch<='8'){file+=ch-'0';if(file>8)return 0;}else{int k=0;while(k<12&&pcs[k]!=ch)k++;if(k==12||file>=8)return 0;p.b[k]|=bit(rank*8+file++);}}if(rank!=0||file!=8||*s++!=' '||cnt(p.b[5])!=1||cnt(p.b[11])!=1)return 0;if(*s!='w'&&*s!='b')return 0;p.turn=*s++=='b';if(*s++!=' ')return 0;while(*s&&*s!=' '){char c=*s++;if(c=='K')p.castle|=1;else if(c=='Q')p.castle|=2;else if(c=='k')p.castle|=4;else if(c=='q')p.castle|=8;else if(c!='-')return 0;}if(*s++!=' ')return 0;if(*s=='-')s++;else{if(s[0]<'a'||s[0]>'h'||s[1]!=(p.turn?'3':'6'))return 0;p.ep=s[0]-'a'+8*(s[1]-'1');s+=2;if(piece(p,p.ep)>=0||piece(p,p.ep+(p.turn?8:-8))!=(1-p.turn)*6)return 0;}if(*s==' '){s++;while(*s>='0'&&*s<='9')p.half=mn(10000,p.half*10+*s++-'0');if(*s==' '){s++;p.full=0;while(*s>='0'&&*s<='9')p.full=mn(10000,p.full*10+*s++-'0');}}if((p.b[0]|p.b[6])&0xff000000000000ffULL)return 0;return !check(p,1-p.turn);}
static void num(char*&s,int n){char tmp[12];int i=0;do{tmp[i++]=char('0'+n%10);n/=10;}while(n);while(i)*s++=tmp[--i];}
static int repetitions(const Pos&p){U h=hash(p);int r=0;for(int i=0;i<hn;i++)r+=history[i]==h;return r;}
// Tree edges are contiguous child nodes. All values are [-1,+1] in node side-to-move perspective.
constexpr int MAXN=500000, BMAX=16, MAXDEPTH=160;
struct Node{int first,count,n,flight,move,parent;float w,prior,initial;int solved;}; // solved: -1 loss, 0 unknown, 1 win, 2 draw
static Node tree[MAXN];static int used,root;static int simulations,nncalls,maxdepth;static float cpuct=1.65f,blend=.12f;static bool guard=true;static float inputs[BMAX*1280],policies[BMAX*1858],values[BMAX];static int paths[BMAX][MAXDEPTH],lens[BMAX],leafMoves[BMAX][256],leafN[BMAX],batchN;static Pos leafPos[BMAX];static int legalIndices[BMAX*257];static int stats[256*4];static float statFloats[256*3];static int blocked[256],immediateMate[256];static int rootMoves[256],rootN,forcedMove,forcedDistance;static unsigned char forbiddenMap[32768];
static int newnode(int m,int par,float prior){if(used>=MAXN)return 0;int id=used++;tree[id]={-1,0,0,0,m,par,0,prior,0,0};return id;}
static void resetTree(){forcedMove=forcedDistance=0;used=1;root=newnode(0,0,1);simulations=nncalls=maxdepth=0;batchN=0;}
static int material(const Pos&p){static const int val[]={100,320,330,500,900,0};int v=0;for(int k=0;k<6;k++)v+=(cnt(p.b[p.turn*6+k])-cnt(p.b[(1-p.turn)*6+k]))*val[k];return v;}

// ---------------------------------------------------------------------------
// Knight-NNUE (KNNUE001) int16 Perspective NNUE with Incremental Accumulator
// Topology: (8 king buckets x 768 -> 512) x 2 -> SCReLU -> 1 x 8 output buckets
// ---------------------------------------------------------------------------
constexpr int NNUE_KB=8, NNUE_INP=768, NNUE_HID=512, NNUE_OB=8;
constexpr int NNUE_QA=255, NNUE_QB=64, NNUE_SCALE=400;
constexpr int NNUE_EXPECTED_BYTES=40+(NNUE_KB*NNUE_INP*NNUE_HID*2)+(NNUE_HID*2)+(NNUE_OB*NNUE_HID*2*2)+(NNUE_OB*4);
alignas(16) static unsigned char nnueRaw[NNUE_EXPECTED_BYTES+16];
static unsigned char* nnueBuf=nnueRaw+8; // nnueBuf + 40 is 16-byte aligned!
static const S16* nnueFtW=nullptr;
static const S16* nnueFtB=nullptr;
static const S16* nnueOutW=nullptr;
static const I32* nnueOutB=nullptr;
static bool nnueLoaded=false;

struct NnueAcc {
 alignas(16) S16 s[2][NNUE_HID]; // s[0]=White perspective, s[1]=Black perspective
 int bucket[2];
 int mirror[2];
};

static NnueAcc auditAccStack[20];
static NnueAcc qAccStack[16];

static int nnueBucket(int ksq_c){int r=ksq_c>>3,f=ksq_c&7,mf=f<4?f:7-f;return (r>>1)*2+(mf>>1);}
static int nnueMirror(int ksq_c){return (ksq_c&7)>=4?7:0;}
static int nnueFeat(int persp,int piece_idx,int sq,int mirror){int side=(piece_idx/6)==persp?0:1,pt=piece_idx%6,sq_c=sq^(persp?56:0)^mirror;return (side*6+pt)*64+sq_c;}

static void nnueVecAdd(S16* dst,const S16* row){
#if defined(__wasm_simd128__)
 for(int i=0;i<NNUE_HID;i+=8){v128_t a=wasm_v128_load(dst+i),b=wasm_v128_load(row+i);wasm_v128_store(dst+i,wasm_i16x8_add(a,b));}
#else
 for(int i=0;i<NNUE_HID;i++)dst[i]=S16(dst[i]+row[i]);
#endif
}
static void nnueVecSub(S16* dst,const S16* row){
#if defined(__wasm_simd128__)
 for(int i=0;i<NNUE_HID;i+=8){v128_t a=wasm_v128_load(dst+i),b=wasm_v128_load(row+i);wasm_v128_store(dst+i,wasm_i16x8_sub(a,b));}
#else
 for(int i=0;i<NNUE_HID;i++)dst[i]=S16(dst[i]-row[i]);
#endif
}

static void nnueRefreshPersp(NnueAcc& acc,const Pos& p,int persp){
 int ksq=__builtin_ctzll(p.b[persp*6+5]);
 int ksq_c=ksq^(persp?56:0);
 int b=nnueBucket(ksq_c), mir=nnueMirror(ksq_c);
 acc.bucket[persp]=b; acc.mirror[persp]=mir;
 memcpy(acc.s[persp],nnueFtB,NNUE_HID*2);
 const S16* wBase=nnueFtW+(b*NNUE_INP*NNUE_HID);
 for(int k=0;k<12;k++){
  U bb=p.b[k];
  while(bb){
   int s=pop(bb);
   nnueVecAdd(acc.s[persp],wBase+nnueFeat(persp,k,s,mir)*NNUE_HID);
  }
 }
}

static void nnueRefresh(NnueAcc& acc,const Pos& p){
 if(!nnueLoaded)return;
 nnueRefreshPersp(acc,p,0);
 nnueRefreshPersp(acc,p,1);
}

static void nnueUpdate(const NnueAcc& par,NnueAcc& ch,const Pos& p,const Pos& q,int m){
 if(!nnueLoaded)return;
 int a=from(m),b=to(m),k=piece(p,a),v=piece(p,b),c=p.turn,base=c*6,pr=promo(m);
 bool isEp=(k%6==0&&b==p.ep&&v<0&&a%8!=b%8);
 int epSq=b+(c?8:-8), epP=(1-c)*6;
 bool isCastle=(k%6==5&&ab(b-a)==2);
 int rf=b>a?a+3:a-4, rt=b>a?a+1:a-1, rookP=base+3;
 int placed=pr?(base+pr):k;

 for(int persp=0;persp<2;persp++){
  int ksq_q=__builtin_ctzll(q.b[persp*6+5]);
  int ksq_c=ksq_q^(persp?56:0);
  int nb=nnueBucket(ksq_c), nmir=nnueMirror(ksq_c);
  if(k==persp*6+5&&(nb!=par.bucket[persp]||nmir!=par.mirror[persp])){
   nnueRefreshPersp(ch,q,persp);
   continue;
  }
  ch.bucket[persp]=par.bucket[persp];
  ch.mirror[persp]=par.mirror[persp];
  memcpy(ch.s[persp],par.s[persp],NNUE_HID*2);
  int mir=ch.mirror[persp];
  const S16* wBase=nnueFtW+(ch.bucket[persp]*NNUE_INP*NNUE_HID);
  nnueVecSub(ch.s[persp],wBase+nnueFeat(persp,k,a,mir)*NNUE_HID);
  if(v>=0)nnueVecSub(ch.s[persp],wBase+nnueFeat(persp,v,b,mir)*NNUE_HID);
  if(isEp)nnueVecSub(ch.s[persp],wBase+nnueFeat(persp,epP,epSq,mir)*NNUE_HID);
  nnueVecAdd(ch.s[persp],wBase+nnueFeat(persp,placed,b,mir)*NNUE_HID);
  if(isCastle){
   nnueVecSub(ch.s[persp],wBase+nnueFeat(persp,rookP,rf,mir)*NNUE_HID);
   nnueVecAdd(ch.s[persp],wBase+nnueFeat(persp,rookP,rt,mir)*NNUE_HID);
  }
 }
}

static int nnueEvalAcc(const Pos& p,const NnueAcc& acc){
 int total=cnt(occ(p,0)|occ(p,1));
 int ob=mn(NNUE_OB-1,mx(0,(total-2)/4));
 const S16* stm=acc.s[p.turn];
 const S16* nstm=acc.s[1-p.turn];
 const S16* ow=nnueOutW+(ob*NNUE_HID*2);
 I64 sum=nnueOutB[ob];
 for(int i=0;i<NNUE_HID;i++){
  int v=stm[i]; if(v<0)v=0; else if(v>NNUE_QA)v=NNUE_QA;
  sum+=I64(v*v)*I64(ow[i]);
 }
 for(int i=0;i<NNUE_HID;i++){
  int v=nstm[i]; if(v<0)v=0; else if(v>NNUE_QA)v=NNUE_QA;
  sum+=I64(v*v)*I64(ow[NNUE_HID+i]);
 }
 return int((sum*I64(NNUE_SCALE))/(I64(NNUE_QA)*I64(NNUE_QA)*I64(NNUE_QB)));
}

static int qsearch(const Pos&p,int alpha,int beta,int depth,int&budget,int qply=0){int m[256],n=gen(p,m);if(!n)return check(p,p.turn)?-30000-depth:0;if(p.half>=100||dead(p))return 0;bool chk=check(p,p.turn);int v=nnueLoaded?nnueEvalAcc(p,qAccStack[qply]):material(p);if(depth<=0||--budget<=0||qply>=14)return v;if(!chk){if(v>=beta)return v;if(v>alpha)alpha=v;}for(int i=0;i<n&&budget>0;i++){int x=m[i];if(!chk&&piece(p,to(x))<0&&!promo(x)&&!(to(x)==p.ep&&piece(p,from(x))%6==0))continue;Pos q=play(p,x);if(nnueLoaded)nnueUpdate(qAccStack[qply],qAccStack[qply+1],p,q,x);int s=-qsearch(q,-beta,-alpha,depth-1,budget,qply+1);if(s>=beta)return s;if(s>alpha)alpha=s;}return alpha;}
static void solve(int id){Node &n=tree[id];if(n.solved||n.first<0||!n.count)return;bool all=true,draw=false;for(int j=0;j<n.count;j++){int s=tree[n.first+j].solved;if(s==-1){n.solved=1;return;}if(!s)all=false;if(s==2)draw=true;}if(all)n.solved=draw?2:-1;}
static void backup(int*path,int len,float v,bool reserved){for(int i=len-1;i>=0;i--){Node &n=tree[path[i]];if(reserved)n.flight--;n.n++;n.w+=v;solve(path[i]);v=-v;}simulations++;if(len>maxdepth)maxdepth=len;}
static float solvedValue(int s){return s==2?0:float(s);}
static int result(const Pos&p,int n,int reps){if(!n)return check(p,p.turn)?-1:2;if(p.half>=100||reps>=3||dead(p))return 2;return 0;}
static bool mateReply(const Pos&p){int a[256],b[256],n=gen(p,a);for(int i=0;i<n;i++){Pos q=play(p,a[i]);if(check(q,q.turn)&&!gen(q,b))return true;}return false;}
static bool mateTwo(const Pos&q,int&budget){int a[256],b[256],n=gen(q,a);if(!n||q.half>=100||dead(q)||repetitions(q)>=2)return false;U qh=hash(q);for(int i=0;i<n;i++){if(budget--<=0)return false;Pos r=play(q,a[i]);if(r.half>=100||dead(r)||repetitions(r)+(hash(r)==qh)>=2)return false;int z=gen(r,b);bool mate=false;for(int j=0;j<z;j++){if(budget--<=0)return false;Pos t=play(r,b[j]);if(check(t,t.turn)){int replies[256];if(!gen(t,replies)){mate=true;break;}}}if(!mate)return false;}return true;}
static void setupRoot(){rootN=gen(game,rootMoves);forcedMove=forcedDistance=0;memset(forbiddenMap,0,sizeof(forbiddenMap));for(int i=0;i<rootN;i++){blocked[i]=0;immediateMate[i]=0;Pos q=play(game,rootMoves[i]);int replies[256];if(check(q,q.turn)&&!gen(q,replies)){forcedMove=rootMoves[i];forcedDistance=1;immediateMate[i]=1;return;}}if(!guard)return;int budget=6000;bool sparse=cnt(occ(game,0)|occ(game,1))<=12;for(int i=0;i<rootN&&budget>0;i++){Pos q=play(game,rootMoves[i]);if((sparse||check(q,q.turn))&&mateTwo(q,budget)){forcedMove=rootMoves[i];forcedDistance=2;return;}}bool safe=false;for(int i=0;i<rootN;i++){Pos q=play(game,rootMoves[i]);blocked[i]=q.half<100&&!dead(q)&&repetitions(q)<2&&mateReply(q);if(!blocked[i])safe=true;}if(safe)for(int i=0;i<rootN;i++)if(blocked[i])forbiddenMap[rootMoves[i]]=1;}
static bool forbidden(int m){return forbiddenMap[m]!=0;}

// Independent root verifier: classical negamax + capture/check-evasion quiescence.
// Scores are heuristics in centipawns; only mate terminals are exact.
static float auditPenalty[32768];static int auditScores[256],auditTemp[256],auditRows[256*3],auditDepth,auditIndex,auditLevel,auditNodes,auditFailed;
static int auditChoice,auditOriginal,auditGap,auditRejected;
static const int tv[6]={100,320,330,500,900,20000};
static int staticEval(const Pos&p){int v=material(p);for(int c=0;c<2;c++){int sign=c==p.turn?1:-1;int bishops=cnt(p.b[c*6+2]);if(bishops>=2)v+=sign*22;for(int t=0;t<5;t++){U b=p.b[c*6+t];while(b){int sq=pop(b),r=c?7-sq/8:sq/8,f=sq%8;int center=14-ab(2*f-7)-ab(2*r-7);int bonus=t==0?5*r+center: t==1?4*center:t==2?2*center:t==3?2*r:center;v+=sign*bonus;}}}return v;}
static bool capture(const Pos&p,int m){return piece(p,to(m))>=0||(piece(p,from(m))%6==0&&to(m)==p.ep);}
static int orderScore(const Pos&p,int m){int a=piece(p,from(m)),b=piece(p,to(m));int v=b>=0?16*tv[b%6]-tv[a%6]:capture(p,m)?1500:0;if(promo(m))v+=10000+tv[promo(m)];return v;}
static int auditSearch(const Pos&p,int depth,int qd,int ply,int alpha,int beta,int&budget,bool&complete,U*line){
 if(--budget<0){complete=false;return 0;}auditNodes++;int moves[256],n=gen(p,moves);bool chk=check(p,p.turn);if(!n)return chk?-30000+ply:0;
 U h=hash(p);int reps=repetitions(p);for(int i=0;i<ply-1;i++)reps+=line[i]==h;if(p.half>=100||dead(p)||reps>=2)return 0; // current position is one additional occurrence
 int stand=nnueLoaded?nnueEvalAcc(p,auditAccStack[ply]):staticEval(p);
 if(ply>=14)return stand;line[ply-1]=h;
 bool quiet=depth<=0;if(quiet&&!chk){if(stand>=beta)return stand;if(stand>alpha)alpha=stand;if(qd<=0)return stand;}
 // Extend check evasions even at the quiescence horizon, within the global ply cap.
 int scores[256],k=0;for(int i=0;i<n;i++){int m=moves[i];if(quiet&&!chk&&!capture(p,m)&&!promo(m))continue;moves[k]=m;scores[k++]=orderScore(p,m);}if(!k)return stand;
 int best=quiet&&!chk?stand:-32000;for(int i=0;i<k;i++){int j=i;for(int z=i+1;z<k;z++)if(scores[z]>scores[j])j=z;int m=moves[j];moves[j]=moves[i];scores[j]=scores[i];Pos q=play(p,m);if(nnueLoaded)nnueUpdate(auditAccStack[ply],auditAccStack[ply+1],p,q,m);int v=-auditSearch(q,depth>0?depth-1:0,quiet?qd-1:qd,ply+1,-beta,-alpha,budget,complete,line);if(!complete)return 0;if(v>best)best=v;if(v>alpha)alpha=v;if(alpha>=beta)break;}return best;
}
static void auditReset(){auditDepth=-1;auditIndex=0;auditLevel=0;auditNodes=0;auditFailed=0;auditChoice=auditOriginal=auditGap=auditRejected=0;memset(auditPenalty,0,sizeof(auditPenalty));for(int i=0;i<rootN;i++)auditScores[i]=auditTemp[i]=0;if(nnueLoaded)nnueRefresh(auditAccStack[0],game);}
static int auditThreshold(){return auditDepth>=2?120:auditDepth==1?160:220;}
extern "C" {
int fen_ptr(){return (int)(unsigned long)text;} int moves_ptr(){return (int)(unsigned long)gameMoves;} int map_ptr(){return (int)(unsigned long)mapping;} int input_ptr(){return (int)(unsigned long)inputs;} int policy_ptr(){return (int)(unsigned long)policies;} int value_ptr(){return (int)(unsigned long)values;} int legal_indices_ptr(){return (int)(unsigned long)legalIndices;} int stats_ptr(){return (int)(unsigned long)stats;} int floats_ptr(){return (int)(unsigned long)statFloats;}
int set_fen(){init();Pos p;if(!parse(text,p))return 0;game=p;hn=1;history[0]=hash(game);resetTree();return 1;}
void new_game(){init();parse(startfen,game);hn=1;history[0]=hash(game);resetTree();}
int legal_moves(){return gameN=gen(game,gameMoves);} int turn(){return game.turn;} int status(){int m[256];return result(game,gen(game,m),repetitions(game));}
int get_fen(){char*s=text;for(int r=7;r>=0;r--){int empty=0;for(int f=0;f<8;f++){int k=piece(game,r*8+f);if(k<0)empty++;else{if(empty)*s++='0'+empty;empty=0;*s++=pcs[k];}}if(empty)*s++='0'+empty;if(r)*s++='/';}*s++=' ';*s++=game.turn?'b':'w';*s++=' ';if(!game.castle)*s++='-';else{const char*c="KQkq";for(int i=0;i<4;i++)if(game.castle&(1<<i))*s++=c[i];}*s++=' ';if(game.ep<0)*s++='-';else{*s++='a'+game.ep%8;*s++='1'+game.ep/8;}*s++=' ';num(s,game.half);*s++=' ';num(s,game.full);*s=0;return s-text;}
int make_move(int m){if(hn>=2048||status())return 0;int a[256],n=gen(game,a),ok=0;for(int i=0;i<n;i++)if(a[i]==m)ok=1;if(!ok)return 0;int next=0;Node &r=tree[root];if(r.first>=0)for(int j=0;j<r.count;j++)if(tree[r.first+j].move==m)next=r.first+j;saved[hn-1]=game;game=play(game,m);history[hn++]=hash(game);if(next&&used<MAXN*3/4){root=next;forcedMove=forcedDistance=0;tree[root].parent=0;simulations=nncalls=maxdepth=0;batchN=0;}else resetTree();return 1;}
int undo(){if(hn<=1)return 0;game=saved[--hn-1];resetTree();return 1;}
void search_start(float c,float b,int g){if(absf(blend-b)>.0001f||guard!=(g!=0))resetTree();cpuct=c;blend=b;guard=g!=0;batchN=0;simulations=nncalls=maxdepth=0;if(used>MAXN*3/4)resetTree();setupRoot();auditReset();}
int prepare(int wanted){batchN=0;if(forcedMove)return 0;wanted=mn(BMAX,mx(1,wanted));for(int attempt=0;attempt<wanted*4&&batchN<wanted;attempt++){if(tree[root].solved||used>MAXN-512)break;int slot=batchN,id=root,len=1;Pos p=game;U local[MAXDEPTH];local[0]=hash(p);paths[slot][0]=id;bool stuck=false;while(tree[id].first>=0&&tree[id].count&&len<MAXDEPTH){Node &r=tree[id];float best=-1e30f;int chosen=0;float sn=__builtin_sqrtf(float(mx(1,r.n+r.flight)));for(int j=0;j<r.count;j++){int ch=r.first+j;Node &n=tree[ch];if(id==root&&forbidden(n.move))continue;if(n.first<0&&n.flight&&!n.solved)continue;float q=n.solved?-solvedValue(n.solved):n.n?-n.w/n.n:r.initial-.18f;float score=q+cpuct*n.prior*sn/(1+n.n+n.flight)-.75f*n.flight/(1.f+n.n+n.flight);if(id==root&&!n.solved)score-=auditPenalty[n.move];if(n.solved==-1)score+=100;if(n.solved==1)score-=100;if(score>best){best=score;chosen=ch;}}if(!chosen){stuck=true;break;}p=play(p,tree[chosen].move);id=chosen;paths[slot][len]=id;local[len++]=hash(p);if(tree[id].solved)break;}if(stuck)break;if(tree[id].flight&&tree[id].first<0&&!tree[id].solved)break;int reps=0;U h=local[len-1];for(int i=0;i<hn;i++)reps+=history[i]==h;for(int i=1;i<len;i++)reps+=local[i]==h;int n=gen(p,leafMoves[slot]);int term=result(p,n,reps);if(term||tree[id].solved||len==MAXDEPTH){if(term)tree[id].solved=term;backup(paths[slot],len,term?solvedValue(term):tree[id].solved?solvedValue(tree[id].solved):0,false);continue;}legalIndices[slot*257]=n;for(int j=0;j<n;j++)legalIndices[slot*257+1+j]=mapping[canon(leafMoves[slot][j],p.turn)];leafN[slot]=n;leafPos[slot]=p;lens[slot]=len;encode(p,reps,inputs+slot*1280);for(int i=0;i<len;i++)tree[paths[slot][i]].flight++;batchN++;}return batchN;}
int commit(){for(int s=0;s<batchN;s++){int n=leafN[s];float sum=0;for(int j=0;j<n;j++){int idx=mapping[canon(leafMoves[s][j],leafPos[s].turn)];if(idx<0||idx>=1858)return -1;float pr=policies[s*1858+idx];if(!(pr>=0&&pr<=1))return -2;sum+=pr;}if(!(values[s]>=-1&&values[s]<=1)||!(sum>0))return -3;}for(int s=0;s<batchN;s++){int id=paths[s][lens[s]-1];Node &r=tree[id];int n=leafN[s];float sum=0;for(int j=0;j<n;j++)sum+=policies[s*1858+mapping[canon(leafMoves[s][j],leafPos[s].turn)]];if(r.first<0&&used+n<MAXN){r.first=used;r.count=n;for(int j=0;j<n;j++){int m=leafMoves[s][j],idx=mapping[canon(m,leafPos[s].turn)];float prior=.98f*policies[s*1858+idx]/sum+.02f/n;int child=newnode(m,id,prior);if(id==root)for(int z=0;z<rootN;z++)if(rootMoves[z]==m&&immediateMate[z])tree[child].solved=-1;}}float v=values[s];if(blend>0){int budget=160;if(nnueLoaded)nnueRefresh(qAccStack[0],leafPos[s]);int mat=qsearch(leafPos[s],-32000,32000,3,budget,0);float t=mat/(absf(float(mat))+600.f);v=(1-blend)*v+blend*t;}r.initial=v;backup(paths[s],lens[s],v,true);nncalls++;}batchN=0;return 0;}
void abort_batch(){for(int s=0;s<batchN;s++)for(int j=0;j<lens[s];j++)tree[paths[s][j]].flight--;batchN=0;}
int forced_distance(){return forcedDistance;} int search_done(){return forcedMove||tree[root].solved||used>MAXN-512;} int simulations_count(){return simulations;} int eval_count(){return nncalls;} int depth_count(){return maxdepth;} int node_count(){return used-1;}
int root_stats(){Node &r=tree[root];if(r.first<0)return 0;for(int j=0;j<r.count;j++){Node &n=tree[r.first+j];stats[j*4]=n.move;stats[j*4+1]=n.n;stats[j*4+2]=n.solved;stats[j*4+3]=forbidden(n.move);statFloats[j*3]=n.prior;statFloats[j*3+1]=n.solved?-solvedValue(n.solved):n.n?-n.w/n.n:r.initial;statFloats[j*3+2]=r.n?r.w/r.n:r.initial;}return r.count;}
int best_move(){if(forcedMove)return forcedMove;Node &r=tree[root];if(r.first<0){for(int i=0;i<rootN;i++)if(!forbidden(rootMoves[i]))return rootMoves[i];return rootN?rootMoves[0]:0;}float best=-1e30f;int m=0;for(int j=0;j<r.count;j++){Node&n=tree[r.first+j];if(forbidden(n.move))continue;float score=n.solved==-1?1e9f:n.solved==1?-1e8f+float(n.n):n.solved==2&&r.solved==2?1e8f+float(n.n):float(n.n)+n.prior; if(score>best){best=score;m=n.move;}}return m;}

// Process exactly one root candidate per call. Publish only a complete, equal-depth round.
// level 0: capture quiescence; level 1+: full opponent replies and deeper negamax.
int audit_step(int level,int budget){if(forcedMove||!guard||!rootN||level<0||level>6)return -1;if(level!=auditLevel){auditLevel=level;auditIndex=0;auditFailed=0;}if(auditIndex>=rootN)return 0;int i=auditIndex++;bool complete=true;U line[16]={};int b=mx(1,budget);Pos q=play(game,rootMoves[i]);if(nnueLoaded)nnueUpdate(auditAccStack[0],auditAccStack[1],game,q,rootMoves[i]);int v=forbidden(rootMoves[i])?-30000:-auditSearch(q,level,4,1,-32000,32000,b,complete,line);auditTemp[i]=v;if(!complete)auditFailed=1;if(auditIndex==rootN){if(!auditFailed){for(int j=0;j<rootN;j++)auditScores[j]=auditTemp[j];auditDepth=level;int top=-32000;for(int j=0;j<rootN;j++)if(!forbidden(rootMoves[j]))top=mx(top,auditScores[j]);for(int j=0;j<rootN;j++){int gap=top-auditScores[j];auditPenalty[rootMoves[j]]=gap>auditThreshold()?float(mn(600,gap))/1000.f:0;}return 0;}return -2;}return 1;}
int audit_depth(){return auditDepth;}int audit_nodes(){return auditNodes;}int audit_ptr(){return (int)(unsigned long)auditRows;}int audit_rows(){for(int i=0;i<rootN;i++){auditRows[3*i]=rootMoves[i];auditRows[3*i+1]=auditScores[i];auditRows[3*i+2]=forbidden(rootMoves[i]);}return rootN;}
int audited_best(){int original=best_move();auditOriginal=original;auditChoice=original;auditGap=auditRejected=0;if(forcedMove||!guard||auditDepth<0||!original)return original;Node &rt=tree[root];if(rt.solved==2)return original;if(rt.first>=0)for(int i=0;i<rt.count;i++)if(tree[rt.first+i].move==original&&tree[rt.first+i].solved==-1)return original;int maxScore=-32001,orig=-32001;for(int i=0;i<rootN;i++){if(rootMoves[i]==original)orig=auditScores[i];if(!forbidden(rootMoves[i])&&auditScores[i]>maxScore)maxScore=auditScores[i];}int threshold=auditThreshold();if(maxScore>=29000)threshold=0; // prefer fastest proven mate found by verifier
 if(maxScore<-29000)threshold=0; // delay forced loss when all are losing
 for(int i=0;i<rootN;i++)if(!forbidden(rootMoves[i])&&maxScore-auditScores[i]>threshold)auditRejected++;
 if(orig>=maxScore-threshold&&!forbidden(original))return original;
 int choice=0;float rank=-1e30f;Node&r=tree[root];for(int i=0;i<rootN;i++){int m=rootMoves[i];if(forbidden(m)||auditScores[i]<maxScore-threshold)continue;float score=float(auditScores[i])*.001f; if(r.first>=0)for(int j=0;j<r.count;j++){Node&n=tree[r.first+j];if(n.move==m){score+=n.n?10.f+__builtin_sqrtf(float(n.n))+2.f*(-n.w/n.n):n.prior; if(n.solved==1)score-=100000.f;if(n.solved==-1)score+=100000.f;break;}}if(score>rank){rank=score;choice=m;}}
 if(choice){auditChoice=choice;auditGap=maxScore-orig;}return auditChoice;}
int audit_original(){return auditOriginal;}int audit_gap(){return auditGap;}int audit_rejected(){return auditRejected;}
int encode_game(){encode(game,repetitions(game),inputs);return 1280;}
int perft_inner(const Pos&p,int d){if(!d)return 1;int m[256],n=gen(p,m);if(d==1)return n;int s=0;for(int i=0;i<n;i++)s+=perft_inner(play(p,m[i]),d-1);return s;}
int nnue_ptr(){return (int)(unsigned long)nnueBuf;}
int nnue_max_bytes(){return NNUE_EXPECTED_BYTES;}
int nnue_ready(){return nnueLoaded?1:0;}
int nnue_load(int len){
 nnueLoaded=false;
 if(len!=NNUE_EXPECTED_BYTES)return 0;
 const char magic[8]={'K','N','N','U','E','0','0','1'};
 for(int i=0;i<8;i++)if(nnueBuf[i]!=magic[i])return 0;
 const I* h=(const I*)(nnueBuf+8);
 if(h[0]!=NNUE_KB||h[1]!=NNUE_INP||h[2]!=NNUE_HID||h[3]!=NNUE_OB||h[4]!=NNUE_QA||h[5]!=NNUE_QB||h[6]!=NNUE_SCALE)return 0;
 unsigned long off=40;
 nnueFtW=(const S16*)(nnueBuf+off); off+=NNUE_KB*NNUE_INP*NNUE_HID*2;
 nnueFtB=(const S16*)(nnueBuf+off); off+=NNUE_HID*2;
 nnueOutW=(const S16*)(nnueBuf+off); off+=NNUE_OB*NNUE_HID*2*2;
 nnueOutB=(const I32*)(nnueBuf+off);
 nnueLoaded=true;
 return 1;
}
int nnue_eval_game(){if(!nnueLoaded)return 0;nnueRefresh(auditAccStack[0],game);return nnueEvalAcc(game,auditAccStack[0]);}
// ---------------------------------------------------------------------------
// Knight-NNUE Standalone Search: PVS + TT + NMP + LMR + RFP + Killers/History
// Uses exact same incremental SIMD128 int16 NNUE accumulator!
// ---------------------------------------------------------------------------
constexpr int TT_SIZE=131072, TT_MASK=TT_SIZE-1;
constexpr int TT_EXACT=1, TT_ALPHA=2, TT_BETA=3;
constexpr int K_MAXPLY=48;
struct TTEntry { U key; int score; int move; signed char depth; unsigned char flag; };
static TTEntry ttTable[TT_SIZE];
static int knightKillers[K_MAXPLY][2];
static int knightHist[2][64][64];
static NnueAcc knightAccStack[K_MAXPLY+2];
static int knightNodes=0, knightBestMove=0, knightBestCp=0, knightDepthDone=0, knightBudgetLeft=0;
static bool knightAborted=false;
static U knightLine[K_MAXPLY+2];
static int knightStaticHist[K_MAXPLY+2];
static int kCorr[2][4096];
static inline int kCorrIdx(const Pos& p){U h=mix(p.b[0]+0x9e3779b97f4a7c15ULL)^mix(p.b[6]+0xbf58476d1ce4e5b9ULL);return (int)(h&4095);}
static inline int kEvalCorr(const Pos& p,int raw){int v=raw+kCorr[p.turn][kCorrIdx(p)]/256;return v>28000?28000:(v<-28000?-28000:v);}
static inline void kCorrUpdate(const Pos& p,int depth,int diff){int idx=kCorrIdx(p);int w=depth*depth+2*depth+1;if(w>128)w=128;int val=diff*256;if(val>12000)val=12000;if(val<-12000)val=-12000;int& e=kCorr[p.turn][idx];e=(e*(256-w)+val*w)/256;}
static unsigned char knightLmr[64][64];
static bool knightLmrInit=false;
static int kIlog2(int x){int r=0;while(x>>=1)r++;return r;}
static void initKnightLmr(){if(knightLmrInit)return;knightLmrInit=true;for(int d=1;d<64;d++)for(int m=1;m<64;m++){int r=(kIlog2(d)*kIlog2(m))/4+(d>=3&&m>=3?1:0);knightLmr[d][m]=(unsigned char)(r>0?r:0);}}

static int scoreToTT(int s,int ply){if(s>29000)return s+ply;if(s<-29000)return s-ply;return s;}
static int scoreFromTT(int s,int ply){if(s>29000)return s-ply;if(s<-29000)return s+ply;return s;}
static bool hasNonPawn(const Pos& p,int c){return (p.b[c*6+1]|p.b[c*6+2]|p.b[c*6+3]|p.b[c*6+4])!=0;}
static Pos playNull(const Pos& p){Pos q=p;q.ep=-1;q.half++;q.turn=1-p.turn;return q;}

static int kMoveOrder(const Pos& p,int m,int ttMove,int ply){
 if(m==ttMove)return 2000000;
 int a=piece(p,from(m)),b=piece(p,to(m)),pr=promo(m);
 if(pr)return 200000+tv[pr]+(b>=0?tv[b%6]:0);
 if(b>=0)return 50000+16*tv[b%6]-tv[a%6];
 if(capture(p,m))return 50000+1500;
 if(ply<K_MAXPLY){
  if(m==knightKillers[ply][0])return 10000;
  if(m==knightKillers[ply][1])return 9000;
 }
 return knightHist[p.turn][from(m)][to(m)];
}

static int kQSearch(const Pos& p,int ply,int alpha,int beta,int qd){
 if(--knightBudgetLeft<=0){knightAborted=true;return 0;}
 knightNodes++;
 int moves[256],n=gen(p,moves);
 bool chk=check(p,p.turn);
 if(!n)return chk?-30000+ply:0;
 if(p.half>=100||dead(p))return 0;
 int stand=kEvalCorr(p,nnueLoaded?nnueEvalAcc(p,knightAccStack[ply]):staticEval(p));
 if(ply>=K_MAXPLY-2||qd<=0)return stand;
 if(!chk){
  if(stand>=beta)return stand;
  if(stand>alpha)alpha=stand;
 }
 int scores[256],k=0;
 for(int i=0;i<n;i++){
  int m=moves[i];
  if(!chk&&!capture(p,m)&&!promo(m))continue;
  moves[k]=m;
  scores[k++]=kMoveOrder(p,m,0,ply);
 }
 if(!k)return stand;
 int best=chk?-32000:stand;
 for(int i=0;i<k;i++){
  int j=i;for(int z=i+1;z<k;z++)if(scores[z]>scores[j])j=z;
  int m=moves[j];moves[j]=moves[i];scores[j]=scores[i];
  // Delta pruning for non-check captures
  if(!chk&&!promo(m)){
   int vp=piece(p,to(m));
   int gain=vp>=0?tv[vp%6]:100;
   if(stand+gain+180<alpha)continue;
  }
  Pos q=play(p,m);
  if(nnueLoaded)nnueUpdate(knightAccStack[ply],knightAccStack[ply+1],p,q,m);
  int v=-kQSearch(q,ply+1,-beta,-alpha,qd-1);
  if(knightAborted)return 0;
  if(v>best)best=v;
  if(v>alpha)alpha=v;
  if(alpha>=beta)break;
 }
 return best;
}

static int kSearch(const Pos& p,int depth,int ply,int alpha,int beta,bool allowNull){
 if(--knightBudgetLeft<=0){knightAborted=true;return 0;}
 if(ply>=K_MAXPLY-2)return kEvalCorr(p,nnueLoaded?nnueEvalAcc(p,knightAccStack[ply]):staticEval(p));
 bool isRoot=(ply==0);
 bool isPV=(beta-alpha>1);
 if(!isRoot){
  U h=hash(p);
  int reps=0;
  for(int i=0;i<hn-1;i++)if(history[i]==h)reps++;
  for(int i=0;i<ply;i++)if(knightLine[i]==h)reps++;
  if(p.half>=100||dead(p)||reps>=2)return 0;
  // Mate distance pruning
  alpha=mx(alpha,-30000+ply);
  beta=mn(beta,30000-ply-1);
  if(alpha>=beta)return alpha;
 }
 bool chk=check(p,p.turn);
 if(chk&&ply<K_MAXPLY-6)depth++; // Check extension!
 if(depth<=0)return kQSearch(p,ply,alpha,beta,9);

 knightNodes++;
 U h=hash(p);
 knightLine[ply]=h;

 int origAlpha=alpha;
 TTEntry& te=ttTable[h&TT_MASK];
 int ttMove=0;
 if(te.key==h&&te.flag){
  ttMove=te.move;
  if(!isRoot&&!isPV&&te.depth>=depth){
   int tscore=scoreFromTT(te.score,ply);
   if(te.flag==TT_EXACT)return tscore;
   if(te.flag==TT_ALPHA&&tscore<=alpha)return alpha;
   if(te.flag==TT_BETA&&tscore>=beta)return beta;
  }
 }

 static int rawVal=nnueLoaded?nnueEvalAcc(p,knightAccStack[ply]):staticEval(p);
 int staticVal=kEvalCorr(p,rawVal);
 knightStaticHist[ply]=staticVal;
 bool improving=(!chk&&ply>=2&&staticVal>knightStaticHist[ply-2]);

 // Internal Iterative Reduction (IIR)
 if(depth>=4&&!ttMove&&!chk)depth--;

 // Reverse Futility Pruning (RFP) up to depth 7
 if(!isRoot&&!isPV&&!chk&&depth<=7&&beta<29000&&alpha>-29000){
  int margin=(improving?65:95)*depth;
  if(staticVal-margin>=beta)return staticVal;
 }

 // Razoring at low depth
 if(!isRoot&&!isPV&&!chk&&depth<=2&&beta<29000&&alpha>-29000){
  if(staticVal+240*depth<alpha){
   int rv=kQSearch(p,ply,alpha,beta,6);
   if(knightAborted)return 0;
   if(rv<beta)return rv;
  }
 }

 // Null-Move Pruning (NMP) with eval-scaled reduction
 if(!isRoot&&!isPV&&allowNull&&!chk&&depth>=3&&staticVal>=beta&&hasNonPawn(p,p.turn)&&ply<K_MAXPLY-2){
  int extra=(staticVal-beta)/200;
  int R=3+depth/5+(extra>3?3:(extra<0?0:extra));
  Pos np=playNull(p);
  if(nnueLoaded)knightAccStack[ply+1]=knightAccStack[ply];
  int v=-kSearch(np,depth-1-R,ply+1,-beta,-beta+1,false);
  if(knightAborted)return 0;
  if(v>=beta&&v<29000)return beta;
 }

 int moves[256],n=gen(p,moves);
 if(!n)return chk?-30000+ply:0;

 int scores[256];
 for(int i=0;i<n;i++)scores[i]=kMoveOrder(p,moves[i],ttMove,ply);

 static const int kLmpBase[6]={0,5,9,14,21,30};
 int quietsTried[64],nQuiets=0;
 int best=-32000,bestM=0;
 for(int i=0;i<n;i++){
  int j=i;for(int z=i+1;z<n;z++)if(scores[z]>scores[j])j=z;
  int m=moves[j];moves[j]=moves[i];scores[j]=scores[i];
  if(isRoot&&forbidden(m))continue;
  if(!bestM)bestM=m;
  bool isQuiet=!capture(p,m)&&!promo(m);

  Pos q=play(p,m);
  bool givesChk=check(q,q.turn);

  // Pre-move LMP & Futility Pruning AFTER givesChk guard, BEFORE nnueUpdate()!
  if(!isRoot&&!isPV&&!chk&&!givesChk&&i>0&&isQuiet&&best>-29000){
   if(depth<=5){
    int lim=improving?kLmpBase[depth]:(kLmpBase[depth]*2/3+1);
    if(i>=lim)continue;
    if(staticVal+100+110*depth<=alpha)continue;
   }
  }

  if(nnueLoaded)nnueUpdate(knightAccStack[ply],knightAccStack[ply+1],p,q,m);

  int v;
  if(i==0){
   v=-kSearch(q,depth-1,ply+1,-beta,-alpha,true);
  }else{
   int red=0;
   if(depth>=3&&i>=3&&isQuiet&&!chk&&!givesChk){
    red=knightLmr[mn(63,depth)][mn(63,i)];
    if(isPV)red=mx(0,red-1);
    if(!improving)red++;
    red-=knightHist[p.turn][from(m)][to(m)]/5000;
    red=mn(depth-2,mx(0,red));
   }
   v=-kSearch(q,depth-1-red,ply+1,-alpha-1,-alpha,true);
   if(!knightAborted&&v>alpha&&red>0){
    v=-kSearch(q,depth-1,ply+1,-alpha-1,-alpha,true);
   }
   if(!knightAborted&&v>alpha&&v<beta){
    v=-kSearch(q,depth-1,ply+1,-beta,-alpha,true);
   }
  }
  if(knightAborted)return 0;
  if(v>best){
   best=v;bestM=m;
   if(v>alpha){
    alpha=v;
    if(alpha>=beta){
     if(isQuiet&&ply<K_MAXPLY){
      if(knightKillers[ply][0]!=m){knightKillers[ply][1]=knightKillers[ply][0];knightKillers[ply][0]=m;}
      int bonus=depth*depth*12;if(bonus>16384)bonus=16384;
      int& hs=knightHist[p.turn][from(m)][to(m)];
      int ah=hs<0?-hs:hs;
      hs+=bonus-(ah*bonus)/16384;
      for(int qi=0;qi<nQuiets;qi++){
       int qm=quietsTried[qi];
       int& qhs=knightHist[p.turn][from(qm)][to(qm)];
       int mal=bonus/2,aq=qhs<0?-qhs:qhs;
       qhs-=mal-(aq*mal)/16384;
       if(qhs<-16384)qhs=-16384;
      }
     }
     break;
    }
   }
  }
  if(isQuiet&&nQuiets<64)quietsTried[nQuiets++]=m;
 }

 unsigned char nflag=(unsigned char)(best<=origAlpha?TT_ALPHA:best>=beta?TT_BETA:TT_EXACT);
 if(te.key!=h||!te.flag||depth>=te.depth||nflag==TT_EXACT){
  te.key=h;
  te.move=bestM;
  te.depth=(signed char)depth;
  te.score=scoreToTT(best,ply);
  te.flag=nflag;
 }
 if(!chk&&best>-28000&&best<28000&&(!bestM||!capture(p,bestM))){
  if(nflag==TT_EXACT||(nflag==TT_BETA&&best>staticVal)||(nflag==TT_ALPHA&&best<staticVal)){
   kCorrUpdate(p,depth,best-rawVal);
  }
 }
 if(isRoot){if(bestM){knightBestMove=bestM;knightBestCp=best;}}
 return best;
}

void knight_tt_clear(){memset(ttTable,0,sizeof(ttTable));memset(knightHist,0,sizeof(knightHist));memset(kCorr,0,sizeof(kCorr));}
void knight_prepare(){initKnightLmr();if(hn<=1)knight_tt_clear();bool old=guard;guard=true;setupRoot();guard=old;auditReset();knightNodes=0;knightDepthDone=0;knightBestMove=rootN?rootMoves[0]:0;knightBestCp=0;memset(knightKillers,0,sizeof(knightKillers));for(int c=0;c<2;c++)for(int a=0;a<64;a++)for(int b=0;b<64;b++)knightHist[c][a][b]>>=1;if(nnueLoaded)nnueRefresh(knightAccStack[0],game);}
int knight_iter_depth(int depth,int budget){
 if(forcedMove||!rootN||depth<1||depth>K_MAXPLY-6)return 0;
 knightBudgetLeft=mx(100,budget);
 knightAborted=false;
 int prevBest=knightBestMove,prevCp=knightBestCp;
 int alpha=-32000,beta=32000;
 if(depth>=4&&prevCp>-28000&&prevCp<28000){alpha=prevCp-65;beta=prevCp+65;}
 int v=kSearch(game,depth,0,alpha,beta,true);
 if(!knightAborted&&(v<=alpha||v>=beta)){
  knightBudgetLeft=mx(knightBudgetLeft,budget);
  v=kSearch(game,depth,0,-32000,32000,true);
 }
 if(knightAborted){knightBestMove=prevBest;knightBestCp=prevCp;return 0;}
 knightDepthDone=depth;
 // Sync root row scores from TT / best for UI display
 for(int i=0;i<rootN;i++){
  Pos q=play(game,rootMoves[i]);
  U h=hash(q);
  TTEntry& te=ttTable[h&TT_MASK];
  if(rootMoves[i]==knightBestMove)auditScores[i]=knightBestCp;
  else if(te.key==h&&te.flag)auditScores[i]=-scoreFromTT(te.score,1);
  else if(nnueLoaded){nnueUpdate(knightAccStack[0],knightAccStack[1],game,q,rootMoves[i]);auditScores[i]=-nnueEvalAcc(q,knightAccStack[1]);}
  else auditScores[i]=0;
 }
 auditDepth=depth-1;
 return 1;
}
int knight_step(int level,int budget){bool old=guard;guard=true;int r=audit_step(level,budget);guard=old;return r;}
int knight_pick_best(){if(forcedMove)return forcedMove;return knightBestMove?knightBestMove:(rootN?rootMoves[0]:0);}
int knight_best_cp(){return knightBestCp;}
int knight_nodes(){return knightNodes;}
int knight_depth_done(){return knightDepthDone;}
int perft(int d){return d>=0&&d<=5?perft_inner(game,d):-1;}
}
