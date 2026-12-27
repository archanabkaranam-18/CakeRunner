const $=s=>document.querySelector(s),cv=$('#c'),X=cv.getContext('2d');
const W=460,H=720,HY=250,BY=585,CX=230,LW=118,DT=1/60,TAU=Math.PI*2;
const P=z=>1/(1+z*.055),SY=z=>HY+(BY-HY)*P(z);
const GAD={cap:['🚁',5],shoe:['👟',4],mag:['🧲',7],shield:['🛡️',0]},GK=Object.keys(GAD);
function rng(s){return()=>(s=(s*1664525+1013904223)>>>0)/4294967296}

/* ---------- game logic (no drawing, so the AI can simulate it fast) ---------- */
class Game{
 constructor(seed){this.r=rng(seed);this.lane=1;this.jy=0;this.vy=0;this.sl=0;this.items=[];this.dist=0;this.cakes=0;this.chase=0;this.tick=0;this.gap=0;this.gad=null;this.fx={cap:0,shoe:0,mag:0};this.shield=false;this.slow=0;this.over=false;this.flash=0;this.pops=[];this.vis=false}
 score(){return Math.floor(this.dist)+this.cakes*10}
 speed(){const f=this.fx;return(22+Math.min(14,this.dist/150))*(f.shoe>0?1.5:1)*(this.slow>0?.6:1)}
 use(){const g=this.gad;if(!g)return;this.gad=null;if(g==='shield')this.shield=true;else this.fx[g]=GAD[g][1]}
 row(){const r=this.r,ks=[0,1,2].map(()=>{const v=r();return v<.35?'n':v<.55?'l':v<.75?'h':'b'});
  if(ks.every(k=>k==='b'))ks[r()*3|0]='n';
  ks.forEach((k,l)=>{if(k!=='n')this.items.push({t:'o'+k,lane:l,z:100})});
  const free=[0,1,2].filter(l=>ks[l]==='n');
  if(free.length&&r()<.85){const l=free[r()*free.length|0];for(let i=0;i<4;i++)this.items.push({t:'cake',lane:l,z:100+i*2.5})}
  if(free.length&&r()<.12){const l=free[r()*free.length|0];this.items.push({t:'gad',g:GK[r()*4|0],lane:l,z:112})}
  this.gap=Math.max(13,24-this.dist/250)+r()*8}
 step(a){if(this.over)return;const f=this.fx;
  if(a.move)this.lane=Math.max(0,Math.min(2,this.lane+a.move));
  if(a.jump&&this.jy===0&&f.cap<=0)this.vy=11;
  if(a.slide){this.sl=.6;if(this.jy>0)this.vy=-16}
  if(a.use)this.use();
  if(this.jy>0||this.vy>0){this.vy-=34*DT;this.jy=Math.max(0,this.jy+this.vy*DT);if(!this.jy)this.vy=0}
  this.sl=Math.max(0,this.sl-DT);for(const k in f)f[k]=Math.max(0,f[k]-DT);
  const v=this.speed(),inv=f.cap>0||f.shoe>0;
  this.slow=Math.max(0,this.slow-DT);this.flash=Math.max(0,this.flash-DT);this.dist+=v*DT;
  for(const it of this.items){
   if(it.t==='cake'&&f.mag>0&&it.z<18&&it.z>0){it.lane+=(this.lane-it.lane)*.15;it.z-=v*DT*.6}
   it.z-=v*DT;if(it.dead)continue;
   const same=Math.abs(it.lane-this.lane)<.35;
   if(it.t==='cake'){if(Math.abs(it.z)<1.3&&same){it.dead=1;this.cakes++;if(this.vis)this.pops.push({txt:'+10',l:it.lane,life:.6})}}
   else if(it.t==='gad'){if(Math.abs(it.z)<1.3&&same){it.dead=1;this.gad=it.g}}
   else if(it.z<.9&&it.z>-.9&&same){
    const safe=it.t==='ol'?this.jy>.9:it.t==='oh'?this.sl>0:false;
    if(inv){it.dead=1;if(this.vis)this.pops.push({txt:'Smash!',l:it.lane,life:.6})}
    else if(!safe){it.dead=1;this.flash=.4;if(this.shield)this.shield=false;else{this.chase+=.5;this.slow=1}}
   }
  }
  this.items=this.items.filter(i=>i.z>-3&&!i.dead);
  this.chase=Math.max(0,this.chase-.03*DT);if(this.chase>=1)this.over=true;
  this.gap-=v*DT;if(this.gap<=0)this.row();
  if(this.vis){this.pops.forEach(p=>p.life-=DT);this.pops=this.pops.filter(p=>p.life>0)}
  this.tick++}
 inputs(){const o=[];
  for(let l=0;l<3;l++){let d=1,t=0,c=1;
   for(const it of this.items){if(Math.abs(it.lane-l)>.4||it.dead||it.z<-.5)continue;const q=it.z/40;
    if(it.t[0]==='o'){if(q<d){d=q;t=it.t==='ol'?.33:it.t==='oh'?.66:1}}else if(it.t==='cake'&&q<c)c=q}
   o.push(Math.min(d,1),t,Math.min(c,1))}
  o.push(this.lane/2,this.jy>0?1:0,this.sl>0?1:0);return o}
}

/* ---------- the AI: a small neural network trained by neuroevolution ---------- */
const NI=12,NH=10,NO=5,B1=NI*NH,O2=B1+NH,B2=O2+NH*NO,NW=B2+NO;
function decide(w,g){
 const i=g.inputs(),h=[];
 for(let j=0;j<NH;j++){let s=w[B1+j];for(let a=0;a<NI;a++)s+=i[a]*w[j*NI+a];h.push(Math.tanh(s))}
 let b=0,bv=-9;
 for(let q=0;q<NO;q++){let s=w[B2+q];for(let j=0;j<NH;j++)s+=h[j]*w[O2+q*NH+j];if(s>bv){bv=s;b=q}}
 const a=b===1?{move:-1}:b===2?{move:1}:b===3?{jump:1}:b===4?{slide:1}:{};
 if(g.gad)a.use=1;return a}
function evalW(w,seeds,cap){let t=0;for(const sd of seeds){const g=new Game(sd);for(let n=0;!g.over&&n<cap;n++)g.step(n%5?{}:decide(w,g));t+=g.score()}return t/seeds.length}
const rw=()=>Array.from({length:NW},()=>Math.random()*2-1);
let pop=Array.from({length:30},rw),gens=0,hist=[],brain=null,training=false;
try{brain=JSON.parse(localStorage.cr_brain||'null');hist=JSON.parse(localStorage.cr_hist||'[]');gens=hist.length;if(brain)pop[0]=brain}catch(e){}
function nextGen(){
 const seeds=[gens*3+1,gens*3+2,gens*3+3],sc=pop.map(w=>evalW(w,seeds,2400));
 const ix=sc.map((_,i)=>i).sort((a,b)=>sc[b]-sc[a]),el=ix.slice(0,6).map(i=>pop[i]);
 brain=el[0];hist.push(Math.round(sc[ix[0]]));gens++;
 const kids=[];
 while(kids.length<22){const A=el[Math.random()*6|0],B=el[Math.random()*6|0];
  kids.push(A.map((v,i)=>(Math.random()<.5?v:B[i])+(Math.random()<.12?(Math.random()+Math.random()+Math.random()-1.5)*.9:0)))}
 kids.push(rw(),rw());pop=el.concat(kids);
 try{localStorage.cr_brain=JSON.stringify(brain);localStorage.cr_hist=JSON.stringify(hist.slice(-200))}catch(e){}}
function ui(){
 $('#aiS').textContent=gens?`AI player: generation ${gens}, best score ${hist[hist.length-1]}`:'AI player: not trained yet';
 $('#bWatch').disabled=!brain;
 const c=$('#ch').getContext('2d'),w=300,h=56,d=hist.slice(-60);c.clearRect(0,0,w,h);
 if(d.length>1){const mx=Math.max(...d,1);c.beginPath();d.forEach((v,i)=>{const x=6+i*(w-12)/(d.length-1),y=h-6-v/mx*(h-12);i?c.lineTo(x,y):c.moveTo(x,y)});c.strokeStyle='#ffc933';c.lineWidth=3;c.lineJoin='round';c.stroke()}}
$('#bTrain').onclick=()=>{if(training)return;training=true;let n=0;const b=$('#bTrain');
 (function s(){if(n>=25){training=false;b.textContent='Train 25 more';ui();return}
  b.textContent=`Training ${n+1}/25`;nextGen();n++;ui();setTimeout(s,20)})()};

/* ---------- drawing ---------- */
const rr=(x,y,w,h,r)=>{X.beginPath();X.roundRect(x,y,w,h,r)};
const ell=(x,y,rx,ry,c)=>{X.fillStyle=c;X.beginPath();X.ellipse(x,y,rx,ry,0,0,TAU);X.fill()};
function T(s,x,y,sz,c,al='left',st){X.font=`800 ${sz}px "Baloo 2",ui-rounded,system-ui,sans-serif`;X.textAlign=al;X.textBaseline='middle';
 if(st){X.lineWidth=st[1];X.strokeStyle=st[0];X.lineJoin='round';X.strokeText(s,x,y)}X.fillStyle=c;X.fillText(s,x,y)}
function band(a,b,u1,u2,c){const pa=P(a),pb=P(b);X.fillStyle=c;X.beginPath();
 X.moveTo(CX+u1*LW*pa,SY(a));X.lineTo(CX+u2*LW*pa,SY(a));X.lineTo(CX+u2*LW*pb,SY(b));X.lineTo(CX+u1*LW*pb,SY(b));X.fill()}
function cake(x,y,r){ell(x,y+r*.15,r*1.05,r*.85,'#b4580f');
 const g=X.createRadialGradient(x-r*.3,y-r*.4,r*.1,x,y,r*1.1);g.addColorStop(0,'#ffe08a');g.addColorStop(1,'#e38b1f');
 X.fillStyle=g;X.beginPath();X.ellipse(x,y-r*.1,r,r*.82,0,0,TAU);X.fill();
 ell(x-r*.3,y-r*.4,r*.28,r*.14,'rgba(255,255,255,.55)');ell(x+r*.05,y+r*.45,r*.55,r*.12,'#7a3b08')}
const BLD=[];{let bx=-10;const r=rng(9),pal=['#ff9ecf','#9be7ff','#ffd97d','#b8a9ff','#92e6a7','#ffb08a'];
 while(bx<W){const w=34+r()*40,h=40+r()*90;BLD.push({x:bx,w,h,c:pal[r()*6|0]});bx+=w+4}}
function bg(off,t){
 let g=X.createLinearGradient(0,0,0,HY+10);g.addColorStop(0,'#3ab0ff');g.addColorStop(.6,'#ffd6e8');g.addColorStop(1,'#ffe9a8');
 X.fillStyle=g;X.fillRect(0,0,W,HY+10);
 g=X.createRadialGradient(340,140,10,340,140,90);g.addColorStop(0,'#fff6b0');g.addColorStop(.35,'rgba(255,214,102,.9)');g.addColorStop(1,'rgba(255,214,102,0)');
 X.fillStyle=g;X.fillRect(240,40,200,200);
 for(let i=0;i<3;i++){const cx=((t*8+i*190)%(W+160))-80,cy=60+i*38,c='rgba(255,255,255,.92)';ell(cx,cy,48,16,c);ell(cx+26,cy-12,30,14,c);ell(cx-24,cy-8,26,12,c)}
 for(const b of BLD){X.fillStyle=b.c;rr(b.x,HY-b.h,b.w,b.h+2,6);X.fill();X.fillStyle='rgba(255,255,255,.55)';
  for(let wy=HY-b.h+10;wy<HY-8;wy+=16)for(let wx=b.x+6;wx<b.x+b.w-8;wx+=12)X.fillRect(wx,wy,6,8)}
 g=X.createLinearGradient(0,HY,0,H);g.addColorStop(0,'#9be56b');g.addColorStop(1,'#35b86a');X.fillStyle=g;X.fillRect(0,HY,W,H-HY);
 const seg=6,base=Math.floor(off/seg),fr=off-base*seg;
 for(let i=-2;i<18;i++){const za=i*seg-fr,zb=za+seg,k=(base+i)&1;
  band(za,zb,-1.65,1.65,k?'#4b4e7a':'#44476f');
  band(za,zb,-1.85,-1.65,k?'#ff4d8d':'#fff');band(za,zb,1.65,1.85,k?'#ff4d8d':'#fff');
  band(za,za+seg*.5,-.52,-.48,'#ffe9a8');band(za,za+seg*.5,.48,.52,'#ffe9a8')}
 for(let i=17;i>=-2;i--){const z=i*seg-fr+3,k=base+i;if(z<-5)continue;const p=P(z),y=SY(z);
  for(const s of[-1,1]){const px=CX+s*(k%2?2.4:3.2)*LW*p;
   if(k%2){X.strokeStyle='#5c4b8a';X.lineWidth=5*p;X.beginPath();X.moveTo(px,y);X.lineTo(px,y-90*p);X.stroke();ell(px,y-94*p,9*p,9*p,'#fff3a3')}
   else{X.fillStyle='#8a5a3b';X.fillRect(px-5*p,y-40*p,10*p,40*p);ell(px,y-62*p,32*p,28*p,k%4?'#ff8fc7':'#ff6fae');ell(px-10*p,y-72*p,12*p,8*p,'rgba(255,255,255,.4)')}}}}
function item(it,t){
 const z=it.z;if(z<-1.5)return;const p=P(z),x=CX+(it.lane-1)*LW*p,y=SY(z),w=LW*.8*p;
 ell(x,y,w*.5,8*p,'rgba(0,0,0,.25)');
 if(it.t==='cake')cake(x,y-26*p+Math.sin(t*6+it.z)*3*p,17*p);
 else if(it.t==='gad'){const gl=1+Math.sin(t*8)*.1;X.fillStyle='rgba(255,255,255,.8)';X.beginPath();X.arc(x,y-38*p,24*p*gl,0,TAU);X.fill();
  X.strokeStyle='#ff4d8d';X.lineWidth=4*p;X.stroke();X.font=`${30*p}px serif`;X.textAlign='center';X.textBaseline='middle';X.fillStyle='#000';X.fillText(GAD[it.g][0],x,y-37*p)}
 else if(it.t==='ol'){X.fillStyle='#2b2d42';X.fillRect(x-w/2+4*p,y-12*p,6*p,12*p);X.fillRect(x+w/2-10*p,y-12*p,6*p,12*p);
  for(let j=0;j<6;j++){X.fillStyle=j%2?'#fff':'#ff4d4d';X.fillRect(x-w/2+j*w/6,y-38*p,w/6+.5,28*p)}}
 else if(it.t==='oh'){X.fillStyle='#2b2d42';X.fillRect(x-w/2,y-112*p,6*p,112*p);X.fillRect(x+w/2-6*p,y-112*p,6*p,112*p);
  for(let j=0;j<8;j++){X.fillStyle=j%2?'#2b2d42':'#ffd23f';X.fillRect(x-w/2-6*p+j*(w+12*p)/8,y-114*p,(w+12*p)/8+.5,34*p)}}
 else{X.fillStyle='#1f9e92';rr(x-w/2,y-86*p,w,86*p,8*p);X.fill();X.fillStyle='#2ec4b6';rr(x-w/2,y-86*p,w,66*p,8*p);X.fill();
  X.strokeStyle='#167a70';X.lineWidth=4*p;X.beginPath();X.moveTo(x-w/2+8*p,y-78*p);X.lineTo(x+w/2-8*p,y-26*p);X.moveTo(x+w/2-8*p,y-78*p);X.lineTo(x-w/2+8*p,y-26*p);X.stroke()}}
function kid(px,py,ph,sl,fx,t){
 X.save();X.translate(px,py);if(sl)X.scale(1.15,.6);X.lineCap='round';
 const sw=Math.sin(ph)*16;X.lineWidth=10;X.strokeStyle='#3a86ff';
 X.beginPath();X.moveTo(-8,-34);X.lineTo(-8+sw,-6);X.moveTo(8,-34);X.lineTo(8-sw,-6);X.stroke();
 ell(-8+sw,-4,9,6,'#ff4d4d');ell(8-sw,-4,9,6,'#ff4d4d');
 X.strokeStyle='#f2b88d';X.lineWidth=8;X.beginPath();X.moveTo(-18,-70);X.lineTo(-28,-50-sw*.6);X.moveTo(18,-70);X.lineTo(28,-50+sw*.6);X.stroke();
 X.fillStyle='#ffd23f';rr(-18,-80,36,48,12);X.fill();X.fillStyle='#fff';X.fillRect(-18,-60,36,6);
 ell(0,-98,21,21,'#f7c9a0');ell(0,-110,20,11,'#2b2d42');
 X.strokeStyle='#2b2d42';X.lineWidth=3;X.beginPath();X.arc(-8,-97,6.5,0,TAU);X.arc(8,-97,6.5,0,TAU);X.moveTo(-1.5,-97);X.lineTo(1.5,-97);X.stroke();
 ell(-8,-97,2,2,'#2b2d42');ell(8,-97,2,2,'#2b2d42');
 X.beginPath();X.arc(0,-90,6,.15*Math.PI,.85*Math.PI);X.stroke();
 if(fx.cap>0){X.fillStyle='#ff4d8d';X.beginPath();X.arc(0,-114,15,Math.PI,TAU);X.fill();X.fillRect(-1.5,-132,3,10);
  X.strokeStyle='#2b2d42';X.lineWidth=5;const a=Math.cos(t*40)*30;X.beginPath();X.moveTo(-a,-134);X.lineTo(a,-134);X.stroke()}
 X.restore()}
function bully(px,ch,t){
 const s=.95+ch*.7,y=BY+125-ch*100+Math.sin(t*14)*4;X.save();X.translate(px,y);X.scale(s,s);
 X.strokeStyle='#e0a070';X.lineWidth=20;X.lineCap='round';X.beginPath();X.moveTo(-58,-30);X.lineTo(-80,-95);X.moveTo(58,-30);X.lineTo(80,-95);X.stroke();
 ell(-80,-100,14,14,'#e0a070');ell(80,-100,14,14,'#e0a070');
 ell(0,0,66,56,'#7b3fe4');ell(0,-62,38,36,'#e8ad7c');
 X.fillStyle='#1d1d2e';for(let i=-3;i<=3;i++){X.beginPath();X.moveTo(i*11-7,-92);X.lineTo(i*11,-122+Math.abs(i)*5);X.lineTo(i*11+7,-92);X.fill()}
 X.strokeStyle='#1d1d2e';X.lineWidth=5;X.beginPath();X.moveTo(-26,-84);X.lineTo(-6,-74);X.moveTo(26,-84);X.lineTo(6,-74);X.stroke();
 ell(-14,-68,5,5,'#fff');ell(14,-68,5,5,'#fff');ell(-14,-67,2.5,2.5,'#1d1d2e');ell(14,-67,2.5,2.5,'#1d1d2e');
 X.fillStyle='#8a1c1c';rr(-17,-52,34,16,6);X.fill();X.fillStyle='#fff';for(let i=-2;i<=1;i++)X.fillRect(i*8+1,-52,6,6);
 X.restore()}
function hud(g,t){
 X.fillStyle='rgba(43,45,66,.8)';rr(12,12,152,38,19);X.fill();rr(12,56,104,38,19);X.fill();
 T('Score',26,32,15,'#ffd6a5');T(String(g.score()),150,32,24,'#fff','right');
 cake(34,76,11);T(String(g.cakes),104,75,24,'#ffc933','right');
 rr(176,22,196,22,11);X.fillStyle='rgba(43,45,66,.8)';X.fill();
 if(g.chase>0){X.fillStyle=g.chase<.5?'#7bdc65':'#ff4d4d';rr(176,22,Math.max(22,196*g.chase),22,11);X.fill()}
 T('Bully',274,34,14,'#fff','center');
 X.fillStyle='rgba(255,255,255,.88)';X.beginPath();X.arc(W-48,46,32,0,TAU);X.fill();
 X.strokeStyle=g.gad?'#ff4d8d':'#b9bcd6';X.lineWidth=5;X.stroke();
 if(g.gad){X.font='34px serif';X.textAlign='center';X.textBaseline='middle';X.fillStyle='#000';X.fillText(GAD[g.gad][0],W-48,48)}
 else T('Gadget',W-48,46,13,'#8b8fb3','center');
 let cy=100;for(const k of['cap','shoe','mag']){if(g.fx[k]>0){X.fillStyle='rgba(43,45,66,.8)';rr(W-96,cy,84,28,14);X.fill();
  X.font='18px serif';X.textAlign='left';X.fillStyle='#000';X.fillText(GAD[k][0],W-90,cy+15);T(g.fx[k].toFixed(1)+'s',W-18,cy+15,15,'#fff','right');cy+=32}}
 if(g.shield){X.fillStyle='rgba(43,45,66,.8)';rr(W-96,cy,84,28,14);X.fill();X.font='18px serif';X.textAlign='left';X.fillStyle='#000';X.fillText('🛡️',W-90,cy+15);T('on',W-18,cy+15,15,'#fff','right')}
 for(const p of g.pops){X.globalAlpha=Math.min(1,p.life*3);T(p.txt,CX+(p.l-1)*LW,BY-100-(.6-p.life)*70,26,'#fff','center',['#ff4d8d',6]);X.globalAlpha=1}
 if(mode==='ai')T('AI is playing',CX,H-22,18,'#fff','center',['rgba(43,45,66,.9)',5])}

/* ---------- game loop and controls ---------- */
const demo=new Game(5);
let mode='menu',G=null,pend={},pl=1,bx=1,acc=0,last=0,shown=false;
const show=(id,v)=>$(id).classList.toggle('hid',!v);
function start(m){if(m==='ai'&&!brain)return;mode=m;G=new Game(m==='ai'?Math.random()*1e9|0:Date.now()%1e9);G.vis=true;pl=bx=1;shown=false;pend={};show('#menu',0);show('#over',0)}
function toMenu(){mode='menu';G=null;show('#over',0);show('#menu',1)}
function best(){try{return+localStorage.cr_best||0}catch(e){return 0}}
function showOver(){shown=true;const s=G.score();let b=best();
 if(mode==='play'&&s>b){b=s;try{localStorage.cr_best=s}catch(e){}}
 $('#oT').textContent=mode==='ai'?'AI got caught':'Caught!';
 $('#oS').innerHTML='';[`Score ${s}`,`Cakes ${G.cakes}`,mode==='play'?`Best ${b}`:''].forEach(t=>{const d=document.createElement('div');d.textContent=t;$('#oS').appendChild(d)});
 show('#over',1)}
$('#bPlay').onclick=()=>start('play');$('#bWatch').onclick=()=>start('ai');
$('#bAgain').onclick=()=>start(mode);$('#bMenu').onclick=toMenu;
addEventListener('keydown',e=>{const k=e.key;
 if(k==='ArrowLeft'||k==='a')pend.move=-1;else if(k==='ArrowRight'||k==='d')pend.move=1;
 else if(k==='ArrowUp'||k==='w')pend.jump=1;else if(k==='ArrowDown'||k==='s')pend.slide=1;
 else if(k===' ')pend.use=1;else if(k==='Escape')toMenu();
 if(k.startsWith('Arrow')||k===' ')e.preventDefault()});
let ps=null;
cv.addEventListener('pointerdown',e=>{ps={x:e.clientX,y:e.clientY}});
cv.addEventListener('pointerup',e=>{if(!ps)return;const dx=e.clientX-ps.x,dy=e.clientY-ps.y;ps=null;
 if(Math.abs(dx)<14&&Math.abs(dy)<14){const r=cv.getBoundingClientRect();
  if((e.clientX-r.left)/r.width*W>W-90&&(e.clientY-r.top)/r.height*H<100)pend.use=1;return}
 if(Math.abs(dx)>Math.abs(dy))pend.move=dx>0?1:-1;else if(dy<0)pend.jump=1;else pend.slide=1});
function draw(t){
 const g=G||demo,off=G?g.dist:t*18;X.save();X.clearRect(0,0,W,H);
 if(g.flash>0)X.translate((Math.random()-.5)*12*g.flash/.4,(Math.random()-.5)*12*g.flash/.4);
 bg(off,t);
 [...g.items].sort((a,b)=>b.z-a.z).forEach(i=>item(i,t));
 pl+=(g.lane-pl)*.25;bx+=(pl-bx)*.08;
 const px=CX+(pl-1)*LW,fly=g.fx.cap>0;
 bully(CX+(bx-1)*LW,g.chase,t);
 ell(px,BY,26-(fly?6:g.jy*5),9,'rgba(0,0,0,.3)');
 const py=fly?BY-100+Math.sin(t*6)*6:BY-g.jy*38;
 if(g.shield){X.fillStyle='rgba(120,220,255,.35)';X.beginPath();X.arc(px,py-60,70,0,TAU);X.fill();X.strokeStyle='#7fe0ff';X.lineWidth=4;X.stroke()}
 if(g.fx.mag>0){X.strokeStyle='rgba(255,77,141,.6)';X.lineWidth=4;X.beginPath();X.arc(px,py-60,60+Math.sin(t*10)*8,0,TAU);X.stroke()}
 if(g.fx.shoe>0){for(let i=0;i<5;i++){X.fillStyle=`rgba(255,${120+i*25},40,${.7-i*.12})`;X.beginPath();X.arc(px+(Math.random()-.5)*30,py+i*14,10-i,0,TAU);X.fill()}}
 kid(px,py,g.dist*.9,g.sl>0,g.fx,t);
 X.restore();
 if(G)hud(g,t)}
function loop(ts){
 const dt=Math.min(.05,(ts-last)/1000);last=ts;acc+=dt;
 if(G&&!G.over){while(acc>=DT){let a;
   if(mode==='ai'){a=G.tick%5?{}:decide(brain,G);if(!(G.tick%5)&&G.gad)a.use=1}else{a=pend;pend={}}
   G.step(a);acc-=DT;if(G.over)break}}else acc=0;
 draw(ts/1000);
 if(G&&G.over&&!shown)showOver();
 requestAnimationFrame(loop)}
ui();requestAnimationFrame(loop);
