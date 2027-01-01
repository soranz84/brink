"use strict";
// ---- copy buttons ----
document.querySelectorAll(".cmd").forEach(c=>{const b=document.createElement("button");b.textContent="Copy";
  b.onclick=()=>navigator.clipboard.writeText(c.querySelector("code").textContent).then(()=>{b.textContent="Copied";setTimeout(()=>b.textContent="Copy",1600)},()=>{b.textContent="Press Ctrl+C";getSelection().selectAllChildren(c.querySelector("code"))});c.append(b)});
// ---- the slope: every factor of safety shown was computed by brink (website/make_data.py) ----
(function(){
const svg=document.getElementById("slope"),D=JSON.parse(document.getElementById("slopedata").textContent),say=document.getElementById("say");
const G=D.ground,C=new Map(D.centres.map(c=>[c[0]+","+c[1],c])),low=D.centres.reduce((a,b)=>b[2]<a[2]?b:a);
const reveal=document.getElementById("reveal"),best=document.getElementById("best");reveal.hidden=best.hidden=false;
const dx=(D.x[1]-D.x[0])/D.n[0],dy=(D.y[1]-D.y[0])/D.n[1];
let cur=C.get("45,27")||D.centres[0],mine=cur,map=false,moved=false,s,ox,oy;
const X=x=>ox+x*s,Y=y=>oy-y*s;
function ground(x){for(let i=1;i<G.length;i++)if(x<=G[i][0]){const a=G[i-1],b=G[i];return a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0])}return G[G.length-1][1]}
// the arc of the circle below the ground
function arc(c){const[cx,cy,,r]=c,p=[];for(let i=0;i<=720;i++){const a=Math.PI*(1+i/720),x=cx+r*Math.cos(a),y=cy+r*Math.sin(a);if(x>0&&x<80&&y<=ground(x)+.02)p.push([x,y])}return p}
const shade=f=>{const t=Math.min(1,Math.log(f/low[2])/Math.log(2.1)),a=[18,70,110],b=[222,236,246];return`rgb(${a.map((v,i)=>Math.round(v+(b[i]-v)*Math.pow(t,.6)))})`};
function draw(){const r=svg.getBoundingClientRect(),w=r.width,h=r.height,small=innerWidth<=1120;
  if(small){s=Math.min(w/62,h/51);ox=w/2-38*s;oy=h-3*s}else{s=(h-104)/51.5;ox=w-62*s;oy=h-5*s}
  svg.setAttribute("viewBox",`0 0 ${w} ${h}`);let o="";const P=p=>p.map(q=>X(q[0]).toFixed(1)+" "+Y(q[1]).toFixed(1)).join("L");
  if(map)D.centres.forEach(c=>{o+=`<rect x="${(X(c[0]-dx/2)).toFixed(1)}" y="${Y(c[1]+dy/2).toFixed(1)}" width="${(dx*s+.4).toFixed(1)}" height="${(dy*s+.4).toFixed(1)}" fill="${shade(c[2])}"/>`});
  else o+=`<rect x="${X(D.x[0]-dx/2)}" y="${Y(D.y[1]+dy/2)}" width="${(D.x[1]-D.x[0]+dx)*s}" height="${(D.y[1]-D.y[0]+dy)*s}" fill="#fff" fill-opacity=".55"/>`;
  const a=arc(cur),e0=a[0],e1=a[a.length-1];
  const g=G.map(q=>[q[0]===0?-400:q[0]===80?480:q[0],q[1]]);
  o+=`<path d="M${P(g)}L${X(480)} ${h+5}L${X(-400)} ${h+5}Z" fill="#d9c49b"/>`;
  const top=G.filter(q=>q[0]>e0[0]&&q[0]<e1[0]).reverse();
  o+=`<path d="M${P(a)}L${P([[e1[0],ground(e1[0])]].concat(top))}Z" fill="#c1121f" fill-opacity=".2"/><path d="M${P(g)}" fill="none" stroke="#14212b" stroke-width="2.5"/>`;
  o+=`<path d="M${P(a)}" fill="none" stroke="#c1121f" stroke-width="4" stroke-linecap="round"/>`;
  o+=`<path d="M${P([e0,[cur[0],cur[1]],e1])}" fill="none" stroke="#c1121f" stroke-width="1.2" stroke-dasharray="5 5"/>`;
  const cx=X(cur[0]),cy=Y(cur[1]),left=cur[0]>40;
  o+=`<rect class="hot" x="${X(D.x[0]-dx)}" y="${Y(D.y[1]+dy)}" width="${(D.x[1]-D.x[0]+2*dx)*s}" height="${(D.y[1]-D.y[0]+2*dy)*s}" fill="transparent"/>`;
  o+=`<g id="knob" class="hot" tabindex="0" role="button" aria-label="Centre of the trial circle. Move it with the arrow keys."><circle class="halo" cx="${cx}" cy="${cy}" r="22" fill="transparent"/><circle cx="${cx}" cy="${cy}" r="10" fill="#c1121f" stroke="#fff" stroke-width="3"/></g>`;
  o+=`<text x="${cx+(left?-22:22)}" y="${cy+9}" text-anchor="${left?"end":"start"}" font-size="27" font-weight="800" fill="#14212b" stroke="#fff" stroke-width="6" stroke-linejoin="round" paint-order="stroke" pointer-events="none">F = ${cur[2].toFixed(2)}</text>`;
  const had=document.activeElement&&document.activeElement.id==="knob";svg.innerHTML=o;if(had)document.getElementById("knob").focus()}
function tell(){const f=cur[2].toFixed(3),f0=low[2].toFixed(3);
  if(cur===low)say.textContent=`This is the lowest: F = ${f} (Bishop). brink found it among ${D.centres.reduce((n,c)=>n+c[4],0).toLocaleString("en")} trial circles. A value below 1 means the slope would slide.`;
  else if(moved)say.textContent=`Here F = ${f}. `+(mine===low?`The lowest, ${f0}, is already found.`:`Your lowest so far is ${mine[2].toFixed(3)}. A lower one exists.`)}
function go(x,y){const i=Math.min(D.n[0],Math.max(0,Math.round((x-D.x[0])/dx))),j=Math.min(D.n[1],Math.max(0,Math.round((y-D.y[0])/dy)));
  const c=C.get((D.x[0]+i*dx)+","+(D.y[0]+j*dy));if(!c||c===cur)return;cur=c;moved=true;if(c[2]<mine[2])mine=c;draw();tell()}
let drag=false;const at=e=>{const r=svg.getBoundingClientRect();return[(e.clientX-r.left-ox)/s,(oy-(e.clientY-r.top))/s]};
svg.addEventListener("pointerdown",e=>{if(!e.target.closest(".hot"))return;drag=true;svg.setPointerCapture(e.pointerId);svg.classList.add("drag");go(...at(e))});
svg.addEventListener("pointermove",e=>{if(drag)go(...at(e))});
["pointerup","pointercancel"].forEach(t=>svg.addEventListener(t,()=>{drag=false;svg.classList.remove("drag")}));
svg.addEventListener("keydown",e=>{const k={ArrowLeft:[-dx,0],ArrowRight:[dx,0],ArrowUp:[0,dy],ArrowDown:[0,-dy]}[e.key];if(k&&e.target.id==="knob"){e.preventDefault();go(cur[0]+k[0],cur[1]+k[1])}});
reveal.onclick=()=>{map=!map;reveal.textContent=map?"Hide the centres":`Show all ${D.centres.length} centres`;draw();if(map)say.textContent="Each square is one centre with its lowest factor of safety. The darker, the lower."};
best.onclick=()=>{const a=cur,t0=performance.now(),T=matchMedia("(prefers-reduced-motion:reduce)").matches?1:700;moved=true;
  (function f(t){const k=Math.min(1,Math.max(0,(t-t0)/T)),q=k*k*(3-2*k);go(a[0]+(low[0]-a[0])*q,a[1]+(low[1]-a[1])*q);if(k<1)requestAnimationFrame(f);else tell()})(t0)};
new ResizeObserver(draw).observe(svg);draw();
})();
// ---- verification dots ----
(function(){
const svg=document.getElementById("dots"),V=JSON.parse(document.getElementById("verdata").textContent).map(r=>({p:r[0],m:r[1],pub:r[2],b:r[3],ok:r[4],d:100*(r[3]/r[2]-1)})).sort((a,b)=>a.d-b.d),info=document.getElementById("dotinfo"),L=6;
let pos=[];
function draw(){const w=svg.getBoundingClientRect().width,h=330,l=52,Y=d=>h/2-d/(L+1.1)*(h/2),far=(k)=>V.filter(v=>k*v.d>L).length;svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  let o=`<rect x="${l}" y="${Y(.5)}" width="${w-l}" height="${Y(-.5)-Y(.5)}" fill="#dcebf5"/>`;
  [-6,-4,-2,0,2,4,6].forEach(t=>{o+=`<path d="M${l} ${Y(t)}H${w}" stroke="${t?"#e3eaef":"#9fb0bc"}"/><text x="${l-8}" y="${Y(t)+5}" font-size="14" text-anchor="end" fill="#4b5b67">${t>0?"+":t<0?"−":""}${Math.abs(t)}%</text>`});
  pos=V.map((v,i)=>[l+8+(w-l-16)*i/(V.length-1),Y(Math.max(-L,Math.min(L,v.d)))]);
  V.forEach((v,i)=>{const[x,y]=pos[i],out=Math.abs(v.d)>L,c=v.ok?"#1b6ca8":"#8a969e";o+=out?`<path d="M${x-5} ${y+(v.d>0?4:-4)}h10l-5 ${v.d>0?-9:9}Z" fill="${c}"/>`:`<circle cx="${x}" cy="${y}" r="${w<600?2.6:4}" fill="${c}"/>`});
  const t=(k,x,a)=>far(k)?`<text x="${x}" y="${Y(k*L)+(k>0?-12:24)}" font-size="14" fill="#4b5b67" text-anchor="${a}">${far(k)} beyond ${k>0?"+":"−"}6%</text>`:"";
  o+=t(1,w-2,"end")+t(-1,l+4,"start")+`<circle id="ring" r="8" fill="none" stroke="#c1121f" stroke-width="2.5" visibility="hidden"/>`;svg.innerHTML=o}
svg.addEventListener("pointermove",e=>{const r=svg.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let j=0,b=1e9;pos.forEach((p,i)=>{const q=(p[0]-x)**2+((p[1]-y)*.5)**2;if(q<b){b=q;j=i}});
  const v=V[j],g=document.getElementById("ring");g.setAttribute("cx",pos[j][0]);g.setAttribute("cy",pos[j][1]);g.setAttribute("visibility","visible");
  info.textContent=`Problem ${v.p}, ${v.m}: published ${v.pub}, brink ${v.b.toFixed(3)} (${v.d>=0?"+":"−"}${Math.abs(v.d).toFixed(2)}%)`});
new ResizeObserver(draw).observe(svg);draw();
})();
