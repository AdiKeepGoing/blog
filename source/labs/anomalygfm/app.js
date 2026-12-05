'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const paths = {
 grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 network:'M6 18 12 5 20 17 6 18M12 5v13 M6 18a2 2 0 1 0 0 .1 M12 5a2 2 0 1 0 0 .1 M20 17a2 2 0 1 0 0 .1',
 scatter:'M4 3v17h17 M8 15h.01 M10 9h.01 M15 13h.01 M18 6h.01 M7 6h.01',
 chart:'M3 3v18h18 M7 15l4-6 4 3 5-7',
 book:'M12 6c-3-3-7-3-10-2v15c3-1 7-1 10 2 3-3 7-3 10-2V4c-3-1-7-1-10 2Zm0 0v15',
 layers:'m12 3 10 5-10 5L2 8l10-5Zm-10 9 10 5 10-5M2 17l10 5 10-5',
 database:'M21 5c0 2-4 3-9 3S3 7 3 5s4-3 9-3 9 1 9 3ZM3 5v14c0 2 4 3 9 3s9-1 9-3V5M3 12c0 2 4 3 9 3s9-1 9-3',
 play:'m8 4 12 8-12 8V4Z',
 download:'M12 3v12m-5-5 5 5 5-5M3 16v5h18v-5',
 link:'m9 15 6-6M8 16l-2 2a4 4 0 0 1-5-5l5-5a4 4 0 0 1 6 0m0 8a4 4 0 0 0 6 0l5-5a4 4 0 0 0-5-5l-2 2',
 target:'M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9ZM17 12a5 5 0 1 1-5-5 5 5 0 0 1 5 5ZM12 10v4m-2-2h4',
 reset:'M3 10a9 9 0 1 1 2 9M3 4v6h6',
 expand:'M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5',
 code:'m8 6-6 6 6 6m8-12 6 6-6 6m-3-15-2 18',
 mouse:'M12 3a5 5 0 0 1 5 5v8a5 5 0 0 1-10 0V8a5 5 0 0 1 5-5Zm0 1v6',
 info:'M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9ZM12 10v7m0-10v.1',
};
$$('[data-icon]').forEach(el => el.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[el.dataset.icon] || paths.grid}"/></svg>`);
const state = {dataset:'disney', mode:'zero', shots:5, space:'residual', loss:'source', curve:'roc', result:null, node:null, budget:5, busy:false, request:0};
const fmt = n => Number(n).toLocaleString('en-US');
const pct = n => (n*100).toFixed(2) + '%';
const duration = seconds => seconds < .1 ? (seconds*1000).toFixed(1)+'ms' : seconds.toFixed(2)+'s';
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let toastTimer;
function toast(message) { $('#toast').textContent=message; $('#toast').hidden=false; clearTimeout(toastTimer); toastTimer=setTimeout(()=>$('#toast').hidden=true,5500); }
function setText(id, text) { $(id).textContent=text; }
// At most three configurations are retained. Each request loads one real JSON.
const savedRuns = new Map();
async function readSavedRun() {
 const dataset = state.dataset, mode = state.mode;
 const shots = mode === 'zero' ? 0 : Number(state.shots);
 if (!['disney','reddit','amazon'].includes(dataset) || !['zero','few'].includes(mode) || (mode === 'few' && ![1,5,10].includes(shots))) throw new Error('不支持的实验配置');
 const key = `${dataset}_${mode}_${shots}`;
 if (savedRuns.has(key)) return savedRuns.get(key);
 const response = await fetch(new URL(`./data/${key}.json`, location.href));
 if (!response.ok) throw new Error(`实验结果暂不可用（HTTP ${response.status}），请稍后重试。`);
 const result = await response.json();
 if (result.dataset.id !== dataset || result.mode !== mode || result.shots !== shots) throw new Error('实验文件与所选配置不一致');
 if (savedRuns.size >= 3) savedRuns.delete(savedRuns.keys().next().value);
 savedRuns.set(key,result);
 return result;
}
function highRisk(node) { return node.rank < Math.ceil(state.result.nodes.length * state.budget/100); }

class Plot {
 constructor(canvas, type) {
  this.canvas=canvas; this.ctx=canvas.getContext('2d'); this.type=type; this.points=[]; this.edges=[]; this.view={x:0,y:0,k:1}; this.drag=null;
  this.resizeObserver=new ResizeObserver(()=>this.resize()); this.resizeObserver.observe(canvas.parentElement);
  canvas.addEventListener('wheel',e=>{ e.preventDefault(); const p=this.pointer(e); const k=Math.min(8,Math.max(.25,this.view.k*Math.exp(-e.deltaY*.001))); this.view.x=p.x-(p.x-this.view.x)*k/this.view.k; this.view.y=p.y-(p.y-this.view.y)*k/this.view.k; this.view.k=k; this.draw(); },{passive:false});
  canvas.addEventListener('pointerdown',e=>{this.drag={...this.pointer(e),vx:this.view.x,vy:this.view.y,moved:false};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{const p=this.pointer(e); if(this.drag){const dx=p.x-this.drag.x,dy=p.y-this.drag.y;if(Math.abs(dx)+Math.abs(dy)>4)this.drag.moved=true;this.view.x=this.drag.vx+dx;this.view.y=this.drag.vy+dy;this.draw();this.tooltip(null,p);}else{this.tooltip(this.hit(p),p);}});
  canvas.addEventListener('pointerup',e=>{if(this.drag&&!this.drag.moved){const point=this.hit(this.pointer(e)); if(point&&point.id!==undefined) selectNode(point.id);} this.drag=null;});
  canvas.addEventListener('pointercancel',()=>this.drag=null);
  canvas.addEventListener('pointerleave',()=>this.tooltip(null,{x:0,y:0}));
 }
 pointer(e){const r=this.canvas.getBoundingClientRect();return{x:e.clientX-r.left,y:e.clientY-r.top};}
 resize(){const r=this.canvas.getBoundingClientRect();this.width=r.width;this.height=r.height;const d=window.devicePixelRatio||1;this.canvas.width=Math.round(r.width*d);this.canvas.height=Math.round(r.height*d);this.ctx.setTransform(d,0,0,d,0,0);this.draw();}
 set(points,edges=[]){this.points=points;this.edges=edges;this.byId=new Map(points.map(p=>[p.id,p]));this.reset();}
 reset(){this.view={x:0,y:0,k:1};this.draw();}
 zoom(factor){const k=Math.max(.25,Math.min(8,this.view.k*factor));this.view.x=this.width/2-(this.width/2-this.view.x)*k/this.view.k;this.view.y=this.height/2-(this.height/2-this.view.y)*k/this.view.k;this.view.k=k;this.draw();}
 xy(p){const pad=this.type==='graph'?45:43;return {x:((p.x+1)/2*(this.width-pad*2)+pad)*this.view.k+this.view.x,y:((p.y+1)/2*(this.height-pad*2)+pad)*this.view.k+this.view.y};}
 hit(pos){let nearest=null,best=13;for(const p of this.points){const q=this.xy(p);const dist=Math.hypot(q.x-pos.x,q.y-pos.y);if(dist<best){nearest=p;best=dist;}}return nearest;}
 tooltip(point,pos){const tip=$(`#${this.type==='graph'?'graph':'scatter'}-tooltip`);if(!point){tip.hidden=true;return;}tip.hidden=false;tip.style.left=Math.max(4,Math.min(pos.x+13,this.width-185))+'px';tip.style.top=Math.max(3,pos.y-50)+'px';if(point.prototype){tip.textContent=point.prototype==='normal'?'正常类别原型':'异常类别原型';return;}const n=state.result.nodes[point.id];tip.innerHTML=`<b>节点 #${point.id}</b> · ${this.type==='graph'?(highRisk(n)?'高风险':'其他节点'):(n.label?'真实异常':'真实正常')}<br>异常分数 ${n.score.toFixed(5)}`;}
 star(x,y,color,label){const c=this.ctx;c.save();c.beginPath();for(let i=0;i<8;i++){const a=i*Math.PI/4-Math.PI/2;const r=i%2?4:10;const xx=x+Math.cos(a)*r,yy=y+Math.sin(a)*r;i?c.lineTo(xx,yy):c.moveTo(xx,yy);}c.closePath();c.fillStyle=color;c.fill();c.strokeStyle='#fff';c.lineWidth=1.5;c.stroke();c.font='500 12px "Segoe UI","Microsoft YaHei",sans-serif';const normal=label==='正常原型';c.textAlign=normal?'right':'left';const tw=c.measureText(label).width;let tx=x+(normal?-14:14);tx=normal?Math.max(tw+5,tx):Math.min(this.width-tw-5,tx);const ty=Math.max(16,Math.min(this.height-8,y+(normal?-17:23)));c.fillStyle='#f8fbfc';c.fillRect(c.textAlign==='right'?tx-tw-3:tx-3,ty-13,tw+6,18);c.fillStyle=color;c.fillText(label,tx,ty);c.restore();}
 draw(){const c=this.ctx;if(!this.width)return;c.clearRect(0,0,this.width,this.height);if(!state.result)return;
  const graph=this.type==='graph';
  if(graph&&$('#show-edges').checked){c.beginPath();for(const [a,b]of this.edges){const p=this.byId.get(a),q=this.byId.get(b);if(!p||!q)continue;const u=this.xy(p),v=this.xy(q);c.moveTo(u.x,u.y);c.lineTo(v.x,v.y);}c.strokeStyle='#75a2a240';c.lineWidth=.8;c.stroke();}
  const ordered=this.points.filter(p=>!p.prototype).sort((a,b)=>Number(highRisk(state.result.nodes[a.id]))-Number(highRisk(state.result.nodes[b.id])));
  for(const p of ordered){const n=state.result.nodes[p.id];const s=this.xy(p);if(s.x < -10||s.x>this.width+10||s.y< -10||s.y>this.height+10)continue;const risk=highRisk(n),selected=p.id===state.node;const color=n.support&&graph?'#dfbe77':(graph?risk:n.label)?'#ee8b7a':'#6ac6b0';const radius=graph?(risk?4.2:2.9):(n.label?3.5:2.6);if(graph&&risk){c.beginPath();c.arc(s.x,s.y,9,0,Math.PI*2);c.fillStyle='#ec827216';c.fill();}c.beginPath();c.arc(s.x,s.y,radius,0,Math.PI*2);c.fillStyle=color;c.globalAlpha=graph?1:.65;c.fill();c.globalAlpha=1;if(selected){c.beginPath();c.arc(s.x,s.y,radius+4,0,Math.PI*2);c.strokeStyle=graph?'#f1f5dd':'#456f72';c.lineWidth=1.4;c.stroke();if(graph){c.font='11px "Segoe UI"';c.fillStyle='#e3f2ed';c.fillText('#'+p.id,s.x+12,s.y-9);}}}
  for(const p of this.points.filter(p=>p.prototype)){const s=this.xy(p);this.star(s.x,s.y,p.prototype==='normal'?'#238a7b':'#da7a69',p.prototype==='normal'?'正常原型':'异常原型');}
 }
}
const graphPlot=new Plot($('#graph-canvas'),'graph');
const scatterPlot=new Plot($('#scatter-canvas'),'scatter');

function choose(container,attribute,value){$$(`${container} button`).forEach(b=>{const active=b.dataset[attribute]===value;b.classList.toggle('selected',active);b.setAttribute('aria-pressed',String(active));});}
function normalizeCoords(coords){const xs=coords.map(x=>x[0]),ys=coords.map(x=>x[1]);const xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);return coords.map(p=>({x:((p[0]-xmin)/(xmax-xmin||1)*2-1)*.94,y:((p[1]-ymin)/(ymax-ymin||1)*2-1)*.94}));}
function renderScatter(){const p=state.result.projection;const coords=[...p[state.space],...(state.space==='residual'?p.prototypes:[])];const norm=normalizeCoords(coords);const points=p.ids.map((id,i)=>({...norm[i],id}));if(state.space==='residual')points.push({...norm[norm.length-2],prototype:'normal'},{...norm[norm.length-1],prototype:'abnormal'});scatterPlot.set(points);setText('#feature-note',`${fmt(p.ids.length)} / ${fmt(state.result.nodes.length)} 节点 · ${state.space==='input'?'官方 SVD 8 维输入特征':state.space==='embedding'?'GCN 输出的 300 维节点表示':'单位化残差与两个原型联合投影'} · 颜色为真实标签。`);}
function selectNode(id){if(!state.result||!state.result.nodes[id])return;state.node=id;const n=state.result.nodes[id];const risk=highRisk(n);const percentile=(n.risk*100).toFixed(1);const sampled=graphPlot.byId.has(id);$('#node-details').innerHTML=`<div class="node-title">#${id}<span class="tag ${risk?'danger':''}">${risk?'高风险':'其他节点'}</span></div><div class="score-row"><div><label>异常分数 · 原始模型输出</label><strong>${n.score.toFixed(5)}</strong></div><span>越高越异常</span></div><div class="score-track"><i style="width:${percentile}%"></i></div><div class="detail-grid"><div><span>真实标签</span><b>${n.label?'异常 / 1':'正常 / 0'}</b></div><div><span>模型预测</span><b>${risk?'高风险 / 1':'其他 / 0'}</b></div><div><span>风险百分位</span><b>${percentile}%</b></div><div><span>邻居数量</span><b>${fmt(n.degree)}</b></div>${n.support?'<div><span>评价角色</span><b class="tag gold">支持节点 · 不评价</b></div>':''}${!sampled?'<div><span>子图展示</span><b>未在当前采样中</b></div>':''}</div>`;$$('.risk-row').forEach(el=>{const current=Number(el.dataset.id)===id;el.classList.toggle('selected',current);el.setAttribute('aria-pressed',String(current));});graphPlot.draw();scatterPlot.draw();}
function renderRisk(){const top=[...state.result.nodes].sort((a,b)=>b.score-a.score||a.id-b.id).slice(0,5);$('#risk-list').innerHTML=top.map((n,i)=>`<button class="risk-row" data-id="${n.id}" aria-label="查看节点 ${n.id}"><span class="rank">${String(i+1).padStart(2,'0')}</span><i class="dot ${highRisk(n)?'coral':'teal'}"></i><span>节点 #${n.id}</span><span class="risk-value">${n.score.toFixed(4)}</span></button>`).join('');$$('.risk-row').forEach(b=>b.addEventListener('click',()=>selectNode(Number(b.dataset.id))));}

function chart(target, series, {xmin=0,xmax=1,ymin=0,ymax=1,xlabel='',ylabel='',baseline=null}={}){
 const w=560,h=220,left=46,top=17,right=18,bottom=38,pw=w-left-right,ph=h-top-bottom;
 const x=v=>left+(v-xmin)/(xmax-xmin||1)*pw,y=v=>top+ph-(v-ymin)/(ymax-ymin||1)*ph;
 const f=v=>Number.isInteger(v)?String(v):v.toFixed(v<.1?2:1);
 let svg=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(ylabel+' '+xlabel)}">`;
 for(let i=0;i<=4;i++){const yy=ymin+(ymax-ymin)*i/4,xx=xmin+(xmax-xmin)*i/4;svg+=`<path d="M${left} ${y(yy)}H${w-right}" stroke="#eaf0f2" stroke-width="1"/><text x="${left-9}" y="${y(yy)+4}" text-anchor="end" fill="#9cabb2" font-size="11">${f(yy)}</text><text x="${x(xx)}" y="${h-18}" text-anchor="middle" fill="#9cabb2" font-size="11">${xmax>20?Math.round(xx):f(xx)}</text>`;}
 if(baseline)svg+=`<path d="${baseline.map((p,i)=>`${i?'L':'M'}${x(p[0])},${y(p[1])}`).join('')}" fill="none" stroke="#c8d4d9" stroke-dasharray="4 5"/>`;
 for(const s of series){const d=s.points.map((p,i)=>`${i?'L':'M'}${x(p[0]).toFixed(2)},${y(p[1]).toFixed(2)}`).join(' ');svg+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.8" stroke-linejoin="round"><title>${esc(s.name)}</title></path>`;}
 svg+=`<text x="${left}" y="10" fill="#859aa3" font-size="10">${esc(ylabel)}</text><text x="${w-right}" y="${h-1}" text-anchor="end" fill="#859aa3" font-size="10">${esc(xlabel)}</text></svg>`;$(target).innerHTML=svg;
}
function renderLoss(){const t=state.result.training;const tuning=state.loss==='tune';const data=tuning?t.tuning_losses:t.losses;if(!data.length){$('#loss-chart').innerHTML='<div class="chart-empty">Zero-shot 冻结模型参数<br><span>切换 Few-shot 后可查看真实提示调优曲线。</span></div>';$('#loss-legend').innerHTML='';setText('#loss-final','无目标图训练');setText('#tune-note','Zero-shot 直接在未见目标图上推理，不使用目标图标签训练。');return;}
 const keys=tuning?['total']:['total','bce','alignment'];const colors=['#338f7c','#a3b5cb','#d6b67e'];const names=tuning?['提示对齐损失']:['总损失','BCE','原型对齐'];const max=Math.max(...data.flatMap(d=>keys.map(k=>d[k])))*1.08;
 chart('#loss-chart',keys.map((k,i)=>({points:data.map(d=>[d.epoch,d[k]]),color:colors[i],name:names[i]})),{xmin:1,xmax:data.length,ymax:max,xlabel:'Epoch',ylabel:'Loss'});
 $('#loss-legend').innerHTML=names.map((n,i)=>`<span><i class="dot" style="background:${colors[i]}"></i>${n}</span>`).join('');setText('#loss-final','Final '+data[data.length-1].total.toFixed(3));setText('#tune-note',tuning?`${state.result.shots} 个正常支持节点 · 25 轮 · 原型位移 ${t.prototype_shift.toFixed(4)} · 骨干冻结`:'301 轮真实日志 · BCE + 原型对齐 · 无曲线平滑。');}
function renderCurve(){const m=state.result.metrics;const roc=state.curve==='roc';chart('#curve-chart',[{points:roc?m.roc:m.pr,color:'#398f7f',name:roc?'ROC':'Precision-Recall'}],{xlabel:roc?'False positive rate':'Recall',ylabel:roc?'True positive rate':'Precision',baseline:roc?[[0,0],[1,1]]:[[0,m.prevalence],[1,m.prevalence]]});setText('#curve-note',roc?'虚线为随机排序基线 · AUROC 与高风险比例无关。':`虚线为评价集异常占比 ${pct(m.prevalence)} · AUPRC 使用 average precision (AP)。`);}
function renderComparison(){const r=state.result;setText('#compare-setting',`${r.dataset.name} · ${r.mode==='zero'?'Zero-shot':r.shots+'-shot 正常节点调优'} · Facebook 预训练`);setText('#paper-table',r.paper.table);setText('#comparison-note',r.paper.note+(r.dataset.id==='amazon'?' 本地 Amazon 节点数与原文表格有差异。':''));$('#comparison-bars').innerHTML=['auroc','auprc'].map(key=>{const actual=r.metrics[key],paper=r.paper[key],delta=(actual-paper)*100;return `<div class="comparison-bar"><div class="comparison-bar-head"><b>${key.toUpperCase()}</b><span class="delta">${delta>=0?'+':''}${delta.toFixed(2)} 个百分点</span></div><div class="bar-row"><div class="bar-bg"><div class="bar-fill" style="width:${actual*100}%"></div></div><span class="bar-number">${actual.toFixed(4)}</span></div><div class="bar-row"><div class="bar-bg"><div class="bar-fill paper" style="width:${paper*100}%"></div></div><span class="bar-number">${paper.toFixed(4)}</span></div></div>`;}).join('');}
function renderProvenance(){const r=state.result,p=r.provenance;setText('#provenance-summary',`Seed ${r.seed} · Facebook ${r.training.epochs} 轮。权重与数据均记录 SHA256，可导出全部 ${fmt(r.nodes.length)} 个节点的真实分数。`);$('#provenance-details').innerHTML=`<p><b>数据文件</b>${esc(r.dataset.file)}<br>原始维度（论文）：${r.dataset.original_features}；实际 SVD 输入：${r.dataset.features}<br>邻接非零项：${fmt(r.dataset.adjacency_entries)}；去重无向边：${fmt(r.dataset.edges)}<br>${esc(r.dataset.description)}</p><p><b>模型与目标图</b>${esc(p.implementation)}<br>${esc(p.score_formula)}<br>${esc(p.evaluation)}<br>支持节点：${r.support_ids.length?r.support_ids.map(id=>'#'+id).join(', '):'无'}<br>模型计算 ${r.inference_seconds.toFixed(3)}s；含可视化总计 ${r.total_seconds.toFixed(2)}s</p><p><b>图展示与阈值</b>${esc(r.graph.sampling)}。${esc(p.threshold)}<br>全图的预测高风险节点数：${Math.ceil(r.nodes.length*state.budget/100)}。</p><p><b>降维协议</b>${esc(r.projection.note)}<br>t-SNE · random_state=0 · perplexity=${r.projection.perplexity}<br>不同视图与不同运行之间不可直接比较坐标距离。</p><p class="hashes"><b>实验指纹</b>数据 SHA256：<code>${p.dataset_sha256}</code><br>权重 SHA256：<code>${p.checkpoint_sha256}</code><br>官方 commit：<code>${p.upstream_commit}</code><br><a href="https://drive.google.com/drive/folders/1SSWgFRdth3U44_IMRnW775B1l-bjQATW" target="_blank" rel="noreferrer">官方对齐数据</a> · <a href="${p.repository}" target="_blank" rel="noreferrer">官方仓库</a> · <a href="${r.paper.url}" target="_blank" rel="noreferrer">论文 v2</a></p>`;}
function render(result,fresh=false){state.result=result;const order=[...result.nodes].sort((a,b)=>b.score-a.score||a.id-b.id);order.forEach((n,rank)=>n.rank=rank);state.node=order[0].id;
 setText('#stat-nodes',fmt(result.dataset.nodes));setText('#stat-edges',fmt(result.dataset.edges));setText('#stat-features',result.dataset.features.toString().padStart(2,'0'));setText('#stat-ratio',pct(result.dataset.anomaly_rate));setText('#stat-anomaly-note',`${fmt(result.dataset.anomalies)} 个真实异常节点 · 仅作评价`);setText('#stat-feature-note',`原始 ${result.dataset.original_features} 维 → 官方 SVD 对齐`);setText('#graph-dataset',result.dataset.name);setText('#graph-mode',result.mode==='zero'?'ZERO-SHOT':result.shots+'-SHOT');setText('#graph-sample-note',result.graph.sampled?`采样子图 ${fmt(result.graph.nodes.length)} / ${fmt(result.nodes.length)} 节点 · ${fmt(result.graph.edges.length)} 边`:`完整图 · ${fmt(result.graph.nodes.length)} 节点 / ${fmt(result.graph.edges.length)} 边`);setText('#train-epochs',result.training.epochs);setText('#auroc',result.metrics.auroc.toFixed(4));setText('#auprc',result.metrics.auprc.toFixed(4));setText('#eval-scope',`${fmt(result.metrics.evaluation_nodes)} 个评价节点${result.shots?' · 排除 '+result.shots+' 个支持节点':''}`);
 graphPlot.set(result.graph.nodes,result.graph.edges);renderScatter();renderRisk();selectNode(state.node);renderLoss();renderCurve();renderComparison();renderProvenance();const date=new Date(result.created_at).toLocaleString('zh-CN',{hour12:false});$('#result-status').innerHTML=`<span class="status-dot"></span><b>线上回放 · 已保存的真实运行</b> · ${esc(date)} · 原运行模型计算 ${duration(result.inference_seconds)}`;$('#export-btn').disabled=false;$('#results').hidden=false;$('#results').classList.remove('loading');$('#empty-state').hidden=true;
}
async function loadResult(fresh=false){const token=++state.request;$('#results').classList.add('loading');$('#empty-state').hidden=true;$('#export-btn').disabled=true;try{const result=await readSavedRun();if(token!==state.request)return;render(result,fresh);}catch(error){if(token!==state.request)return;state.result=null;$('#results').hidden=true;$('#empty-state').hidden=false;setText('#empty-message',error.message);setText('#result-status','结果加载失败 · 请重试');}}
function setBusy(busy){state.busy=busy;$('#run-btn').disabled=busy;$('#dataset').disabled=busy;$('#shots').disabled=busy||state.mode==='zero';$$('#mode-switch button').forEach(b=>b.disabled=busy);$('#progress-panel').hidden=!busy;}
async function run(){
 if(state.busy)return;
 setBusy(true);
 try { await loadResult(); if(state.result)toast('已载入保存的真实实验；线上未重新执行模型。'); }
 finally { setBusy(false); }
}
$('#dataset').addEventListener('change',e=>{state.dataset=e.target.value;loadResult();});
$$('#mode-switch button').forEach(b=>b.addEventListener('click',()=>{state.mode=b.dataset.mode;choose('#mode-switch','mode',state.mode);$('.controls').classList.toggle('few',state.mode==='few');$('#shots').disabled=state.mode==='zero';loadResult();}));
$('#shots').addEventListener('change',e=>{state.shots=Number(e.target.value);loadResult();});
$('#run-btn').addEventListener('click',run);
$$('#feature-switch button').forEach(b=>b.addEventListener('click',()=>{state.space=b.dataset.space;choose('#feature-switch','space',state.space);if(state.result)renderScatter();}));
$$('#loss-switch button').forEach(b=>b.addEventListener('click',()=>{state.loss=b.dataset.loss;choose('#loss-switch','loss',state.loss);if(state.result)renderLoss();}));
$$('#curve-switch button').forEach(b=>b.addEventListener('click',()=>{state.curve=b.dataset.curve;choose('#curve-switch','curve',state.curve);if(state.result)renderCurve();}));
$('#budget').addEventListener('input',e=>{state.budget=Number(e.target.value);setText('#budget-value',state.budget+'%');if(state.result){renderRisk();selectNode(state.node);renderProvenance();}});
$('#show-edges').addEventListener('change',()=>graphPlot.draw());
$('#graph-reset').addEventListener('click',()=>graphPlot.reset());$('#feature-reset').addEventListener('click',()=>scatterPlot.reset());$('#graph-zoom-in').addEventListener('click',()=>graphPlot.zoom(1.25));$('#graph-zoom-out').addEventListener('click',()=>graphPlot.zoom(.8));
$('#present-btn').addEventListener('click',()=>{document.body.classList.toggle('presenting');$('#present-btn').setAttribute('aria-pressed',String(document.body.classList.contains('presenting')));});
function download(filename,content,type){const blob=new Blob([content],{type});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('#export-btn').addEventListener('click',()=>{const r=state.result;if(!r)return;const csv='\ufeffnode_id,anomaly_score,risk_percentile,true_label,prediction,is_support,evaluated,degree\r\n'+r.nodes.map(n=>[n.id,n.score,n.risk,n.label,highRisk(n)?1:0,n.support?1:0,n.support?0:1,n.degree].join(',')).join('\r\n');download(`${r.dataset.id}_${r.mode}_${r.shots}shot_budget${state.budget}.csv`,csv,'text/csv;charset=utf-8');toast('已导出全图真实节点分数。');});
$('#export-json').addEventListener('click',()=>{if(!state.result)return;download(`${state.result.dataset.id}_${state.result.mode}_experiment.json`,JSON.stringify({...state.result,display_risk_budget:state.budget},null,2),'application/json');toast('已导出含协议和实验指纹的完整结果。');});
const navObserver=new IntersectionObserver(entries=>{const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio);if(visible.length){$$('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+visible[0].target.id));}},{rootMargin:'-5% 0px -55% 0px',threshold:[0,.2,.5]});
['overview','graph-section','feature-section','evaluation','protocol'].forEach(id=>navObserver.observe(document.getElementById(id)));
loadResult();
