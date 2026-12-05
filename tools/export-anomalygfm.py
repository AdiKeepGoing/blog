"""Export the real saved runs as an isolated, static Hexo lab. Never run training."""
from pathlib import Path
import argparse, hashlib, json, re, shutil, zipfile

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(value, before, after):
    if value.count(before) != 1: raise ValueError('Frontend source changed: '+before[:100])
    return value.replace(before, after, 1)

def export(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'data').mkdir(exist_ok=True)
    for name in ['style.css','readability.css','favicon.svg']:
        shutil.copy2(source/'web'/name, destination/name)
    html=(source/'web/index.html').read_text(encoding='utf-8')
    for name in ['style.css','readability.css','favicon.svg','app.js']:
        html=html.replace('"/'+name+'"','"./'+name+'"')
    html=html.replace('真实模型 · 本地运行','真实实验 · 结果回放').replace('源图 Facebook / PyTorch<br>无网络依赖的演示体验','Facebook 预训练 / PyTorch<br>线上按需读取已保存结果')
    html=html.replace('运行模型推理','载入实验结果').replace('此配置尚无可用结果','此配置的实验结果未能加载').replace('点击“载入实验结果”生成真实输出。','请检查网络后重新载入已保存的真实输出。')
    html=html.replace('模型输出到每一个节点。','模型输出到每一个节点。')
    # Keep functional headings; remove slogan copy and decorative English labels.
    html=re.sub(r'<div class="eyebrow">.*?</div>','',html,flags=re.S)
    html=re.sub(r'<span class="eyebrow">.*?</span>','',html,flags=re.S)
    html=html.replace('<small>GRAPH INTELLIGENCE LAB</small>','').replace('<span class="nav-key">01</span>','')
    html=html.replace('从邻域偏离中，<br>发现异常。','残差与原型')
    html=html.replace('<span>Built to make graphs explainable.</span>','').replace('<span>Real graphs. Real outputs. Clear insights.</span>','')
    html=html.replace('让异常，在图中显现<span>。</span>','AnomalyGFM 论文复现')
    html=html.replace('探索跨图泛化的异常检测，从模型输出到每一个节点。','Facebook 预训练，Disney、Reddit 和 Amazon 跨图评价。')
    html=html.replace('<small>Graph Foundation Model</small>','')
    html=html.replace('看见结果，也看见差距。','实验结果').replace('每一个结果，都有来源。','复现说明')
    html=html.replace('图结构探索','图结构').replace('节点洞察','节点信息').replace('从特征到异常原型','特征与原型')
    html=html.replace('实验工作台','实验概览').replace('图异常检测工作台','图异常检测')
    html=re.sub(r'<div class="intro-badge">.*?</div>','',html,flags=re.S)
    html=html.replace('如实展示','采样与阈值').replace('可追溯运行','运行记录')
    for label in ['NODES','EDGES','FEATURES','ANOMALIES']:
        html=html.replace('<span>'+label+'</span>','')
    html=html.replace('MODEL PREDICTION','预测结果')
    html=replace_once(html,'<section class="controls card"', '''<section class="online-notice" aria-label="在线演示说明"><b>线上展示已完成的真实实验</b><p>切换数据集、Zero/Few-shot、点选节点与特征空间均可交互。此页面不会重新训练或执行 PyTorch 推理；曲线和分数来自保存的 12 组真实运行。</p><a href="./anomalygfm-reproduction.zip" download>下载本地复现包</a><span>代码、固定权重与实验 JSON；首次本地运行需下载作者数据。</span></section><section class="controls card"''')
    html=html.replace('<link rel="stylesheet" href="./readability.css">','<link rel="stylesheet" href="./readability.css"><link rel="stylesheet" href="./online.css">')
    (destination/'index.html').write_text(html,encoding='utf-8')
    js=(source/'web/app.js').read_text(encoding='utf-8')
    start=js.index('async function api(');end=js.index('function highRisk(',start)
    js=js[:start]+'''// At most three configurations are retained. Each request loads one real JSON.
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
''' + js[end:]
    js=replace_once(js,"const result=await api('/api/result?'+query());","const result=await readSavedRun();")
    js=replace_once(js,"${fresh?'本次真实模型运行':'已保存的真实运行'}","线上回放 · 已保存的真实运行")
    js=js.replace('模型计算 ${duration(result.inference_seconds)}','原运行模型计算 ${duration(result.inference_seconds)}')
    js=js.replace("'暂无可用结果 · 请运行模型'","'结果加载失败 · 请重试'")
    start=js.index('async function run()');end=js.index("$('#dataset').addEventListener",start)
    js=js[:start]+'''async function run(){
 if(state.busy)return;
 setBusy(true);
 try { await loadResult(); if(state.result)toast('已载入保存的真实实验；线上未重新执行模型。'); }
 finally { setBusy(false); }
}
''' + js[end:]
    if '/api/' in js: raise ValueError('Static build still calls the Python API')
    (destination/'app.js').write_text(js,encoding='utf-8')
    (destination/'online.css').write_text('''.online-notice{border:1px solid #c5ddd4;background:#f2faf6;border-radius:14px;padding:18px 22px;margin:0 0 20px;color:#294b42;font-size:15px;line-height:1.7}.online-notice b{font-size:16px}.online-notice p{margin:6px 0 10px}.online-notice a{color:#246a55;font-weight:650;text-underline-offset:3px}.online-notice span{display:block;margin-top:5px;color:#57736a;font-size:14px}\n''',encoding='utf-8')
    runs=[]
    for dataset in ['disney','reddit','amazon']:
        for mode,shots in [('zero',0),('few',1),('few',5),('few',10)]:
            name=f'{dataset}_{mode}_{shots}.json';src=source/'artifacts/runs'/name;result=json.loads(src.read_text(encoding='utf-8'))
            assert result['dataset']['id']==dataset and result['mode']==mode and result['shots']==shots
            assert len(result['nodes'])==result['dataset']['nodes']
            dest=destination/'data'/name;shutil.copy2(src,dest)
            runs.append({'file':'data/'+name,'bytes':dest.stat().st_size,'sha256':sha(src),'metrics':result['metrics'],'evaluation_nodes':result['metrics']['evaluation_nodes']})
    # Source + weights + real JSON are downloadable. Large MAT/NPZ inputs stay local.
    with zipfile.ZipFile(destination/'anomalygfm-reproduction.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ['README.md','RESULTS.md','requirements.txt','model.py','pipeline.py','server.py','setup_data.py','export_summary.py','sources.json','start.ps1','启动网页.cmd']:
            archive.write(source/name,'anomalygfm-reproduction/'+name)
        for folder in ['web','tests']:
            for p in (source/folder).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:archive.write(p,'anomalygfm-reproduction/'+str(p.relative_to(source)))
        for p in [source/'artifacts/facebook_seed0.pt',source/'artifacts/training.json',*sorted((source/'artifacts').glob('projection_*.json')),*sorted((source/'artifacts/runs').glob('*.json'))]:
            archive.write(p,'anomalygfm-reproduction/'+str(p.relative_to(source)))
        archive.writestr('anomalygfm-reproduction/首次运行.txt','此包不含官方MAT数据与大体积中间NPZ。安装requirements.txt依赖后，先运行 python setup_data.py 下载作者数据，再双击启动网页.cmd。已有权重及12组JSON可直接用于展示；重新训练使用 python pipeline.py --train --all。数据下载可能需要访问Google Drive。')
    manifest={'kind':'real-model-result-replay','upstream_commit':json.loads((source/'sources.json').read_text(encoding='utf-8'))['commit'],'default_run':'data/disney_zero_0.json','loading':'click-to-create iframe; one result per selection; no homepage model/data loading','runs':runs}
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    (destination/'embed.js').write_text('''/* This script is loaded only by paper05. No iframe or data request until click. */
(() => {
 const button=document.getElementById('anomalygfm-load');
 const host=document.getElementById('anomalygfm-embed');
 if(!button||!host||button.dataset.bound)return;
 button.dataset.bound='true';
 button.addEventListener('click',()=>{
  if(host.querySelector('iframe')){
   host.replaceChildren(); button.textContent='加载交互演示'; button.setAttribute('aria-expanded','false');return;
  }
  const frame=document.createElement('iframe');
  frame.src='/labs/anomalygfm/'; frame.title='AnomalyGFM 真实实验交互展示';
  frame.width='100%'; frame.height='1100'; frame.style.cssText='display:block;border:0;background:#f8fbfc;';
  host.append(frame); button.textContent='收起演示并释放资源'; button.setAttribute('aria-expanded','true');
 });
})();
''',encoding='utf-8')
    (destination/'README.md').write_text('''# AnomalyGFM 静态实验展示

部署在 Hexo/GitHub Pages。这里按所选配置读取 `data/` 中的真实已保存结果，没有 Python API，也不重新计算模型。

保持原演示的图结构、节点洞察、特征/残差/原型投影、训练曲线、ROC/PR、CSV/JSON导出。在线按钮只载入已保存结果。

`manifest.json` 记录12个原始JSON的SHA256与配置。JSON直接复制，无数值重写。`anomalygfm-reproduction.zip` 提供本地代码、权重和结果；先运行 setup_data.py 下载作者数据再启动。

博客首页不引用这里的脚本、样式和数据；paper05只载入约1KB的embed.js，点击后才创建独立iframe。实验页初次只请求Disney Zero-shot。切换到其他配置才请求对应JSON，最多缓存3组。

更新：在仓库根运行 `python tools/export-anomalygfm.py --source <本地reproduction目录> --destination source/labs/anomalygfm`，再 `npm run build`。修改后保留在线回放说明，勿将载入缓存说成重新推理。
''',encoding='utf-8')
    return {'runs':len(runs),'result_bytes':sum(r['bytes'] for r in runs),'default_json_bytes':(destination/'data/disney_zero_0.json').stat().st_size,'download_bytes':(destination/'anomalygfm-reproduction.zip').stat().st_size,'frontend_bytes':sum((destination/f).stat().st_size for f in ['index.html','app.js','style.css','readability.css','online.css','favicon.svg']),'embed_bytes':(destination/'embed.js').stat().st_size}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True,type=Path);parser.add_argument('--destination',required=True,type=Path);args=parser.parse_args()
    print(json.dumps(export(args.source,args.destination),ensure_ascii=True,indent=2))
