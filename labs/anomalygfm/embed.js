/* This script is loaded only by paper05. No iframe or data request until click. */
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
