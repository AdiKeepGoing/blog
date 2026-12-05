# AnomalyGFM 静态实验展示

部署在 Hexo/GitHub Pages。这里按所选配置读取 `data/` 中的真实已保存结果，没有 Python API，也不重新计算模型。

保持原演示的图结构、节点洞察、特征/残差/原型投影、训练曲线、ROC/PR、CSV/JSON导出。在线按钮只载入已保存结果。

`manifest.json` 记录12个原始JSON的SHA256与配置。JSON直接复制，无数值重写。`anomalygfm-reproduction.zip` 提供本地代码、权重和结果；先运行 setup_data.py 下载作者数据再启动。

博客首页不引用这里的脚本、样式和数据；paper05只载入约1KB的embed.js，点击后才创建独立iframe。实验页初次只请求Disney Zero-shot。切换到其他配置才请求对应JSON，最多缓存3组。

更新：在仓库根运行 `python tools/export-anomalygfm.py --source <本地reproduction目录> --destination source/labs/anomalygfm`，再 `npm run build`。修改后保留在线回放说明，勿将载入缓存说成重新推理。
