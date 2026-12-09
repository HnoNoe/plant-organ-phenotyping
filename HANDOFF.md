# GeoProMatch 交接文档（给下一个 AI / 维护者）

> 本文档的目的是：换一个 AI（或人）也能在 1 小时内接手本项目，不踩我们已经踩过的坑。
> 最后更新：2026-12-09。读完后请先看「验证清单」自己跑一遍，别信任何未验证的说法（包括本文）。

---

## 1. 项目一句话

手机绕植株拍视频 → 抽帧 → COLMAP 重建稠密点云 → Web 面板查看 + 器官级表型分析。
核心物理约定：**橙色尺子平躺在地面上，尺子平面法向 = 重力真值**，一切坐标系围绕它建立。

仓库：github.com/HnoNoe/plant-organ-phenotyping（main 分支）
本地路径（Windows）：`D:\桌面\04_项目开发\workplace\plant-organ-phenotyping`
WSL 内路径：`/mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping`

## 2. 环境铁律（全部血泪验证过）

| 事项 | 规则 |
|---|---|
| 写文件工具 | Write/Edit **必须用 Windows 路径** `D:\...`，写 `/mnt/d/...` 会静默丢文件 |
| Bash | 是 Git Bash，仓库操作 `cd "/d/桌面/04_项目开发/workplace/plant-organ-phenotyping"` |
| Bash heredoc | 超过 ~148 行会被截断，长脚本先 Write 成文件再跑 |
| Python 环境 | WSL Ubuntu-24.04 + conda 环境 `t2`（MinkowskiEngine/pointnet2/torch-scatter 已编译好） |
| 面板服务 | 跑在 WSL 里（Windows 原生访问不了 \\wsl.localhost 的 conda） |
| GitHub 推送 | 直连 DNS 被污染：`git -c http.sslVerify=false push https://github.com@140.82.112.4/HnoNoe/plant-organ-phenotyping.git main`，连接 reset 就挂后台循环重试 |

面板服务重启（唯一可靠的长存方式）：
```bash
wsl -d Ubuntu-24.04 -e bash -lc "source ~/miniconda3/etc/profile.d/conda.sh && conda activate t2 && cd ~/ && exec python /mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping/tools/panel/server.py"
```
（run_in_background + disable_timeout；只在改了 server.py 时才需要重启，改 viewer.html 不用）

## 3. 面板（localhost:8613）

- `index.html`（根路径）：旧主面板，z-up 显示 fused_cropped.ply + 器官标签，用户已基本弃用
- `viewer.html`（/viewer.html）：**纯点云查看器，当前主力**。显示 fused.ply 原始重建（40 万点降采样）
- API：`/api/segments`（段列表）、`/api/fullcloud/<seg>`（uint32 n + n×6 f32：x,y,z,r,g,b，原始坐标，seed 0 降采样，按 mtime 缓存）、`/api/snap`（POST 原始 PNG 字节，存到 results/_panel_snap.png）、`/api/anchor/<seg>`

### viewer.html 建系逻辑（2026-12-09 已修复验证，勿回退）

1. RGB 阈值提橙色点：`r>140 && r>g+25 && g>b+20 && b<130`；<2000 个点则 fallback 原样显示
2. 全量橙色点 3×3 协方差，**幂迭代求两个最大特征向量，叉积得最小特征向量 = 法向**
   （RANSAC 会被橙色噪声吸进错误平面，已废弃，别改回去）
3. `cc` = 橙色点投影中位数；全部点多数在 cc 上方则翻转法向
4. 行基 R=[e1,e2,n]，e1 = n×[1,0,0]（n≈x 时换 [0,1,0]）
5. **竖直坐标放 pos[1]（three.js y-up），网格 GridHelper 在 y=0**
   （之前放 pos[2] 导致地面竖成墙，这是第二个 bug）

页面有 `window._up = [nx,ny,nz,cc]` 探针，`stat` 行显示点数和植株/地面分类计数。

## 4. 无 GPU 截图验证回路（RC 远程环境必须用这个）

客户端不能截图，验证渲染靠这套快照回路：
1. 内建浏览器 evaluate：`location.reload()`，等 20s
2. evaluate 点段名（`.seg` 列表 find textContent 包含），等 ~20s
3. 读 `window._up` 和 `stat`
4. evaluate：`document.getElementById('vside').click(); renderer.setSize(1280,800); camera.aspect=1280/800; camera.updateProjectionMatrix(); renderer.render(scene,camera); window._snapUrl=document.getElementById('gl').toDataURL('image/png')`
5. evaluate 回传：`var b=atob(window._snapUrl.slice(22)); var a=new Uint8Array(b.length); for(var i=0;i<b.length;i++)a[i]=b.charCodeAt(i); fetch('http://localhost:8613/api/snap',{method:'POST',body:a})`
6. `ReadMediaFile results/_panel_snap.png`
7. **判据用侧视图**：橙色尺子平躺在网格地面 = 通过。3/4 视图容易误判，别用。

用户自己的浏览器标签页（browser-d5c9a9df 开头）**别动**，在 agent 开的测试标签页里做验证。

## 5. 已确证的物理事实

- 拍照协议（视频帧实证 results/frame_check.jpg）：手机俯视环绕，橙尺平躺碎石地面
- fused.ply 全部完好未损毁（12-05 后 0 修改）；早期"损毁"是 12-05 锚点圆柱 crop（0.25m 半径切断伸出叶片）+ 12-09 早上批量重跑的 49 个 labeled_cloud.npz
- 原始 COLMAP 重建**不是 z-up**，每段倾斜不同，必须逐段建系
- Python 验证脚本流程 = viewer.html 现在的 JS 流程，plant03/07/14 侧视快照均通过

## 6. 管线状态

- 视频→帧→COLMAP 稠密重建：49 段完成（fg01h1 等 16 段无 fused.ply，接口 404，viewer 已做防御）
- 器官分割（MinkowskiEngine/pointnet2）：茄子样本分割成功，官方 Area_2（254 株）评测跑通过
- 叶片表型测量（叶面积/叶长/叶倾角）：整株级别有，器官级是待办
- 尺子真值解析几何（像素尺寸→物理尺寸）：用户明确要求每段正常步骤之后加，**未做**
- 跨视图叶片身份匹配（projection_hungarian）：老师代码的核心创新，**未移植**
- 合成数据基准 + 参数扫描：**未做**
- 全云地板剥离 + 放大半径重切 plant-only dense.npy（修 12-05 crop 切断叶片问题）：用户未拍板，**先不动**

## 7. 用户偏好（很重要）

- 要**流程化的系统**，鄙视一次性脚本；新功能要进 tools/panel/ 或正式模块，能复用
- 回复要点：先给结果和证据图，话少，不复述过程；被骂了先修别解释
- 数据安全：fused.ply 是原始数据，任何 crop/覆盖前先备份；恢复途径要留好
- 涉及 GPU 长任务注意别在用户工作时段把机器卡死（用户早上要用电脑）

## 8. 验证清单（接手后先跑）

1. `curl -s http://localhost:8613/api/anchor/plant03_v1` → 有 anchor+scale+plane_normal
2. `curl -s http://localhost:8613/api/fullcloud/plant03_v1 -o /tmp/fc.bin && ls -la /tmp/fc.bin` ≈ 9.6MB
3. 浏览器开 viewer.html 点 plant03_v1，侧视：尺子平躺、植株向上
4. `git -c http.sslVerify=false push ...` 试推一次（无新提交会提示 up-to-date 也算通）
