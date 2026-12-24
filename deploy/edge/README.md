# DriveAgent-3D 桌面公开站

[首页](https://chunecnu.github.io/DriveAgent-3D/#home) · [自定义评测](https://chunecnu.github.io/DriveAgent-3D/#workbench) · [多场景回放](https://chunecnu.github.io/DriveAgent-3D/#workbench/seg)

GitHub Pages 从 main 分支的 docs 目录发布。工作台在浏览器解码点云并检索评测归档。点云数据使用 Cloudflare Workers 静态资源，GPT 由独立 Worker 调用 OpenAI Responses API。桌面应用、工作站、内网穿透和本地 GPU 均不在公开站的请求路径中。

[全量分析和三库采样对照](../../docs/full-analysis.md) 使用模块 Worker 在浏览器处理全量统计。个人数据从本机文件分块读取。分析工作台和全量分析使用独立工具字段，复用同一云端服务与记账上限。

## 可复核范围

| 入口 | 数据来源与边界 |
| --- | --- |
| 分割评测 | nuScenes 验证集 6,019 帧、5 份预测，SemanticKITTI 序列 08 共 4,071 帧、4 份预测。两者合计 627,006,273 个有效点。 |
| 分组与事件 | 逐点混淆、距离、方位、点数、速度、时间轴、失效规则、事件归并、动态目标和动静态错分。没有样本的分组不能当作零召回。 |
| 多场景回放、联合感知、场景问答 | nuScenes 共 850 个场景、34,149 个激光雷达关键帧，可选全部、单个或多个场景。帧序号从 1 开始。SemanticKITTI 用原始扫描号，从 0 开始。 |
| 联合模型 | nuScenes 的 6,019 帧单帧与多帧 LitePT-S DetSeg 配对预测，覆盖 158,253 个目标帧。回放可切换图层、分数和类别。[联合诊断](../../docs/diagnostics.md#trace)可核对逐点语义、检测框与在线 ID，并在冻结检测后对照关联策略。 |
| 驾驶影响与复核预算 | [驾驶影响](../../docs/diagnostics.md#response)区分恢复起点与确认帧。[无标注挖掘](../../docs/diagnostics.md#blind)先选候选，后用归档真值验收。自带无标签 JSONL 只生成候选与送标清单。 |
| 其他归档 | 检测对照限已对齐的 scene-0003 第 1 帧。跟踪有 2 个场景的 27 条轨迹。3D 占用原生预测来自 scene-0001 的 40 帧，其他场景按现有数据展示标注，0.8 米预览只用于显示。4D 占用为 4 个已有预测窗口。 |
| Waymo | 公开示例仅提供两个场景、50 帧的汇总评测。使用自己的 3D `.dascan` 可直接在浏览器回放，三库对照需加载本机归档。盲选可配套导入同版本 `.damine` 或用 3D 归档在本机逐帧计算。主动提问时会发送输入文字与所需统计摘要。公开站不提供原始 Waymo 数据、相机图像或模型权重。 |
| 报告 | 分割报告按实际选择生成，包含点云、统计和定位信息。可下载独立 HTML、用浏览器打印为 PDF、导出 CSV 和 JSON 明细。手动保存的案例在当前浏览器本地，使用定位链接可以分享数据位置。 |

### 交互路径

1. 在「快捷实例」打开跨模型案例。核对 scene-0931 第 20 帧同一实例的 13 个真值点。询问「整个验证集里有多少行人片段被所有模型分成了环境」，检查统计后仍停在第 20 帧。
2. 逐帧切换后追问「刚切换的这一帧和上一帧命中点数一样吗」。工具依据应显示新的帧号。
3. 自选数据集、模型和场景。切到分组统计或动态目标，换类别、范围及行为，再导出报告。行为和遮挡仅提供复核线索。
4. 在「感知回放」进入多场景与帧段。连续回放按场景边界切换，速度和实例轨迹不可跨场景衔接。
5. 在「驾驶影响」复核 scene-0795 的卡车。连续 3 帧点召回率严格大于 50% 后确认恢复，起点记在这 3 帧的第一帧。这里第 32 帧是起点，第 34 帧才确认。另一个「疑似遮挡后恢复」专题从点数恢复后检查连续 3 帧召回率 ≥ 50%。

## 运维与数据更新

- 数据构建工具位于 tools 下的 build_public_*.py。核对数据来源和公开范围后再构建。评测、点云、场景与任务按相同帧索引发布。build_public_cover.py 从已有首页数据抽取首屏单帧。
- 场景目录名按字典序排列，每 215 个场景分为一组，每 8 帧一个 gzip 数据块。完整场景存放在 driveagent-scenes-0 到 driveagent-scenes-3 的静态资源目录，分割评测完整点云使用 driveagent-lidar。资源目录需配置允许站点来源的跨域响应头。路径见 docs/app/scenes.js 与 cloud.js。
- 每次更新先检查所有分组，再上传静态资源并验证线上取回的数据。确认各组部署成功后再增加 docs/tasks/release.json 的 released。更新模块版本参数并发布 Pages，避免客户端沿用旧索引。保留与旧版兼容的数据，直到浏览器缓存失效。
- 首次部署使用 wrangler.toml 的本地副本，按账户填写 D1 绑定，应用 schema.sql，使用 Wrangler secret 设置 OPENAI_API_KEY。若还运行旧版配对工作台，另配同一私有 BRIDGE 并启用共享记账。严禁将密钥、凭证、运行日志或配对文件加入公开仓库。
- 公开访客共享每个北京时间自然月 50 美元的应用额度。工具规划和回答分开预留，按实际返回的用量结算。无法确定用量时保留预留，避免未知消耗造成超支。价格变化时需复核 worker.mjs 的计价和预留。该限额不覆盖其他客户端对同一账户的直接调用。
- Worker 限制输入长度、模型、请求频率和工具参数。D1 账本独立于网页，公开用户不能指定密钥或模型。对话由浏览器提交给 Worker 再调用 OpenAI。只提交可公开的评测信息。用户可展开本轮依据复核，受浏览器控制的归档证据不用于服务端授权。
- 超额或服务异常时仍可操作已发布的分析与回放。分割完整点云获取失败时会标记为预览，不用显示抽样计算全量指标。免费资源有额度与地区网络限制，不承诺无中断访问。

## 验证

以下在仓库根目录运行。离线检查使用 Node.js 22、Python 3、NumPy。浏览器测试需要 Chrome 和 Playwright。线上 GPT 测试只能显式加上 --gpt 才会扣除共享额度。

```sh
node tests/check_public_archive.mjs
node tests/check_public_gateway.mjs
python tests/check_public_points.py "$FULL_CLOUD_DIR"
python tests/check_public_scenes.py "$SCENE_GROUPS_DIR"
python tests/check_public_desktop.py --public
python tests/check_public_tasks.py --public --shards
python tests/check_public_prompts.py --gpt
```

需要复测单个案例时可运行 `python tests/check_public_prompts.py --gpt --only compare`。最后一个问题会在移动一帧后执行，测试会检查工具依据与当前画面是否一致。
