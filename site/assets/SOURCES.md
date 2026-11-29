# 素材来源

`whale.jpg`：用户提供并指定用于网站的角色插画，保留原始图像。

[原始图片链接](https://img.36krcdn.com/hsossms/20260820/v2_1a2ca770bcdb4a5b846e9dc6a8bc5ee7@6119835_oswg791280oswg690oswg1215_img_000?x-oss-process=image/format,jpg/interlace,1)

此链接为图片托管地址，不构成作者身份或开放许可声明。仓库不对该插画主张原创或再许可。

## 透明背景展示版本

`whale-cutout.webp`：根据用户提供的 `whale.jpg`，使用内置图像工具制作透明背景展示版本，再编码为 WebP。沿用原设定与姿态，AI 处理可能改变局部细节；不是对原图逐像素抠图的声明。网站未声明对原角色或插画拥有权利。

[原图所在报道](https://eu.36kr.com/en/p/3947452108789632)

处理提示词要点：移除白色背景和窄黑边；保留蓝发、鲸尾、女仆装、姿态及全身构图；透明 alpha 背景。

## Q 版插画

`whale-chibi.jpg`：鲸鱼娘“正在思考”表情，用于搜索无结果状态。

- [来源报道](https://www.gamersky.com/news/202608/2190273.shtml)
- [图片地址](https://img1.gamersky.com/image2026/08/20260817_zy_red_164_2/1127_S.jpg)

原页面未明确标注绘者或开放许可；来源记录不构成再许可声明。

## 分享封面

`social-cover.png`：本站生成的蓝白鲸尾主题分享封面，用于 Open Graph 分享预览。

## 首页水光背景

`ocean-light-v1.webp`：2026-09-20 使用内置图像生成工具生成的装饰背景，WebP 编码，不替换原有鲸鱼娘立绘。用于首页插画背后的低透明度水光纹理。

提示词要点：冰蓝水下焦散、半透明流动丝带、右侧深海蓝、左侧留白；无文字、无角色、无金色。完整提示词见 `ocean-light-v1-prompt.txt`。


## 编辑部视觉改版（2026-09-20）

- 角色设计：根据站点所有者提供的信息，署名 [ZipZipPipe](https://space.bilibili.com/4168597/dynamic)。此署名不代表下列衍生插画均由该作者绘制。
- `whale-editor.webp`：用户提供持清单与钢笔的立绘，内置图像工具移除背景，再编码为 WebP；可能改变局部细节，非逐像素抠图。该张用户提供的衍生图未独立核实绘者。
- `whale-states.webp`：内置图像工具生成的 Q 版延展素材，阅读、搜索、完成、迷路四种状态；非原画师原作。CSS 使用四宫格背景定位展示各状态。
- 生成约束：蓝色辫发、鲸鳍耳、鲸尾、蓝白女仆服、笔记本与钢笔；二维动漫线稿，透明背景，避免写实水纹和场景。状态图根据已确认的四宫格概念稿移除背景和光晕。
- 首页取消水光摄影式背景，改为 CSS 淡网格、紫蓝色块和细线。

这些处理记录不构成对原角色或用户提供插画的原创、授权或再许可声明。

## 首页看板图（2026-09-20）

`whale-hero-v2.webp`：以站点所有者在本轮会话中提供的蓝发鲸尾女仆立绘作为角色与服装参考，使用内置图像生成工具扩展为宽幅首页场景，再按首页首屏比例裁切并压缩为 WebP。画面把角色放在右侧，左侧留出标题与按钮区域，并加入蓝白海洋、星光、轻量 UI / 数据流等 AI Infra 装饰。

- 角色参考：用户提供图片；仓库不对原角色设计或参考插画主张原创、授权或再许可。
- 宽幅场景：AI 延展素材，并非原画师原作。
- 网页处理：1000 × 450 WebP；桌面使用整幅看板，移动端由 CSS 使用右侧焦点裁切，不额外下载第二张大图。\n- 仓库内以 `site/asset-payloads/whale-hero-v2/` 的文本分片保存该 WebP，构建时校验 SHA-256 后还原为单张网页资源；这是仓库传输层实现，不改变浏览器端的资源数量。
- `whale-editor.webp` 继续保留为此前首页版本的历史素材；`whale-states.webp` 继续用于阅读、搜索、完成与 404 等 Q 版状态。


## 高清看板与构图优化（2026-09-23）

`whale-hero-v3.webp`：基于 v2 场景通过内置图像编辑工具重建清晰线稿、眼睛、发丝和服饰细节，再调整构图，使头饰完整露出并保留顶部天空。AI 编辑可能改变局部细节，并非无损超分辨率或原画师原作；角色设计署名仍按上文记录。

- 原生输出与网页尺寸：1774 × 887；WebP quality 90，未插值放大。
- 完整生成结果先保留原生像素，再仅转换网页编码；桌面以顶部对齐，手机以右侧人物为焦点。
- 提示词摘要：保留蓝发鲸尾女仆身份、微笑蓝眼、蓝白服装、伸手姿势与海洋科技背景；清晰二维动漫线稿；左侧为标题留白；完整头饰，上方约 10% 天空；无文字和水印。
- v2 保留用于历史记录，新首页使用 v3。


## 办公桌场景看板（2026-10-24）

`whale-workspace-v1.jpg`：取自 [AATINF/deepseek-whale-girl-assets · featured/C77.jpg](https://github.com/AATINF/deepseek-whale-girl-assets/blob/main/featured/C77.jpg)，素材名“成熟·办公桌场景壁纸”。社区通过 wan2.7-image 生成，不是手绘原作。本站直接保存原 JPEG（2048 × 1152），未重绘人物；首页通过 CSS 渐变与响应式裁切适配标题区域。原有 v3 保留为历史素材。

- 素材发布与生成：AATINF；[使用说明](https://github.com/AATINF/deepseek-whale-girl-assets#授权与署名)。
- 角色参考：TreapGoGo/deepseek-whale-girl，Copyright (c) 2026 TreapGoGo；参考仓库按 MIT License 提供。许可原文保存在 [TREAPGOGO-LICENSE.txt](TREAPGOGO-LICENSE.txt)。此记录仅说明上游声明，不对其他角色图或整个社区形象追加授权。

- 上游固定版本：a7e58d261885e12a7652d4677e1412edbab557e8；图片 SHA-256：18dc5a1d5f16e6383d01c9b79ca9bfad15cbba1b661d2a0cc82916e51b0cb783。


## 用户指定素材（2026-10-24）

- `whale-standing-user.png`：站点所有者提供并选定的蓝发鲸鱼娘全身立绘，270 × 480。文件原样保存；本站没有生成、重绘或放大原图。未提供原作品链接及作者信息，不追加原创或开放许可声明。
- `whale-chibi-loop.mp4`：由用户提供的《【哲风壁纸】deepseek-Q版.mp4》转为网页版本。原始视频 2560 × 1440 / 60 fps / 35.5 秒；网页版本 640 × 360 / 20 fps / H.264，保留完整时长与画幅，去除音轨，开启 faststart。来源名称沿用用户提供的文件名，不将平台名称推定为原作者。
- `whale-chibi-poster.jpg`：从网页视频第 3 秒提取的静态封面。减少动态效果、禁用 JavaScript 或未进入可视区域时保留静态展示。
- 上一版办公桌插画和此前看板仅作为历史素材保留，首页改用本节两份用户指定素材。

## 大模型推理笔记（2026-11-29）

三张插画以站点所有者提供的全身立绘和近景头像为参考，由内置图像生成工具按新姿势绘制。保留低饱和灰蓝配色、白色发带和侧鳍，输出带透明通道的 WebP。

- `whale-note-home.webp`（352 × 440），首页右侧抱合上的笔记本，朝向站名。
- `whale-note-guide.webp`（280 × 280），阅读地图左侧低头翻页。
- `whale-note-avatar.webp`（96 × 96），文章署名使用的近景头像。
- `whale-note-archive.webp`（288 × 263），以首页抱书和阅读地图翻书两张图为参考，由内置图像工具生成整理索引卡片的半身姿势，透明 WebP，用于文章目录标题右侧。

上一版 Q 版动画移到插画来源页，点击播放。

## 标题字体

- [Inter](https://rsms.me/inter/) 使用 Google Fonts 提供的 500 字重拉丁语子集，许可原文见 [INTER-OFL.txt](INTER-OFL.txt)。
- [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC) 使用 Google Fonts 按已有文章标题字符生成的 500 字重子集，许可原文见 [NOTO-SANS-SC-OFL.txt](NOTO-SANS-SC-OFL.txt)。新标题中的子集外字符按本地字体栈显示。
- [Noto Serif SC](https://fonts.google.com/noto/specimen/Noto+Serif+SC) 使用 650 字重 WOFF2 子集，覆盖当前文章标题和常用栏目字样。子集外的字符由本地字体栈补齐。许可见 [NOTO-SERIF-SC-OFL.txt](NOTO-SERIF-SC-OFL.txt)。
