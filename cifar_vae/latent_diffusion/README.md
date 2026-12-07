# 浏览器中的 CIFAR-10 潜空间条件扩散与 CFG 评估探索（题目 6–8 及拓展）

[打开交互网页](https://banligegit.github.io/mini-ddpm/cifar-vae/latent-diffusion/)。本页面承接题目 5 选定的 `16 × 16 × 4` 卷积 VAE（权重 SHA-256 `0ebb7aa8…`，直接复用上级目录已部署的 `../models/best-decoder16.onnx`），汇总展示：

1. **浏览器实时同种子四路推理对照**：加载题目 8 的 16,000 步 EMA `16 × 16` 条件扩散模型（`cond-16x16.onnx`，815,652 参数，opset 17），对任意目标类别（`0–9`）与随机种子，在同一份初始高斯噪声上并行执行 20 步确定性 DDIM，实时对比：
   - 标准强引导 `s = 6.0`
   - 前弱后强递增调度 `2(8) → 6(12)`（避开前 8 步 $\bar{\alpha}_t \le 0.0174$ 高噪放大锁定区）
   - 去噪空间正交投影与重标定 `APG + x̂₀ (η = 0, φ = 0.5)`
   - 协同组合 `2(8) → 6(12) + APG + x̂₀`
   并支持一键切换 **`4 × 4` 拼图随机打乱视角**，直观检验打碎全局几何轮廓后局部色块的类别可辨度与极端像素饱和率（`RGB ≤ 5` 或 `≥ 250` 占比）。
2. **题目 6–8 与拓展探索完整实验脉络**：涵盖像素空间 vs `16 × 16` 潜空间（题 6）、`16 × 16` vs `8 × 8` 潜空间与 5 档 KL 权重 $\beta$ 错位扫描（题 7）、CFG 帕累托权衡与 50 张错例人工复核（题 8），以及拓展报告中的色彩捷径验证、9 评估器拆解、正向命中率 vs 反向 CAS 剪刀差、20 步切换点因果扫描与 `8 × 8` 失效边界，附四份配图版 PDF 实验报告直链。

## 模型接口与跨语言对齐

`cond-16x16.onnx` 输入 `x` 为 `float32 [B, 4, 16, 16]`，`t` 为 `float32 [B]`（20 步 DDIM 离散时间索引 `999 → 0`），`label` 为 `int64 [B]`（`0–9` 为 CIFAR-10 类别，`10` 为无条件空标签），支持动态批大小（网页端单步以 `B = 8` 合并四路轨迹的条件与无条件分支，20 次会话调用完成四张图采样，随后除以训练集全局缩放系数 `1.0146438672834348` 送入 `best-decoder16.onnx`）。PyTorch FP32 与 ONNX Runtime CPU 跨四路完整轨迹的解码 RGB 最大绝对误差为 `7.75 × 10⁻⁶`。

## 重新导出与自动化浏览器核验

```sh
python cifar_vae/latent_diffusion/export_task678_web.py --task678 /path/to/task678 --site-cifar site/cifar-vae
python -m http.server 8080 --directory site
python cifar_vae/verify_browser.py http://localhost:8080/cifar-vae/
python cifar_vae/latent_diffusion/verify_browser.py http://localhost:8080/cifar-vae/latent-diffusion/
```
