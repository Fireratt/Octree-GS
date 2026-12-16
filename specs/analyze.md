# Octree-GS 核心代码与扩展位置

本地版本 `9db64fe`。建议在这里做主原型。它有真实的多层级选择和训练回写，训练、评估、独立推理共用同一份解码器。第一处改动可限制在 [gaussian_renderer/__init__.py:43–153](gaussian_renderer/__init__.py#L43-L153)。下列摘录省略部分注释。接口草案见[系统优化设想](../Possible_Improve.md)。

## 入口与数据流

| 阶段 | 位置 | 需要保留的行为 |
| --- | --- | --- |
| 建模 | [train.py:80–90](train.py#L80-L90)、[scene/__init__.py:81–110](scene/__init__.py#L81-L110) | 从点云构建多层级锚点或加载 PLY 与网络，初始化优化器与训练层级时间表 |
| 训练 | [train.py:140–157](train.py#L140-L157)、[train.py:178–203](train.py#L178-L203) | 先设置当前视图的 LOD，再筛选、解码、渲染、求损失和反向，按计划统计及增删锚点 |
| 训练中评估与训练后渲染 | [train.py:259–261](train.py#L259-L261)、[train.py:314–317](train.py#L314-L317) | 每个新视图重设 LOD。不能沿用上一视图的 `_anchor_mask` |
| 独立推理 | [render.py:48–54](render.py#L48-L54)、[render.py:67–69](render.py#L67-L69)、[render.py:87–95](render.py#L87-L95) | 普通路径与逐层展示共用渲染器，逐层展示改用 `set_anchor_mask_perlevel`。计时从层级选择前开始 |

```python
gaussians.set_anchor_mask(viewpoint_cam.camera_center, iteration, viewpoint_cam.resolution_scale)
voxel_visible_mask = prefilter_voxel(viewpoint_cam, gaussians, pipe, background)
retain_grad = (iteration < opt.update_until and iteration >= 0)
render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)
```

## 1. 八叉树如何落到张量

- [scene/gaussian_model.py:258–297](scene/gaussian_model.py#L258-L297) 的 `set_level` 用相机到点云的距离分位数和分辨率尺度估计参考距离与层数。`octree_sample` 逐层改变体素大小，去重后将各层行拼接。
- [scene/gaussian_model.py:298–350](scene/gaussian_model.py#L298-L350) 初始化 `_anchor[N,3]`、`_anchor_feat[N,F]`、`_offset[N,k,3]`、`_scaling[N,6]`、`_level[N,1]`、`_extra_level[N]`。[scene/gaussian_model.py:372–383](scene/gaussian_model.py#L372-L383) 的 `weed_out` 统计训练相机中满足层级条件的频率，用于初始化和生长候选筛选。
- [scene/gaussian_model.py:385–397](scene/gaussian_model.py#L385-L397) **每帧扫描扁平锚点表**。当前代码没有沿父子指针遍历八叉树。LOD 距离使用层级对应的半体素偏移，MLP 视线则用原锚点位置，两者不应直接复用同一个距离。

```python
anchor_pos = self._anchor + (self.voxel_size/2) / (float(self.fork) ** self._level)
dist = torch.sqrt(torch.sum((anchor_pos - cam_center)**2, dim=1)) * resolution_scale
pred_level = torch.log2(self.standard_dist/dist)/math.log2(self.fork) + self._extra_level

is_training = self.get_color_mlp.training
if self.progressive and is_training:
    coarse_index = np.searchsorted(self.coarse_intervals, iteration) + 1 + self.init_level
else:
    coarse_index = self.levels

int_level = self.map_to_int_level(pred_level, coarse_index - 1)
self._anchor_mask = (self._level.squeeze(dim=1) <= int_level)
```

[arguments/__init__.py:68–80](arguments/__init__.py#L68-L80) 与 [scene/gaussian_model.py:352–370](scene/gaussian_model.py#L352-L370) 中有两个独立开关。`progressive` 配合 [scene/gaussian_model.py:246–257](scene/gaussian_model.py#L246-L257) 限制训练时开放的最高层级。`dist2level` 选择取整规则，默认 `round`，设为 `progressive` 才生成 `_prog_ratio` 和 `transition_mask`。两者要分别测试。

## 2. 两次筛选与一次解码

设层级筛选保留 `L` 行，锚点预筛选后为 `A` 行，不透明度筛选后有 `M` 个高斯。

1. [gaussian_renderer/__init__.py:253–274](gaussian_renderer/__init__.py#L253-L274) 按 `_anchor_mask[N]` 取出 `L` 行锚点做半径测试，再散回全场掩码。可用 `lod_ids[radii_pure > 0]` 直接传递全局行号。若将激活移到收集之后，要保留 [scene/gaussian_model.py:196–201](scene/gaussian_model.py#L196-L201) 的尺度和旋转变换。

```python
visible_mask = pc._anchor_mask.clone()
visible_mask[pc._anchor_mask] = radii_pure > 0
return visible_mask
```

2. [gaussian_renderer/__init__.py:43–91](gaussian_renderer/__init__.py#L43-L91) 构造锚点特征、方向、可选距离、层级和外观。[scene/gaussian_model.py:116–141](scene/gaussian_model.py#L116-L141) 定义可选特征融合及三个独立 MLP。[gaussian_renderer/__init__.py:92–110](gaussian_renderer/__init__.py#L92-L110) 先做 LOD 渐变，再按正值选偏移。渐变系数为零时会改变输出集合。

```python
if pc.dist2level=="progressive":
    prog = pc._prog_ratio[visible_mask]
    transition_mask = pc.transition_mask[visible_mask]
    prog[~transition_mask] = 1.0
    neural_opacity = neural_opacity * prog

neural_opacity = neural_opacity.reshape([-1, 1])
mask = (neural_opacity>0.0)
mask = mask.view(-1)

opacity = neural_opacity[mask]
```

3. [gaussian_renderer/__init__.py:112–153](gaussian_renderer/__init__.py#L112-L153) 仍对全部 `A` 个锚点求颜色和几何。每个偏移有 RGB 三列、尺度与旋转七列。随后将锚点属性复制 `k` 次，拼成 `[A×k,22]` 再压缩。前三个激活尺度乘偏移，后三个乘几何输出的 sigmoid，四元数单独归一化。

```python
concatenated = torch.cat([grid_scaling, anchor], dim=-1)
concatenated_repeated = repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)
concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)
masked = concatenated_all[mask]
scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
```

4. [gaussian_renderer/__init__.py:155–224](gaussian_renderer/__init__.py#L155-L224) 的 `render` 接收五个属性张量，训练时另接收全部 `neural_opacity[A×k,1]` 和 `selection_mask[A×k]`。返回的 `visibility_filter[M]` 表示投影半径为正。它和锚点预筛选掩码属于不同集合。

## 3. 光栅器与反向边界

| 位置 | 实际操作 | 适合放置的观测 |
| --- | --- | --- |
| [光栅器 Python 绑定:225–238](submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py#L225-L238)、[rasterize_points.cu:261–265](submodules/diff-gaussian-rasterization/rasterize_points.cu#L261-L265)、[forward.cu:290–340](submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu#L290-L340) | 锚点过滤通过单独的 CUDA 路径完成 | 记录 `L → A` 和过滤耗时 |
| [光栅器 Python 绑定:92–104](submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py#L92-L104)、[rasterize_points.cu:68–114](submodules/diff-gaussian-rasterization/rasterize_points.cu#L68-L114)、[rasterizer_impl.cu:248–322](submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu#L248-L322) | 保存反向所需缓冲，投影、扫描、复制相交对、排序、混合 | `num_rendered` 是图块相交对数，可能远大于 `M`。第 281 行回读计数 |
| [forward.cu:420–444](submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu#L420-L444) | 通过像素透明度和透射率测试后读取 RGB | 记录真正参与混合的高斯 ID，跨图块去重，估计推迟着色的上限 |
| [rasterizer_impl.cu:451–473](submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu#L451-L473)、[backward.cu:520–553](submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu#L520-L553) | 由像素反传到颜色、屏幕中心、椭圆与不透明度 | 不能只比较图像，增密还依赖屏幕梯度 |

## 4. 训练统计与结构变更

[scene/gaussian_model.py:634–654](scene/gaussian_model.py#L634-L654) 把三层掩码投回长度 `N×k` 的统计表。若保存了全局锚点行号与偏移号，回写目标可直接计算为 `global_anchor * k + slot`。仍须为所有 `A` 行累计访问次数和非负不透明度。[train.py:151–155](train.py#L151-L155) 的体积项覆盖全部 `M` 个高斯，空集合有显式保护。

```python
anchor_visible_mask = anchor_visible_mask.unsqueeze(dim=1).repeat([1, self.n_offsets]).view(-1)
combined_mask = torch.zeros_like(self.offset_gradient_accum, dtype=torch.bool).squeeze(dim=1)
combined_mask[anchor_visible_mask] = offset_selection_mask
temp_mask = combined_mask.clone()
combined_mask[temp_mask] = update_filter

grad_norm = torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
self.offset_gradient_accum[combined_mask] += grad_norm
self.offset_denom[combined_mask] += 1
```

- [scene/gaussian_model.py:717–780](scene/gaussian_model.py#L717-L780) 按层级阈值区分同层生长、下一级生长和偏置调整。[scene/gaussian_model.py:852–904](scene/gaussian_model.py#L852-L904) 重置统计并剪掉低贡献锚点。[scene/gaussian_model.py:656–702](scene/gaussian_model.py#L656-L702) 同步裁剪 Adam 状态、层级和偏置。结构更新后要重新生成索引。
- **复现注意**。[scene/gaussian_model.py:747](scene/gaussian_model.py#L747) 和 [scene/gaussian_model.py:769](scene/gaussian_model.py#L769) 使用 `~self.progressive`。若配置传入 Python 的布尔值，按位取反得到 `-1` 或 `-2`，二者在条件判断中都为真。不要假定这里已按论文描述禁用跨层生长。做等价优化时先保持版本行为，若要修正训练策略应另设实验。
- **首个切入点**。在得到不透明度掩码后记录有效父锚点数，先改紧凑写出，再把 [Proxy-GS 的整锚点跳过](../Proxy-GS/analyze.md) 作为独立对照。保留 `render` 的输出字典和原 CUDA 绑定，以便复用训练、评估与推理入口。
