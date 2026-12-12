# LiDAR 仿真参数依据

调研日期：2026-10-26。目的：让扫描仿真的几何参数和误差模型有真实传感器作依据，并说明哪些现象被刻意忽略。

> **来源说明**：本环境无法直接打开厂商 PDF，以下数字来自网络检索结果中对数据手册的引用。
> 标注「官方」的来自厂商页面或数据手册的转引；标注「转引」的来自经销商或第三方页面，可信度较低。
> 写进报告前，建议亲自打开原始数据手册核对一次。

## 1. 真实传感器规格

| 传感器 | 线数 | 垂直视场 | 垂直间隔 | 水平分辨率 | 测距误差 | 最小距离 | 来源 |
|---|---|---|---|---|---|---|---|
| Velodyne HDL-32E | 32 | +10.67° ～ −30.67°（41.33°） | 1.33° | 0.1°–0.4°（转引） | ±2 cm（typical） | — | 官方数据手册转引 [1]；分辨率见 [2] |
| Velodyne VLP-16 | 16 | ±15°（30°） | 2° | 0.4°（Clearpath 规格表） | ±3 cm（typical） | — | 官方数据手册转引 [3][4] |
| Ouster OS1（Rev 7） | 32/64/128 | ±22.5°（45°） | 均匀分布 | — | ±0.5 ～ ±10 cm（随距离和反射率变化） | 0.5 m | 官方数据手册转引 [5] |
| Ouster OS0（Rev D） | 32/64/128 | 90° | 均匀分布 | — | 0.3–1 m 内 ±2 cm；1–10 m 内 ±1 cm | 0.3 m | 官方数据手册转引 [5] |
| Livox Mid-360 | 非旋转式扫描 | −7° ～ +52°（59°） | — | 角度精度 < 0.15°（1σ） | 10 m 处 ≤ 2 cm；0.2 m 处 ≤ 3 cm（1σ） | 0.1 m | 官方规格页 [6] |
| ST VL53L5CX（ToF，非 LiDAR） | 8×8 区域 | 63°（对角） | — | — | — | — | 官方 [7] |

HDL-32E 的点率是每秒约 69.5 万点 [1]。按 10 Hz、32 线计算，每圈每线约 2170 个点，相当于水平分辨率约 0.17°。

**对本项目的意义**：

- 房间对角线约 8.5 m，远小于上述 LiDAR 的最大量程，所以**最大量程不构成限制**；最小距离（0.1–0.5 m）需要建模。
- 测距误差的量级一致在 **1–3 cm**，原计划的 σ = 1 cm 属于偏乐观的一端。
- VL53L5CX 一类 8×8 的 ToF 传感器分辨率太低、视场太窄，不适合本项目的 360° 设定，只作为“低分辨率”的极端参照。

## 2. 稀疏度的来源：几何决定了每个物体能得到多少点

点间距约等于距离乘以角间隔：$\Delta s \approx r \, \Delta\theta$（$\Delta\theta$ 用弧度）。
高 $h$、宽 $w$ 的物体在距离 $r$ 处大约被 $h / (r\,\Delta\theta_v)$ 条扫描线打到，每条线约有 $w / (r\,\Delta\theta_h)$ 个点。

| 情形 | 垂直线间距 | 打到的线数 | 每线点数 | 约总点数 |
|---|---|---|---|---|
| HDL-32E 式，0.5 m 物体，4 m 外 | 9.3 cm | 约 5 | 约 36（0.2°） | 约 180 |
| HDL-32E 式，0.3 m 物体，7 m 外 | 16 cm | 约 2 | 约 12 | 约 20 |
| VLP-16 式，0.5 m 物体，4 m 外 | 14 cm | 约 3.6 | 约 18（0.4°） | 约 65 |

结论：**真实扫描几何本身就会产生 10–200 点的稀疏物体**，覆盖了实验设计中的全部点数分箱，不需要靠人为下采样制造稀疏。另外，垂直方向的线间距远大于水平点间距，所以真实的稀疏点云是**“几条横线”**的形态，而不是均匀稀疏。人为均匀下采样得到的点云与真实情况不同，这一点在实验设计中要注意。

近处的矮物体可能落在垂直视场以下而看不全。例如扫描器高 1 m 时，1 m 外一个 0.3 m 高的物体，连它的顶部都需要约 35° 的俯角才能看到，超出 HDL-32E 的 −30.67°。这也是真实效果，应该保留。

## 3. 误差来源及建模方式

| 现象 | 真实依据 | 本项目的建模 | 阶段 |
|---|---|---|---|
| 测距噪声 | 数据手册 typical 误差为 1–3 cm [1][3][5][6] | 沿射线方向加高斯噪声，σ ∈ {0, 1, 2, 3} cm | 3 |
| 随机丢点 | LiDARsim 报告真实 LiDAR 比射线投射结果约少 10% 的点 [8]；CARLA 提供随机丢点参数 [9] | 每个点以概率 p 丢弃，p ∈ {0, 5%, 10%, 20%} | 3 |
| 入射角效应 | 多款 LiDAR（含 HDL-32E）在大入射角下测距偏差可达 20 cm [10]；低成本传感器只在入射角 < 45° 时能保持亚厘米精度 [11] | 入射角 $\alpha$ 越大，噪声越大、越容易丢点：$\sigma(\alpha) = \sigma_0 / \cos\alpha$（截断），丢点概率随 $\alpha$ 增加 | 3 |
| 边缘混合像素 | 被列为 Hokuyo 激光雷达最主要的误差来源 [11][12]：光斑跨过前景边缘与背景时，返回介于两者之间的距离 | 可选：每束射线投射多条子射线，若命中深度差异大，则返回中间距离或丢弃 | 4（可选） |
| 低反射率、镜面材质 | 反光或深色表面误差更大、更易丢点 [11] | 本项目不建模材质；以随机丢点近似 | 不做 |
| 最小距离 | 0.1–0.5 m [5][6] | 命中距离小于 $r_{\min}$ 的点丢弃，默认 $r_{\min} = 0.3$ m | 1 |
| 大气衰减 | CARLA 默认 0.004 m⁻¹ [9]，在 10 m 以内的室内影响可以忽略 | 不建模 | 不做 |
| 运动畸变、多回波、强度 | 场景静止；本项目只用几何 | 不建模 | 不做 |

**注意**：CARLA 等仿真器的简单随机丢点被批评为“不考虑材质与物理交互” [13]。所以随机丢点只算一阶近似，报告中应如实说明这一点。

## 4. 对仿真参数的建议

1. **用真实传感器做预设，替代泛泛的“32 线、[−30°, +15°]”**：
   - `hdl32e`（主实验默认）：32 线，+10.67° ～ −30.67°，水平 0.2°，σ = 2 cm
   - `vlp16`（更稀疏的条件）：16 线，±15°，水平 0.4°，σ = 3 cm
   - `os1_32`（可选）：32 线，±22.5°，均匀分布
2. **用真实传感器差异做实验 E1**：在 16 / 32 / 64 线之间切换，比单纯随机下采样更符合真实情况；随机下采样作为补充对照。
3. **Pilot 保持无噪声**，先确认几何和标签正确；阶段 3 再按上表加入噪声、丢点和入射角效应。
4. **扫描器高度**：没有找到权威的室内机器人安装高度数据。保留 0.5–1.5 m 的随机范围，并在报告中说明这是假设。

## 参考来源

1. [HDL-32E 数据手册（AutonomouStuff 托管）](https://platformselect.autonomoustuff.com/wp-content/uploads/2019/05/HDL-32E_Datasheet_whitelabel.pdf)
2. [Velodyne HDL-32E 租赁页（转引）](https://kitsplit.com/rent/velodyne-hdl-32e-360-degree-lidar-scanner-madison-al)
3. [VLP-16 数据手册（CMU 托管）](https://mrsdprojects.ri.cmu.edu/2022teami/wp-content/uploads/sites/62/2022/03/VLP-16-Puck.pdf)
4. [Clearpath：Velodyne Puck 规格](https://docs.clearpathrobotics.com/docs/robots/accessories/sensors/lidar_3d/velodyne_puck)
5. [Ouster OS1 Rev 7 数据手册](https://autonomoustuff.com/-/media/Images/Hexagon/Hexagon-Core/autonomousstuff/pdf/ouster-os1-rev7-datasheet.ashx)；[Clearpath：Ouster 规格](https://docs.clearpathrobotics.com/docs/robots/accessories/sensors/lidar_3d/ouster)
6. [Livox Mid-360 官方规格](https://www.livoxtech.com/mid-360/specs)
7. [ST VL53L5CX 产品页](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html)
8. [Manivasagam et al., LiDARsim, CVPR 2020](https://arxiv.org/pdf/2006.09348)
9. [CARLA LidarDescription 参数文档](https://carla.org/Doxygen/html/de/d6f/structFLidarDescription.html)
10. [INRAE：多款 LiDAR 偏差随深度与入射角的测量](https://hal.inrae.fr/hal-04589417v1/document)
11. [MDPI Photonics 5(2):12（LiDAR 误差来源综述）](https://www.mdpi.com/2304-6732/5/2/12)；[TF-Luna 低成本 LiDAR 测试](https://jetc.sdu.edu.kz/index.php/jetc/article/download/118/93)
12. [Cooper et al., Hokuyo UST-20LX 测距特性（AFIT）](https://scholar.afit.edu/facpub/358)
13. [Guillard et al., Learning to Simulate Realistic LiDARs](https://arxiv.org/pdf/2209.10986)
