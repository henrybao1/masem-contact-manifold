# MASEM in contact space: hammer and glue grasp banks

四张图比较两族 grasp 在两个工具上的分布：LyGra（Lightning Grasp 生成）和 human（RTG，人手抓取 retarget 到 XHand），工具是 hammer 和 glue。代码结构和运行方法见 [AGENTS.md](AGENTS.md)。

## Preliminaries — How do we represent and compare two grasps?

首先，对于 grasp bank 中的每一个 grasp $g_i$，我们有以下信息：

$$
g_i=(T_i,q_i)
$$

- $T_i\in SE(3)$：手腕相对于工具的位置和朝向。
- $q_i\in\mathbb R^{12}$：机械手（XHand）12 个关节的角度。

通过 forward kinematics，可以得到手部各个 link 在物体坐标系下的三维位置，以及手与工具之间的接触信息。

对于同一个工具，我们可以从三个不同的角度定义两个 grasp 的相似程度。

| Representation | 比较什么 | 直观理解 |
|---|---|---|
| Wrist pose | 手腕的位置和朝向 | 两只手从哪里抓、朝哪个方向抓 |
| Hand points | 整只手上对应三维点的位置 | 两只手的整体姿态有多相似 |
| Contact | 手与工具之间的接触布局 | 两只手实际如何接触工具 |

举个例子，假设两个 grasp 的 wrist pose 完全相同，其中一个 grasp 的小指伸直，另一个小指弯曲，但两者的小指都没有接触工具，其他手指完全相同。那么：

- Wrist pose distance = 0
- Hand-point distance > 0
- Contact distance = 0（两个 grasp 的小指都不接触工具，不计入）

这三种 representation 对同一对 grasp 的相似程度会有不同的判断。

## Figure 1 — How is the grasp space structured?

![Figure 1](image1/image1.png)

上排 hammer，下排 glue。每个点代表一个 distinct grasp。Hammer 有 5,107 个 distinct grasps（107 human + 5,000 LyGra），glue 有 10,000 个（5,000 human + 5,000 LyGra）。

### Step 1. 定义 grasp representation 和 distance

**① Wrist pose representation**

对于每个 grasp，提取手腕相对于工具的 translation $p_i$ 和 rotation $R_i$：

$$
T_i=(p_i,R_i)
$$

位置（cm）和旋转矩阵的前两列（乘以 5）拼成一个 9 维向量，用来描述手腕相对于工具的空间配置：

$$
x_i=\left[\,100\,p_i,\ 5\,R_i^{(1)},\ 5\,R_i^{(2)}\,\right]\in\mathbb R^9
$$

**② Hand-point distance**

通过 forward kinematics，得到每个 grasp 上对应的 $K=35$ 个手部采样点：

$$
P_i=\{p_i^1,p_i^2,\ldots,p_i^K\}
$$

其中 $p_i^k\in\mathbb R^3$ 是第 $k$ 个手部采样点在物体坐标系下的位置。两个 grasp 的差异是对应点的均方根距离（cm）：

$$
d_{\mathrm{hand}}(i,j)=\sqrt{\frac{1}{K}\sum_{k=1}^{K}\|p_i^k-p_j^k\|_2^2}
$$

这种 representation 同时包含 wrist pose 和 finger articulation 的变化，包括没有接触工具的手部区域。

**③ Contact distance**

把手分成 11 个区域：palm，以及每根手指的 proximal segment 和 distal segment。对每个 grasp 和每个区域 $k$，记录两样信息：

- $m_i^k\in\{0,1\}$：这个区域是否接触工具。手部用 collision spheres 近似，区域内最近的一个球离工具表面不超过 3 mm 即算接触。
- $o_i^k$：接触点，也就是工具表面上离这个球最近的点（cm，物体坐标系）。

Contact distance 逐个区域比较两个 grasp 的接触，再取均方根：

$$
d_{\mathrm{contact}}(i,j)^2=\frac{1}{11}\sum_{k=1}^{11}
\begin{cases}
\|o_i^k-o_j^k\|_2^2 & m_i^k=m_j^k=1\\
\Delta^2 & m_i^k\neq m_j^k\\
0 & m_i^k=m_j^k=0
\end{cases}
\qquad \Delta=2\ \text{cm}
$$

也就是说，两只手都用同一区域接触时，比较接触点的位置；只有一只手接触时，计一个固定代价 $\Delta$（建立或断开一个接触）；都不接触时不计。

### Step 2. 将高维 grasp distribution 可视化

第一列和第二列使用 PCA。将所有 grasp 的 wrist pose representation 组成一个矩阵：

$$
X=\begin{bmatrix}x_1^\top\\ x_2^\top\\ \vdots\\ x_N^\top\end{bmatrix}
$$

通过 PCA 找到数据变化最大的两个正交方向，将每个 grasp 投影到这两个方向上。

- 横轴 Wrist PC1：手腕配置变化最大的方向。
- 纵轴 Wrist PC2：与第一方向正交、变化第二大的方向。

第三列使用 classical MDS（Multidimensional Scaling）。首先计算所有 grasp 两两之间的 contact distance，得到一个 $N\times N$ 的距离矩阵：

$$
D=\begin{bmatrix}0&d_{12}&\cdots&d_{1N}\\ d_{21}&0&\cdots&d_{2N}\\ \vdots&\vdots&\ddots&\vdots\\ d_{N1}&d_{N2}&\cdots&0\end{bmatrix}
$$

然后通过 MDS 为每一个 grasp 分配一个二维坐标 $z_i$，使得：

$$
\|z_i-z_j\|_2\approx D_{ij}
$$

也就是说，原始 contact space 中距离较近的 grasp，降维之后也尽可能保持相近。具体做法是对双中心化的平方距离矩阵取最大的两个特征向量；标题里的百分比是这两个轴各自解释的比例。MDS 的两个坐标轴没有直接对应某个物理方向。

### Step 3. 计算 MASEM sampling weight

MASEM 根据 grasp 在指定 representation 下的邻域关系重新分配 sampling probability，使用的参数是 $k=20,\ \tau=0.3$。设 $\varepsilon_i$ 是 grasp $i$ 到它第 $k$ 个最近邻的距离，那么：

$$
p_i=\frac{\varepsilon_i^{\tau}}{\sum_j\varepsilon_j^{\tau}}
$$

邻居越远（周围越稀疏），采样概率越高。图中显示的是相对于 uniform sampling 的权重：

$$
w_i=Np_i
$$

其中 $N$ 是 grasp 总数，$p_i$ 是经过 MASEM 后该 grasp 的采样概率。例如，假设有 5,000 个 grasp，uniform sampling 下每个 grasp 的概率为 $1/5000$：

| 相对权重 | 实际采样概率 | 含义 |
|---|---|---|
| 0.8 | 0.016% | 比 uniform 少采样 20% |
| 1.0 | 0.020% | 保持不变 |
| 1.2 | 0.024% | 比 uniform 多采样 20% |

颜色代表这个相对权重。黄色提高采样概率，绿色接近 uniform，紫色降低采样概率。

**三列的区别**

| | 点的位置怎么算 | 点的颜色怎么算 |
|---|---|---|
| 第一列 | Wrist pose PCA | Hand-point MASEM |
| 第二列 | Wrist pose PCA | Contact-distance MASEM |
| 第三列 | Contact-distance MDS | Contact-distance MASEM |

所以第一列和第二列是在相同的空间中比较不同的 sampling metric；第二列和第三列是在不同的空间中观察相同的 sampling distribution。

### Observation

Hammer 在 wrist space 和 contact space 中都保留了明显的环状结构，而 glue 的环状结构在 contact space 中变成了分散的点云。

这说明 hammer 的 wrist variation 和 contact variation 可能存在更强的耦合关系，而 glue 在相似的 wrist pose 下可能仍然存在多种不同的接触配置。

## Figure 2 — How many fingers participate in each grasp?

![Figure 2](image2/image2.png)

左图 hammer，右图 glue。带黑色描边的大点代表 human grasp，小点代表 LyGra grasp。

横纵坐标完全沿用 Figure 1 第三列的 contact MDS。每个 grasp 的位置保持不变，只改变点的大小和颜色。

### How is fingertip closure calculated?

对于每个 grasp，分别检查五根手指的 distal segment 与工具表面之间的距离。手部用 collision spheres 近似；第 $k$ 根手指的 distal segment 与工具的距离是它的球里离工具最近的那一个：

$$
\delta_k=\min_{s\in S_k}\big(\mathrm{dist}(c_s,\ S_{\mathrm{obj}})-r_s\big)
$$

其中 $S_k$ 是这段手指上的 collision spheres，$c_s$ 和 $r_s$ 是球心和半径，$S_{\mathrm{obj}}$ 是工具表面。沿用 Figure 3 的 3 mm contact threshold，每根手指的接触状态是：

$$
c_k=\begin{cases}1 & \delta_k\leq 3\ \text{mm}\\ 0 & \delta_k>3\ \text{mm}\end{cases}
$$

这样每一个 grasp 就可以用一个五维 binary contact vector 表示其指尖接触状态。例如：

| | Thumb | Index | Middle | Ring | Little | Total |
|---|---|---|---|---|---|---|
| Grasp A | 1 | 1 | 1 | 0 | 0 | 3 |
| Grasp B | 1 | 1 | 0 | 1 | 0 | 3 |
| Grasp C | 1 | 1 | 1 | 1 | 1 | 5 |

最后计算：

$$
N_{\mathrm{tip}}(g_i)=\sum_{k=1}^{5}c_k
$$

这个值直接决定 Figure 2 中每个点的颜色。

| Color | Fingertips in contact |
|---|---|
| 紫色 | 0–1 |
| 蓝色 | 2 |
| 青绿色 | 3 |
| 黄绿色 | 4 |
| 黄色 | 5 |

这里每根手指最多计一次，也不考虑接触力的大小。

### Observation

Hammer 的 human grasp 全部是五指接触，并且集中在环的左上方。LyGra 平均只有 2.5 根指尖接触。

Glue 的 human grasp 从中间的三指接触过渡到下方的四指和右侧的五指接触。

更有意思的是，human 和 LyGra 的五指抓取分布在明显不同的区域。这说明即使两个 grasp 具有完全相同的 fingertip contact vector，例如 $[1,1,1,1,1]$，它们的实际接触位置和接触布局仍然可能非常不同。

## Figure 3 — Where does each hand part touch the tool?

![Figure 3](image3/image3.png)

上排 hammer，下排 glue。左列 human，右列 LyGra。

每个点是一个接触：某个手部区域在 3 mm 以内接触工具。接触点画在展开的工具表面上：横轴是接触点沿工具轴（物体坐标系 $x$ 轴）的位置 $s$（cm），纵轴是绕这个轴的角度 $\theta=\operatorname{atan2}(z,y)$。颜色区分手部区域：palm（蓝）、thumb（橙）、其余四指的 proximal segment（绿）和 distal segment（黄）。每类点最多画 6,000 个（固定随机种子的子采样）。

每张图的标题包含两个统计量：

- Fingertips touching：沿用 Figure 2 的定义，family 内取平均。
- Hold：每个 grasp 在 14 个重力方向中最弱方向上能握住的工具重量倍数（见 Figure 4 的 hold test），family 内取中位数。

### Observation

Human grasp 握得更牢：hold 中位数在 hammer 上是 3.8 倍工具重量，在 glue 上是 7.7 倍；LyGra 只有 1.2 倍和 2.9 倍。

Hammer LyGra 的 palm 接触集中在一条窄带上：80% 落在 $s\approx-5.5$ 到 $-4.3$ cm 之间，手掌总是顶在同一处。Glue 上 68% 的 human grasp 用到 palm，LyGra 只有 5%。

## Figure 4 — How diverse is each grasp family?

![Figure 4](image4/image4.png)

上排 hammer，下排 glue。左列 LyGra，右列 human。

横纵坐标沿用 Figure 1 第三列的 contact MDS。彩色点代表当前分析的 grasp family，灰色点代表另一族 grasp，作为空间分布的参考。

这里将 human 和 LyGra 分开，在每个 family 内部独立计算 MASEM weight。此外，每张图包含以下五个统计指标。

### ① Modes — 有多少种不同的抓取模式？

Mode 描述的是离散的接触模式。举个例子，假设根据参与接触的手部区域划分 mode：

| Mode | Contact configuration |
|---|---|
| A | Thumb + index |
| B | Thumb + index + middle |
| C | Thumb + index + middle + palm |
| D | Palm + all fingers |

同一个 mode 内的接触位置和关节角度仍然可以连续变化。Mode 由离散的 contact signature $m(g_i)$ 划分：

$$
N_{\mathrm{modes}}=\left|\{m(g_1),m(g_2),\ldots,m(g_N)\}\right|
$$

也就是统计不同 signature 的数量。这里的 signature 是 11 个手部区域（palm，以及每根手指的 proximal 和 distal segment）各自是否接触工具，一个 11 维 binary vector，最多 $2^{11}=2048$ 种组合。所以 glue LyGra 可以有 276 个 modes，远多于只看五个指尖时的 $2^5=32$ 种。

### ② Contact dimension — 接触构型有多少个独立变化方向？

Intrinsic dimension 描述局部接触空间中的独立变化方向数量。例如，假设一个 grasp 用五个指尖的三维坐标表示：

$$
C=[p_1,p_2,p_3,p_4,p_5]\in\mathbb R^{15}
$$

虽然数据本身是 15 维，但是实际的独立变量可能很少。

| 所有接触点如何变化 | Intrinsic dimension |
|---|---|
| 所有手指一起绕锤柄旋转 | 1 |
| 一起旋转，并一起沿锤柄平移 | 2 |
| 一起旋转，每根手指可以独立改变高度 | 6 |

估计 intrinsic dimension 的思路是观察邻域大小如何随着距离增加而变化：

$$
N(r)\propto r^d
$$

其中 $N(r)$ 是距离某个 grasp 小于 $r$ 的邻居数量。例如：

| Intrinsic dimension | 半径 $r$ | 半径 $2r$ |
|---|---|---|
| 1 | 10 个邻居 | 约 20 个 |
| 2 | 10 个邻居 | 约 40 个 |
| 3 | 10 个邻居 | 约 80 个 |
| 4 | 10 个邻居 | 约 160 个 |

图中的 3.5、4.4、5.3、5.6 用的是 TwoNN estimator（Facco et al., 2017），在 family 内部的 contact distance 上计算。对每个 grasp，取它到第二近邻和第一近邻的距离之比 $\mu_i=r_i^{(2)}/r_i^{(1)}$。跳过最近邻距离为 0 的 grasp，再去掉最大的 10% 比值，然后：

$$
\hat d=\frac{N'}{\sum_{i}\log\mu_i}
$$

$N'$ 是保留下来的 grasp 数量。

Modes 和 dimension 的区别可以理解为，modes 描述有多少种抓法，dimension 描述一种抓法附近还有多少独立调整的方向。

### ③ Fingertips touching — 平均接触指尖数量

沿用 Figure 2 中的 fingertip contact 定义，对整个 family 取平均：

$$
\overline N_{\mathrm{tip}}=\frac{1}{N}\sum_{i=1}^{N}N_{\mathrm{tip}}(g_i)
$$

例如，Hammer LyGra 的 2.5 表示每个 grasp 平均有 2.5 根指尖接触工具。

### ④ Holds all directions — 全向握持通过率

对每个 grasp，在 $M=14$ 个重力方向上测试它能否握住工具：6 个坐标轴方向和 8 个立方体对角线方向。每个方向做一个静力平衡的线性规划：接触力必须在摩擦锥内（$\mu=0.8$），每个接触的法向力有上限（palm 15 N，每个手指 segment 7.5 N），合力和合力矩要平衡工具的重力。能握住至少 1 倍工具重量就算通过：

$$
s_{ij}\in\{0,1\}
$$

只有当一个 grasp 通过所有方向的测试时，才被计为通过全向握持测试：

$$
S_i=\prod_{j=1}^{M}s_{ij}
$$

整个 grasp family 的通过率为：

$$
P_{\mathrm{hold}}=\frac{1}{N}\sum_{i=1}^{N}S_i
$$

例如 Hammer LyGra 的 65% 表示 5,000 个 grasp 中，约有 3,250 个能通过所有测试方向。

### ⑤ Mixing — Human 和 LyGra 在接触空间中有多重叠？

Mixing 描述的是一个 grasp 附近的邻居有多少来自另外一个 family。对于当前 family $A$ 的每个 grasp，在完整的 contact distance matrix 中找到最相似的 $k=20$ 个 grasp，检查其中有多少个来自另一族 $B$。例如对一个 human grasp：

| 20 个最近邻中的组成 | 另一族占比 |
|---|---|
| 20 human + 0 LyGra | 0 |
| 19 human + 1 LyGra | 0.05 |
| 15 human + 5 LyGra | 0.25 |
| 10 human + 10 LyGra | 0.50 |
| 0 human + 20 LyGra | 1.00 |

对当前 family 内所有 grasp 取平均，再除以随机打乱 family 标签时的期望占比 $|B|/(N-1)$：

$$
\mathrm{Mixing}(A)=\frac{\dfrac{1}{|A|}\displaystyle\sum_{g_i\in A}\frac{|\mathcal N_k(g_i)\cap B|}{k}}{|B|/(N-1)}
$$

所以 1 表示两族像随机标签一样混在一起，0 表示邻居全部来自同一族。数值越小，代表当前 family 的 grasp 在局部空间中越倾向于与同一来源的 grasp 聚集。

## Results

| Grasp family | Modes | Dimension | Fingertips | Holds all directions | Mixing |
|---|---|---|---|---|---|
| Hammer LyGra | 140 | 3.5 | 2.5 | 65% | 0.02 |
| Hammer Human | 15 | 4.4 | 5.0 | 99% | 0.04 |
| Glue LyGra | 276 | 5.3 | 3.6 | 76% | 0.03 |
| Glue Human | 76 | 5.6 | 3.5 | 98% | 0.01 |
