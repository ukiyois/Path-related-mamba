# SSM 传播研究：当前结论与实验记录

更新：2026-12-06。本文件是进展和待办的统一入口，替代两份 11-30 文档中的当前计划。

主线保持为：**SSM/Mamba 路径传播缺陷 → 正交补全与路由补救 → 现代模块的定量稀释 → 合成、真实任务和通用视觉。**
本轮做数学强化、历史算子对齐和文档整理；未启动正式训练、下载新数据或改动远端队列。
论文、未发布核心、权重与原始结果继续保留在本地。

强化的验收对象是同一条证明链：**完整计算决定怎样传播，最优补救决定能改善到哪里，任务信息决定这些改善怎样兑现。**
优先用精确式替换单侧界、用必要充分条件替换充分条件，并为最优值补齐匹配构造。
每个未覆盖情形都继续作为推导问题处理，追查证明中可消去的损失；额外假设本身不算解决。
卷积、尺度、残差和更宽特征进入这条链的预算与信息项，合成、水文等已有真实任务及通用 CV 使用同一解释。

## 1. 数学强化：完整传播、最优传输与任务信息

本轮已将数学强化落实到主文与完整证明，并按本文件第 5 节逐项验收。
下列精确最优式均给出相应模型类中的匹配构造，采用 inf 的结论给出任意精度逼近；
有限递归检查用于找反例和回归，不代替证明。

### 完整 block 的精确传播与深度—衰减律

计算保留位置、尺度、状态通道、严格阶段、注入和读出。分支取并，复合按实际顺序连接。
源不可达则不能影响输出；正载体达到完整关系，含正见证的解析参数化在几乎处处参数下达到相同支持及首项阶。
同一参数域内的可数族结论可同时成立：所有例外零集的可数并仍为零集。
一般有限依赖图存在显式顺序当且仅当无环。任意均匀 stencil 在所有有限网格存在顺序，
当且仅当没有非空有限偏移多重集的和为零；等价于其生成锥 pointed，
也等价于至多 d 个线性势函数组成的字典序向量在每个偏移上为正。
这个维数上界可达到。有限 stencil 可将这些势以足够小的系数逐项合成一个 w，
还原 $\langle w,\delta\rangle>0$ 的必要充分条件。
最近邻的推论是单 sweep 位于一个 orthant；叠加的最近邻均匀 sweeps 覆盖所有单调路径恰需 $2^d$ 个方向。
翻转已有 channel groups 达到这一覆盖和最小链接深度。

软门控不再只看冻结系数。完整乘积求导同时追踪值与源导数；零 resident state 消去相应门控支路。
反向复用原输入门控时，其新增支路可由“正向新注入—反向新注入—同一转移”的载体路径替代，费用不增加。
因此原输入门控没有被忽略，而是被证明遵守同一衰减阶。
输入/输出动态投影、保留的 local skip 及带正 regularizer 的逐点归一化也进入这份证明。
小门值与小导数分别计算；显式 $\epsilon$ 墙因子及其导数付相同费用。

对二维交替 $A=+\mathrm{row},B=-\mathrm{col}$ 阶梯，令初始步为 B 时 $\delta=1$，否则为 0，
$n_A=\lceil(\ell-\delta)/2\rceil$。一个 block 有满支撑半径 $R$ 的局部混合、$t$ 对严格相反 phases、
raw 接缝与 prefix/skip 支路。墙外内部转移付 $\epsilon$，block 墙外读出付 $\epsilon^\beta$。
固定深度 $L$ 的精确最小阶为

$$
\kappa_{L,t}(\beta)=\max\!\left\{\sigma_L,\min_{0\le h<L}
\{\beta h+2[n_A+\delta-(R+3t-1)L-h]_+\}\right\}.
$$

$\beta=\infty$ 是硬输出 mask，取 $\infty\cdot0=0$。公式同时决定层内接缝、跨 block 墙外值、两种起步方向与多阶段的影响。
bulk 项在 $\beta\ge2$ 即饱和到硬 mask 的阶；有限端口对严格种子的作用同时由 $\sigma_L$ 精确计算。
$\beta>0$ 时 bulk 硬支撑深度为 $\lceil(\ell+\delta)/(2R+6t-2)\rceil$；
$\beta=0$ 时为 $\lceil(\ell+\delta+2)/(2R+6t)\rceil$。完整深度为它与 $L_{\rm seed}$ 的最大值。
下界由 clipped transverse potential 逐边相加证明，上界由指定墙外 ports 与射线长度的构造取等。
现已去掉原先统一要求的图像 margin：每条 $\ell\ge2$ 阶梯，包括 $R=0$，都在端点矩形内取等，$\sigma_L=0$。
唯一零 A 位移的单条 B 边也有精确种子式，而不只交给图搜索。
若任一局部半径正，或源有右邻点，或 coupled 源有下邻点，则 $\sigma_L=0$。
其余 uncoupled 情形要求下邻点；上邻点存在时两对阶段内部费用 $\gamma=0$；
顶边有两步向下或两步向左的空间时 $\gamma=1$；否则为 $\infty$。
此时 $\sigma_L=\gamma+\Omega_L$：任一 block 有至少两对阶段则 $\Omega_L=0$，否则取最便宜的中间读出 $\min_{j<L}\beta_j$。
空的最小值为 $\infty$，$L_{\rm seed}=\min\{L:\sigma_L=0\}$。

不同 block 的半径、phase 数和墙外价格也合并成精确式。令

$$
D_+=\left[n_A+\delta-\sum_{j=1}^L(R_j+3t_j-1)\right]_+,
\qquad
\kappa_L=\max\left\{\sigma_L,2D_+-\sum_{i=1}^{\min(D_+,L-1)}(2-\beta_{(i)})_+\right\},
$$

其中 $\beta_{(i)}$ 是 L−1 个中间 block 读出价格排序。其本质是选取最便宜、确能减少转移费用的 ports；
证明与构造使用同一个势函数，没有用最大半径替换各层而损失常数。

任意 stride $s$、起点余数 $r=p_1\bmod s,c=p_2\bmod s$ 下，粗结构仍是交替阶梯：

$$
N_A=\lfloor(r+n_A)/s\rfloor,\quad
N_B=\lfloor(s-1-c+n_B)/s\rfloor,\quad
\delta_s=\mathbf1\{2(c+1)-\delta<2(s-r)-1+\delta\}.
$$

直接以 $N_A,\delta_s$ 代入统一式；不只处理对齐起点。
相同单调结构的 orthant completion 一层可达；实际复合分组在 $R\ge1$ 时由局部混合提供真实 strict-state 种子。
独立轴及 masked 接缝的旧精确式作为这一计算的直接对照保留：初始 A 时分别为
$\lceil\ell/(2R+1)\rceil$ 与 $\lceil\ell/(2R+2)\rceil$。
卷积不再限定各轴同半径。任意有限局部 footprint 以其支撑函数替代粗略的 dR；
墙外阶段接缝也改用实际步边 $E_1,E_2$ 的精确集合
$\mathcal J_{12}(\mathcal S)=\{(y,z)\in\mathcal S^2:\exists x\notin\mathcal S,(y,x)\in E_1,(x,z)\in E_2\}$。
每一对都由两次 strict fresh injection 取等；其最大进度
$j_{12}=\max(\{0\}\cup\{\langle\tau,z-y\rangle:(y,z)\in\mathcal J_{12}\})$
替换原来统一的“+2”。完整进度上界收紧为 $[h_K(\tau)+s_{\mathcal F_1}+s_{\mathcal F_2}+j_{12}]_+$，
同一式计入外侧 identity residual 的零进度。
对相反最近邻 phases，$j_{12}$ 至多为 $\sigma_m\tau_m$ 的极差；取 orthant 方向后，同向时恰为零，
异向时才可能达到 2。这统一了方向偏置、真实墙几何、非单位步长和不均匀 stencil，
没有插入实际不存在的空 phase 或转弯。
raw phase 关系的组合现显式保留入口、接缝和出口 mask，以及实际 identity residual，
用 $I\cup(Q_{\mathcal S}Q_1Q_{\mathcal S})\cup(Q_{\mathcal S}Q_2Q_MQ_1Q_{\mathcal S})$
给出完整正载体关系，避免把边界内的简写当成整个网格的关系。
循环阶梯的矩形半径也有精确闭式：r 为最小半径，b 个轴取此值，它们在起始周期内的位置为
$q_1<\cdots<q_b$，则 L 层的最远位置恰为
$drL+d\lfloor(L-1)/b\rfloor+q_{1+((L-1)\bmod b)}$。
相同半径时退化为 $(dR+1)L$；较大的其他轴半径不会虚增最小轴所决定的实际进度。

交错尺度统一使用完整 profile 的精确乘积
$v_j(z)=M_j(z)A_{s_j\leftarrow s_{j-1}}v_{j-1}(z)$，
其中 A 是实际正 pooling/replication，M 保留阶段、strict 注入、mask 和 residual。
其常数项给出所有可达位置，valuation 给出每个位置的精确衰减阶；任意起点、零半径与粗细转换均已覆盖。
能否无损压成一个最远位置，也有必要充分判据：
设 $a(v)=\min\{u:M(0)_{v,u}>0\}$，则所有 prefix 的像都是 prefix 当且仅当 a 随位置非递减。
此时 $g(i)=\max\{v:a(v)\le i\}$，精确递推为 $k'=I_s(g(n_s(k)))$。
独立轴的 g、正半径 phase pairs 的 g 均有原来的闭式。
masked 单对在 R=0 也有闭式，只需把初始 B 且 i=0 的 g 改为 0；
coupled raw 多对在 R=0 也成立，仅单条 B 边源无正轴邻点时 g(0)=0。
对齐的 phase-pair 层级在 R=0 仍满足 prefix 判据，因此下面的整数闭式完整保留。

这替换了此前对任意 strict 阶段都无条件宣称 prefix 的错误：
2×2 网格上的 $(0,1),(0,0),(1,0)$，R=0 的 uncoupled raw 一对只到达 {0,2}，masked 一对只到达 {0}。
完整 profile 精确处理这些种子与空洞；不能只记录最大值后默认中间位置已到达。
修正的是一般层级定理及状态化简，不改动既有实验数值、单尺度前沿或对齐层级闭式。

对齐的 raw phase-pair 层级进一步压成一个整数：

$$
P_0=1,\quad P_j=s_j\bigl(C_j+\lceil P_{j-1}/s_j\rceil\bigr),\quad
k_j=2P_j-2,\quad C_j=R_j+3t_j-1.
$$

U 形 encoder-decoder 在最大 stride S 下，精确物理进度为
$2\sum_j s_jC_j+2\sum_jr_j$，且全部取整误差合计 $0\le\sum_jr_j\le S-1$，上下界均有构造达到。
不再逐阶段留下未计算的 O(1)。例如尺度 1/2/4/2/1、每层 R=1/t=1 时，最远细位置依次为
6/18/46/58/64；相同五层都在 stride 1 时为 30。
任意完整 soft profile 仍按真实尺度和接缝组合，硬 mask 层级的上述前沿有独立完整证明。

### 传输最优值：增益、选择性和全部路径

每条路径有精确分解 $|w_\gamma|=G_\gamma\eta_\gamma$，
$g_i=\sum_r|T_i(r,a_i)|$，$G_\gamma=\prod_i g_i$，
$\eta_\gamma=\prod_i |T_i(b_i,a_i)|/g_i$。零列传输为零。
它覆盖 signed 与可放大的耦合，不以列非扩张冒充一般稳定性条件。
任意常系数非负耦合的精确有界响应条件已强化为 $\rho(T)<1$，sup 响应为 $(I-T)^{-1}\mathbf1$；
各向同性行和条件是特例。

各向同性的最优方向效率恰为 $(d-1)^{-k}$；固定均匀分流恰为 $d^{-m}$；路由达到 1。
近等号强制用到的列满足
$\sum_i\|\widehat T_i(:,a_i)-s_i e_{b_i}\|_1\le2\log(1/\eta_\gamma)$。
有限 sigmoid/softmax 门控的平均有效预算 $S$ 下，原始传输精确最优值为
$[1+\exp(-(S-\log(d-1))/2)]^{-2m}$，均匀最优分配取等；达到指定误差所需的对数参数量级也是必要的。
门控可用信息 $Z$ 的最优平均负 log 方向效率是 $H(B\mid A,Z)$，其他选择多付 KL 项；
提供信息的收益恰为 $I(B;Z\mid A)$。固定耦合最优值 $\exp[-\sum_a n_aH(\widehat p_a)]$ 同属这份优化。

完整路径和也已纳入，而非假设只有一条路径。对正 profile 的每个计算节点归一化出边，得路径概率 $\Pi$、
成功到达查询事件 $H$ 和实际路径增益 $G_\gamma$，则

$$
P_{qp}=\mathbb E_\Pi[G_\gamma\mathbf1_H],\qquad
\log P_{qp}=\sup_{Q(H)=1}\{\mathbb E_Q\log G_\gamma-D_{\rm KL}(Q\|\Pi)\}.
$$

优化 law 与取等条件显式给出。成功路径增益相同为 G 时，完整效率 $P_{qp}/G=\Pi(H)$，
$-\log\Pi(H)$ 恰为集中到成功路径所需的最小 KL，且逐节点分解。
这精确计算多路径补偿；细唯一路径的转弯损失是特例。
对齐目标的路由选择仍可把质量全部送到可达查询，无需把方法扩成新读写架构。

路由现已覆盖整个终端查询分布。对基线终端概率 p_j 和所需分配 a_j，最小路径 KL 恰为
$\sum_j a_j\log(a_j/p_j)$；harmonic 重加权给出取等的逐点 policy。
任何可行终端分配都可由现有 $\rho r\mathbf1^\top$ 沿空间 orthant DAG 的流实现，允许路径合并和分叉。
对单 resident source，所需系数也有 SSM 构造：一次前向普通耦合 sweep 算基线流量，一次反向 sweep 算 harmonic potential，
局部邻域读取与逐点相除形成 r，再用一次 routed sweep 传值；不需要外部连通性求解器。
同步查询现已从互斥末端推广到**沿途读取、状态继续传播**的全部查询。
按 orthant DAG 的可达关系排序，反链 $\mathcal B$ 中任意两查询不能顺路到达；
同一条路径在反链中至多读取一次。
端口 i 的真实首步供给为 $G_i$，查询 j 可从端口集 $N_j$ 到达。
现有非扩张 routed 列能使每个读取系数至少为 $c_j$，当且仅当每个反链满足
$\sum_{j\in\mathcal B}c_j\le\sum_{i\in\cup_{j\in\mathcal B}N_j}G_i$。
必要性逐路径计数；充分性将空间节点拆成带读取下界的边，由循环流 cut 条件推出；
聚合边流逐点除以到达流，正好还原现有 $\rho r\mathbf1^\top$。
链覆盖/反链的经典基础见 [加权 Dilworth 定理，MIT 讲义定理 6](https://ocw.mit.edu/courses/18-997-topics-in-combinatorial-optimization-spring-2004/72c5d7935dea64f0e2773ad376f83d5d_co_lec6.pdf)；
这里的 cut 推导同时保留实际初始端口和不消耗状态的 SSM 读取。

令 $W_b(A)$ 为所有 $N_j\subseteq A$ 的查询中，反链难度之和的最大值，
同步标准化读取系数的精确最优值为

$$
\Lambda_{\rm visit}(b)=\min_{A:W_b(A)>0}\frac{\sum_{i\in A}G_i}{W_b(A)}.
$$

单 resident source 化为 $G/\max_{\mathcal B}\sum_{j\in\mathcal B}b_j$：
同一链上的任意多个读取只付最大 $b_j$，必须分叉的不可比查询才相加。
根树更有显式取等 policy：反向计算 $W(x)=\max\{b(x),\sum_{\rm child}W\}$，
现有 routed 列取 $w(x\to y)=W(y)/W(x)$，前向到达系数为 $GW(x)/W(p)$。
反向 max-sum 是计算最优门值的线性工作量算法；传值仍是原有 routed SSM。

所有查询为末端时，任意子集都是反链，令 $\mathcal Q(A)=\{j:N_j\subseteq A\}$，
便回到旧式 $W_b(A)=\sum_{j\in\mathcal Q(A)}b_j$ 和 $\Lambda$。
一处 fresh injection 最多 d 个端口，故供给条件只有 $2^d$ 组。
对这些末端按可达类型分组，五次现有 coupled/routed sweeps 与逐点计算可构造最优 policy，
只用 $O(d2^d)$ lanes，和网格分辨率、终端数量无关。
这是取等证明中的表达能力构造，没有加入新的训练模型或队列。
有限参数现统一平滑 d 个空间去向和一个失败去向，空间权重
$w_{\eta,a}=(1-\eta)w_a^*+\eta/(d+1)$，再分解 $\rho_\eta=\sum_aw_{\eta,a},r_\eta=w_\eta/\rho_\eta$。
路径最多 m 次转移时，所有读取同时至少保留 $(1-m\eta)c_j^*$；
取 $\eta=\delta/m$，softmax logit range 和 retention logit 的绝对值都不超过 $\log((d+1)m/\delta)$。
这也覆盖理想 retention 小于 1 及非消耗式中途读取。

profile 的最低阶由 min-plus 运算，正首项为 $a_\kappa\epsilon^\kappa$，
$P(\epsilon)/P(1)=\mathbb E[\epsilon^K]\le\epsilon^\kappa$；带符号向量及完整 Jacobian 使用范数包络。
本轮把附录原先的整数墙价格推广到任意非负实数，统一式和取等构造保持成立。
有限 profile 是非负实数次幂的有限和；次项使用实际指数间隙 $\Delta>0$，
即 $a_\kappa\epsilon^\kappa+O(\epsilon^{\kappa+\Delta})$，不再误用固定的 $+1$。
完整选择性计算统一写为 $H(\theta,\epsilon^{r_1},\ldots,\epsilon^{r_m})$，有限权重 $r_j>0$、H 解析。
这份表示在逐点解析运算、payload 求导及 block 复合下封闭，包括正 regularizer 的 RMS/LN。
加权次数 $r\cdot\alpha$ 局部有限，同次数的 Taylor 系数先相加，得到关于参数的解析首项系数。
正见证使其非恒零，因此首项阶仍在几乎处处参数下取等；特殊参数相消时则自动进入下一阶。
深度—渗透率、完整 Jacobian 和任务误差式由此对实数价格使用同一证明，没有增加隔离假设。

### 从合成到真实及通用 CV：可达到的任务信息前沿

条件于已训练参数后，对任意训练算法再取平均，下面的恒等式保持成立。
输入联合分布任意；将输入生成的顺序、树和其他控制输出 Z 一起计算。
分析背景和查询为 C，F 包含实际送给 head 的全部输入。分析固定 C 不会自动把 C 提供给 head。
先在原始 product payload domain 上冻结程序的 Z，再求其余完整计算支路的 reach $\mathcal A_L(C,Z)$；
其余连续门控的计算支路全部保留。冻结程序输入与在 $Z=z$ 的条件分布上限制坐标变化是两回事。
令 $I_p=\mathbf1_{\{p\in\mathcal A_L(C,Z)\}}$，控制—载体记录为
$T_L=(Z,(I_p,I_pX_p)_p)$，同时记录所选位置和数值。
实际特征 F 是 $(C,T_L)$ 的函数。对平方可积目标 Y，记
$m_T=\mathbb E[Y\mid C,T_L],m_F=\mathbb E[Y\mid F]$，完整误差精确为

$$
\mathbb E(Y-f(F))^2
=\mathbb E\operatorname{Var}(Y\mid C,T_L)
 +\mathbb E|m_T-m_F|^2+\mathbb E|m_F-f(F)|^2.
$$

依次是尚未供给的目标信息、实际特征压缩掉的信息、读出误差；两次条件正交投影给出恒等式。
实际最优 read-out 达到 reach floor，当且仅当 $m_T$ 可由 F 确定；无需恢复全部源或全部控制配置。
背景未送到 head、控制只被部分观察，都进入同一个压缩项。
直接给 head 增加 C 的精确收益为 $\mathbb E|\mathbb E[Y\mid C,F]-\mathbb E[Y\mid F]|^2$。
扫描配置由 C 固定时，Z 属于 C。共享正载体传输入值/indicator，加 reference，
N 个标量用 2N+1 lanes 在所有背景中恢复同一格式的实际记录
$R=(q,(I_p,I_pX_p)_p)$，包括 common affine/RMS normalization；已到达的零值也与未到达区别开。
已知位置编号的载体 oracle 可在逐点比值后输出 R；同一个 head 只读 R，无需背景输入。
查询索引也可用既有 residual 的三条 identity lanes 保留，入口列和出口行同时关闭其混合，
经 common affine normalization 后用本组 reference 比例恢复；head 不必免费获得查询坐标。
跨背景实际可达到的记录级最优值精确为

$$
\begin{aligned}
R_{\rm sq}^*(R)&=\mathbb E\operatorname{Var}(Y\mid R)
=\mathcal E_L^{\rm reach}+\mathbb E|\mathbb E[Y\mid C,R]-\mathbb E[Y\mid R]|^2,\\
R_{\log}^*(R)&=H(Y\mid R)=H(Y\mid C,T_L)+I(Y;C\mid R).
\end{aligned}
$$

记录的条件均值、posterior 或最优类别给出所有背景和查询共用的 Bayes head。
这将取等构造也统一到实际观测；载体振幅若额外保留背景信息，仍由前述完整 F 的风险分解计入。
固定背景时附加项为零；隔离的 $(U,1)$ 源复制构造跨几何也达到对应 reach floor。
嵌套记录下，新增供给的精确价值仍是前后条件均值之差的平方期望。
若 $B_L=\mathbb E|m_T-m_F|^2$，实际最优解码误差的层间改善为
“新增供给的信息 $+B_L-B_{L+1}$”；传播进步与保留信息的变化进入同一等式。

同一 Bayes 风险分解现在同时覆盖真实任务的交叉熵和分类错误率。
有限类别下令 $p_T=P(Y=\cdot\mid C,T_L)$、$p_F=P(Y=\cdot\mid F)$，则

$$
\mathbb E[-\log q_Y(F)]
=H(Y\mid C,T_L)+\mathbb E D_{\rm KL}(p_T\|p_F)+\mathbb E D_{\rm KL}(p_F\|q(F)).
$$

压缩项恰为 $I(Y;C,T_L\mid F)$；达到 reach floor 当且仅当完整 reachable posterior 可由 F 确定。
门控选择性的 next-axis entropy 也是同一 Bayes 计算在单次转移上的实例。
增加 C 的精确 log-loss 收益是 $I(Y;C\mid F)$。对于准确率，只需 F 能给出一个几乎处处同时最大化
$p_T$ 的类别；完整 posterior 可以继续改善而最优类别不变。
二分类有完整的紧区间。令 r、s 分别为 F 与 $(C,T_L)$ 的最优分类错误率，$0\le s\le r\le1/2$，
I 为上述 log-loss 改善，则

$$
2r\!\left[\log2-h\!\left(\frac{s}{2r}\right)\right]
\le I\le h(r)-2s\log2.
$$

$h(t)=-t\log t-(1-t)\log(1-t)$，r=0 时两端为零。
上下边界及中间每一点均有有限联合分布取等，且可用公开的互补标记保持标签先验平衡。
证明使用条件 entropy、一个单调比值和透视形式的 Jensen，再给出两种明确 posterior 分裂构造；
其 entropy/error 基础引用 [Feder–Merhav 1994](https://doi.org/10.1109/18.272494)。
s=r 时仍允许 $I\in[0,h(r)-2r\log2]$，把准确率饱和与 posterior 信息改善区分为精确数学量。

不同已训练模型的特征也不需要嵌套。取共同分析观测 $W=(F_0,F_1)$，
$m_i=\mathbb E[Y\mid F_i],m_W=\mathbb E[Y\mid W]$，则其最优风险之差为

$$
R_{\rm sq}^*(F_0)-R_{\rm sq}^*(F_1)
=\mathbb E|m_W-m_0|^2-\mathbb E|m_W-m_1|^2,
$$

$$
R_{\log}^*(F_0)-R_{\log}^*(F_1)
=I(Y;F_1\mid F_0)-I(Y;F_0\mid F_1).
$$

实际 head 再加双方读出 excess risk 的差。不同 mixer、尺度和宽度的比较因而同时计入双方提供的信息。

对一般目标，局部已知信息为 S、控制器观察 $(S,X)$ 时，令 $\mu=\mathbb E[Y\mid S,X]$。
K 个可观察控制码的精确最优 MSE 为
$\mathbb E\operatorname{Var}(Y\mid S,X)+\mathbb E D_K(\mathcal L(\mu\mid S))$，
其中 $D_K(P)=\inf_{a_1,\ldots,a_K}\mathbb E_P\min_j|U-a_j|^2$。
先求目标条件均值再量化；其经典基础为 [Wolf–Ziv 1970](https://doi.org/10.1109/TIT.1970.1054469)，
普通输入选序扫描的常量探针可实际读出任意 K 个码，不必外部把控制索引提供给查询。
局部线索已确定条件均值时，$\mu\mid S$ 退化，K=1 的额外代价也为零；尚未解释的目标变化才需要传递。
有限类别下同一观察码预算的精确 log-loss 最优值为
$H(Y\mid S,X)+\mathbb E D_K^{\rm KL}(\mathcal L(p\mid S))$，$p=P(Y=\cdot\mid S,X)$，
$D_K^{\rm KL}(P)=\inf_{q_1,\ldots,q_K}\mathbb E_P\min_jD_{\rm KL}(p\|q_j)$。
每个码的最优中心是该单元的平均 posterior，最近中心分配取等；其经典 KL centroid 基础为
[Banerjee et al. 2005](https://www.jmlr.org/papers/v6/banerjee05b.html)。
现有 strict scan 的常量 helper 探针同时实现两种任务码，S 为实际提供给控制器和 head 的局部信息。

传播衰减与实际读出预算现已接成一条无额外噪声的精确曲线。
均匀源 $[-a,a]$ 下，冻结每个控制配置后的完整 feature map 有 source Lipschitz 上界 $b_z$；
实际 head 的 Lipschitz 上界为 $L_f$，实际特征像直径上界为 D。定义

$$
\gamma_z=(1-L_fb_z)_+,\qquad
\chi=\left(\sum_z\gamma_z^{-1}\right)^{-1},\qquad s=\min(a,L_fD/2).
$$

某个 $\gamma_z=0$ 时取 $\chi=0$。该预算类的精确最优 MSE 为

$$
\mathcal R(\chi,s)=
\begin{cases}
a^2\chi^2/3,&s\ge a(1-\chi),\\
\big((a-s)^3+\chi^2s^3/(1-\chi)^2\big)/(3a),&s<a(1-\chi).
\end{cases}
$$

它同时计算有限码、连续状态的传输能力、读出放大和归一化造成的特征距离预算；
$L_f=0$、D=0、纯离散码、足够强的连续载体均由同一个式子处理。
下界直接控制误差子水平集：概率至多 $\min(1,(s+t)/a,t/(a\chi))$，$\chi=0$ 时省去最后一项；
积分即得闭式。匹配构造在适当位置放置码中心，以 clipped affine carriers 达到每一级的覆盖上界，
最终 head 只需标量线性映射。普通 strict scan 的源载体、常量码探针和逐点 affine/clip 即可实现。

任意有限方差源另有更细的条件式
$\mathrm{MSE}\ge\sum_z\pi_z\gamma_z^2\operatorname{Var}(U\mid C,Z=z)$；
均匀源再给出 $(a^2/3)\sum_z\pi_z^3\gamma_z^2$。
同一配置内，残差 $U-f(F_z(U))$ 至少按 $\gamma_z$ 扩张距离，条件独立副本的方差恒等式证明它。
因此源参与选序和配置内部的连续传播在同一证明中计算。
特征整体缩放并反向缩放 head 时，$L_fb_z,L_fD$ 不变；放大代价显式入账。
标量线性 head 的 $L_f=\|w\|_2$，可由实际读出权重计算。
RMS/LN 的 n 通道单位归一化接口满足 $D\le2\sqrt n$、$\|DN\|_{\rm op}\le\delta^{-1/2}$；
吸收后续 affine gain 后，标量 head 的精确接口常数为 $\|P\Gamma^\top w\|_2$，
RMS 的 P 为 I，LN 的 P 为去均值投影，均值零空间不额外消耗读出预算。
若完整 selective Jacobian profile 给出 $b_z\le A_L\epsilon^{\kappa_L}$，离散历史至多 $2^B$ 个码，则

$$
\frac{\mathrm{MSE}}{a^2/3}\ge
4^{-B}(1-L_fA_L\epsilon^{\kappa_L})_+^2.
$$

原有精确 depth/permeability、控制预算和连续解码由此进入同一误差律。

部分到达是零 source slope 的直接推论。令 $\alpha$ 是冻结控制后源不可达的概率，
不可达时实际查询特征合并后有 K 个不同码，质量为 $\pi_j$，则任意解码满足

$$
\mathrm{MSE}\ge\frac{a^2}{3}\sum_j\pi_j^3
 \ge\frac{a^2\alpha^3}{3K^2}.
$$

最近区间重排与 Jensen 证明下界；普通 strict scan 用不同数量的前置常量 helpers 读出码，
不可达区间取中心，其他源值用 value/indicator 精确复制，达到两条界。
总控制预算 M 下：全部不可达时最优为 $a^2/(3M^2)$；
$0<\alpha<1$ 时至少留一个到达配置，精确最优为 $a^2\alpha^3/[3(M-1)^2]$。
这同时计入源值参与选序、部分到达和实际配置是否可区分。

仅 m 条代价随源变化、固定 tie priority 的 MST 至多有 $2^m$ 种拓扑。
现在不只保留 $(a^2/3)4^{-m}$ 下界，还补出最近邻网格上的完整取等构造：
m 个相接方格、每格一条解析变化的边代价产生等概率的全部 $2^m$ 棵树；
源值载体被同一个墙隔断，原有树扫描用 $O(m)$ 常量探针的系数比读出每个 bit，达到该精度。
common affine normalization 通过 reference 差和比例保留这些码。
局部半径 R 的 site features 与 endpoint-local edge costs 至多影响
$m\le d(2R+2)(2R+1)^{d-1}$ 条边，因而拓扑控制精度预算不随路线长度或图像分辨率增长。
构造的源导数在配置内部为零，真实跳跃携带离散信息，与下面的完整 Jacobian/跳跃 profile 一致。
自适应多阶段在冻结既往配置后，第 j 阶段 m_j 条变化边的码数至多 $2^{m_j}$，
总预算 $B=\sum_jm_j$，在该预算类中纯控制的精确最优精度为 $(a^2/3)4^{-B}$。
每阶段最多 $m\ge1$ 条变化边、$\varepsilon>0$ 时，达到 MSE≤ε 的最小深度为
$\lceil[\log_2(a^2/(3\varepsilon))]_+/(2m)\rceil$。
各阶段分配不同比特方格、原有 residual 的独立探针对保留已读码即可取等；
正的模拟源路径则直接复制连续值，消除有限码失真项。

实际压缩特征 F 的全局任务逆模量为
$\omega(r)=\sup_{\|F(x)-F(x')\|\le r}|t(x)-t(x')|$，x 同时计入变化的背景与 payload；
背景仅在实际送给 head 时才追加到 F。它包含不同背景之间的特征混淆。
任意实值标量目标在特征分辨率 $\nu$ 下的最优 worst-case 平方误差恰为 $\omega(2\nu)^2/4$，
允许最优值为无限。有限模量时用兼容目标范围中点取等，无限时任意大的双点混淆证明误差无限。
固定 C 的模量为域限制 $\omega_C\le\omega$。完整选择性 Jacobian 沿源曲线积分，连同配置切换的真实两侧增量，
给出可计算的区分度/误差界；tie-point 的孤立取值也已计入。
这是读出稳定性，不新增训练扰动。
源 $[-a,a]$、完整导数范数至多 B 时，下界 $\min(a^2,\nu^2/B^2)$ 由线性载体取等。

保留**完整特征距离**又给出一般任务在固定 encoder 下的精确读出最优式。
合并相同 head 输入后的质量、目标均值和条件方差为 $w_i,\mu_i,\sigma_i^2$，
$d_{ij}=\|F_i-F_j\|$，则标量 $L_f$-Lipschitz 读出的最优 MSE 为

$$
\sum_iw_i\sigma_i^2+
\min_{|g_i-g_j|\le L_fd_{ij}}\sum_iw_i(\mu_i-g_i)^2.
$$

本地稿给出其非负流对偶和零 gap 证书；
$f(x)=\min_i(g_i+L_f\|x-F_i\|)$ 的 [McShane 扩展](https://doi.org/10.1090/S0002-9904-1934-05978-0)
把有限点上的最优值实现为完整 read-out，凸二次规划使用 [标准强对偶](https://web.stanford.edu/~boyd/cvxbook/)。
真实二分类任务所用的 cross-entropy 也有同一非负流对偶。
令 $p_i=\Pr(Y=1\mid F_i)$，$h_i=\sum_j(\lambda_{ij}-\lambda_{ji})$，则精确最优值为
$\max_{\lambda\ge0,\ q_i=p_i-h_i/w_i\in[0,1]}
\{\sum_iw_iH(q_i)-L_f\sum_{i\ne j}\lambda_{ij}d_{ij}\}$。
节点代价由平方误差换成 Bernoulli entropy，度量传输项完全相同；
零读出斜率还原 prior entropy，充分读出预算还原 conditional entropy。
对二分类，误差事件定义为 $y_if(F_i)<\tau$，$\tau>0$。
仅在异类且 $L_fd_{ij}<2\tau$ 时连边，则最优错误质量**恰为这个二分图的最小带权顶点覆盖＝最小割**。
任意错误集必须盖住冲突边；保留点赋值 $\tau y_i$ 后同一扩展达到下界。
相等阈值允许两端都达到 margin，重复特征的异类质量也统一计入。
完整 source Jacobian/配置跳跃的距离上界可先构造“确定冲突”的子图，其 mincut 给出可证的任务置信误差下界。
这把已有水文换源、血管和立体的特征区分直接接到任务错误质量。

固定线性载体 $F=aU+c$、任意有限方差源 v，则不加干扰的精确读出最优误差为
$v(1-L_f\|a\|)_+^2$，仿射 head 取等。
若 n 个唯一细路径 isotropic 特征各自总 gain（含 source/feature projections）至多 G，
$\|a\|\le\sqrt nG(d-1)^{-k}$。达到相对误差 δ 必须有
$L_f\sqrt nG\ge(1-\sqrt\delta)(d-1)^k$，并有匹配构造；routing 去掉这一指数代价。
完整非线性模型用完整 selective Jacobian 替代线性载体系数界。

高斯线性混源推广到任意半正定 prior covariance、非零均值与背景偏置：
$U\mid C\sim\mathcal N(\mu_C,\Gamma_C)$，$Z=b_C+A_CU+V$，则 component 后验协方差为
$E(C)=\Gamma_C-\Gamma_CA_C^\top(A_C\Gamma_CA_C^\top+\Sigma_C)^\dagger A_C\Gamma_C$。
背景未给 head 时，实际最优误差还精确加上
$\mathbb E\|m_C(Z)-\mathbb E[m_C(Z)\mid Z]\|^2$，其中 $m_C$ 是该 component 的后验均值；
实际协方差为 $\mathbb E[E(C)\mid Z]+\operatorname{Cov}(m_C(Z)\mid Z)$。
这统一了奇异 prior/干扰、仿射变化与未观察到的控制/背景；相反增益的两个 noiseless component 各自可完全恢复，
未读出增益符号时的实际 MSE 仍恰为源方差。
各向同性特例 $\Gamma=vI$ 下，正定干扰由白化载体奇异值决定，无干扰 component 误差为 $v(r-\operatorname{rank}A)$。
单 sweep/唯一细路径上的 n 个各向同性特征在 gain≤G、$\Sigma\succeq\sigma^2I$ 时达到紧界
$\mathrm{MSE}/v\ge[1+(vnG^2/\sigma^2)(d-1)^{-2k}]^{-1}$。
一般多路径先计算完整 profile/特征区分度，再进入同一个恢复框架。

分支末端的同步最优误差也已算出。查询 j 的载体为 $Z_j=Ga_jU+V_j$，
未解析干扰方差 $\nu_j>0$。令 $b_j=\sqrt{\nu_j/v}/G,B=\sum_jb_j$，
所有查询中最大的相对 MSE 的最小值恰为 $B^2/(1+B^2)$，由 $a_j=b_j/B$ 达到。
一组指定误差 $\delta_j$ 可同时实现，当且仅当
$\sum_jb_j\sqrt{\delta_j^{-1}-1}\le1$。
同一分配也给出二元 root-label 的精确分类结果：
$\min_a\max_j P(\widehat U_j\ne U)=\Phi(-G/\sum_j\sqrt{\nu_j})$，
最优 $a_j\propto\sqrt{\nu_j}$。
这里沿用已有独立高斯未解析干扰模型；全非线性特征仍进入前述逆模量与任务信息前沿。
分支结构的 routed 最优值因而由查询需求与真实干扰决定，不增加逐转弯的指数代价。
固定初始端口、任意沿途查询时，同步最优相对 MSE 为 $[1+\Lambda_{\rm visit}(\sqrt{\nu/v})^2]^{-1}$，
分类误差为 $\Phi[-\Lambda_{\rm visit}(\sqrt\nu)]$；
指定误差的精确条件用同一反链式检验 $c_j=\sqrt{\nu_j/v}\sqrt{\delta_j^{-1}-1}$。
前面的 B 公式是末端反链的闭式特例；同一链的密集预测不再虚增源预算。

合成源复制检验纯运输；水文同地形换源检验新增源信息；血管和立体检验沿真实几何的信息区分。
通用 CV 的统一量是“已有局部/上下文信息之后尚未解释的目标不确定性”，以及完整 encoder 是否保留区分它所需的信息。
局部线索、宽度、尺度和多路径都在公式内，不靠幅度小直接声称任务精度低。

## 2. 合成 → 已有真实任务 → 通用 CV

合成源值独立于几何，直接检验运输深度和逐转弯效率。
真实任务用匹配模型和几何分桶检验同一预测，不把任务成功率直接当作独立源复制的误差。

| 已有任务 | 已归档结果 | 对应主线 |
|---|---|---|
| 城市地图 L1 | 旧无耦合 34.7 → 单对 73.1 → 分组 79.5% | 完整 block 的耦合与方向覆盖；五转弯路线补全 +11.1 点 |
| 城市地图 Mamba2D L4 | 四组 77.4 → 翻轴补全 82.9%；发布版 82.0%，补全为其 61% 参数 | 官方 mixer 中覆盖缺失方向 |
| HydroSHEDS 水流 L4 | 单对 → 分组：IoU 24.7 → 27.8；远端 source-specific recall +5.4 点 | 同地形换源，区分河流外观和源信息 |
| 水流 Mamba2D | 四组 → 补全：IoU 22.1 → 25.6；远端 +9.3 点 | 两个已有补全对比 |
| HiPaS 肺 CT | isotropic → routed：95.79 → 96.30%；>128 mm +1.48 点 | 总体饱和时检验远端传播 |
| HVM 肝 CT | 92.82 → 94.24%；>128 mm +8.33 点 | 同样的效率问题在另一器官验证 |
| SceneFlow 与真实立体 | EPE 1.71 → 1.49 px；陡斜无纹理改善 1.56 px；真实场景零样本评估已有 | 代价体中的方向变化与信息稀缺 |

以上均为旧协议成绩。本轮没有用新代码覆盖它们。
城市主对比含历史四种子；肺 CT 主对比五种子；其他主要配置三种子，普通分割目前一粒种子。

通用视觉的桥梁是**完整架构还需多远的运输，以及特征还剩多少条件不确定性**：

- [VMamba，表 10](https://arxiv.org/html/2401.10166v4#A8.T10)：
  加 DWConv 后单向与 cross 扫描的 top-1 差从 1.37 缩至 0.34 点，对应局部预算增加。
- [MambaVision，§4 与表 S.2](https://arxiv.org/html/2407.08083v2)：
  在 224 输入下后两阶段 14/7 的注意力窗覆盖完整特征网格；更大输入时同样的窗仍是局部。
  按实际尺度和窗口计关系，不仅按“混合架构”这个名字推断全局覆盖。
  已对照论文全文及[官方窗口分块代码](https://github.com/NVlabs/MambaVision/blob/main/mambavision/models/mamba_vision.py)：先分窗，再执行该阶段 blocks，最后还原。
- [MambaOut](https://arxiv.org/abs/2405.07992) 的 ImageNet 结果提供已有的局部层级对照。
  本轮不增加 ImageNet 训练或复杂读写架构。
- 普通分割、catchment 和肺 CT 宽度对照保留测量：
  区域中的链接距离短、局部外观强或其他特征已有信息时，收益可以变小。
  肺 CT routed 领先从 256k 时约 +0.52 点变为 3.0M 时 −0.14 点；
  这是观测，不声称已实证识别全部机制。

## 3. b0 对齐与最小补跑

旧 b0 混合前向 $F_+(u)$ 与反向 $F_-(F_+(u))$，关闭耦合没有取消两阶段复合。
它可走正轴段后接负轴段，不能走任意有序转弯。
当前 b0 是 4/6 向独立轴扫描；两者没有普遍的支持包含关系，也不能预言新者精度必然更低。

22 份归档权重的 73 个 coverage gains 全非零。
标量反例：源 (0,2) 经 (2,2) 到 (2,0)，retention 0.5 时复合系数 0.25，
混合增益 0.5 时为 0.125；纯四向之和为零。
2×2 墙角在未 mask 接缝时系数 1，mask 后为 0。
主对角线 k=5 的旧实验仍有每层一整直段的限制，L1–4 共 11/12 运行符合其剖面。

独立 sum4 的 dense main/anti、L1/2 已有三种子，共 12 份记录；
k-turn 深度剖面目前只有 seed 0，不能写成完整三种子。
本轮旧 b0 表图统一标为 uncoupled；紧凑 dense 表改用已有 sum4，完整表保留两者。
原 547 个数值宏重新生成后零变化，另加一个已有纯轴结果的宏。

6000 个既有 TEST 查询的硬掩码参考可达率（R=1，%）：

| 算子 | L1 | L2 | L4 | L8 |
|---|---:|---:|---:|---:|
| 独立轴 family | 0.77 | 17.75 | 58.28 | 92.03 |
| 旧 b0 两阶段 | 5.65 | 31.32 | 71.42 | 96.87 |
| 单对 primitive union | 30.33 | 66.45 | 94.08 | 99.95 |
| 单对两阶段 | 50.25 | 88.32 | 99.55 | 100.00 |
| 全 orthants primitive union | 54.48 | 92.42 | 99.90 | 100.00 |
| 分组两阶段 | 72.50 | 97.68 | 99.98 | 100.00 |

它们是每阶段输出 masked 的几何参考，不是训练网络的实测上限。
实际梯度另有测量；不能用成功率减支持率估计漏墙。
primitive axis/all 检查与既有 0–1 BFS 零不一致。
完整历史影响清单和原始审查细节见 [归档审查](b0_audit_20261130.md)。

**仅修正历史算子身份和理论映射，必须新增正式训练 0 个。**
若下一步要提出当前 protocol 2 内“独立轴 vs coupled”的真实任务结论，
最小新比较是 City maps、L1/C64、两模型各 seeds 0/1/2，共 6 个训练，每个 10000 steps。
冻结同一新卷积、优化器、数据和预算，从同组权重计算总体和分桶，不混用旧 coupled 分数。
这是条件计划，未入队。
水流的 pair/groups、Mamba2D/completion，以及肺/肝/立体的 iso/routed 主比较不因 b0 身份纠正而要求重训。

## 4. 代码、验证与运行状态

当前工厂使用普通残差深度卷积，Gabor 已从这些工厂弃用，不作为本文补救方法或引用。
共享 blocks、mixer factories、原子 checkpoint/恢复、sliding inference 和数值工具已合并。
protocol 2 与旧协议隔离，旧权重评估显式用 legacy=True；新 b0 不继承旧 b0 分数。

新增 [check_propagation_laws.py](../explore3d/theory/check_propagation_laws.py)，无需数据和训练：

    python -B explore3d/theory/check_propagation_laws.py

38 组检查全部通过，最近一次全量耗时 47.675 秒：
800 个正标量精确深度；有限 stencil 依赖；8963 个尺度/offset/初始相位案例；
7680 个完整选择性 value/tangent 前沿；2304 个异构 block 与 1152 个无 margin 边界案例；
96 个真实非线性递归的复数导数阶，包含分数及无理数价格；多路径增益/概率/变分式与 KL 分解；正矩阵 resolvent；
common RMS/affine normalization 的输入恢复、相关输入的任务信息增量；
以及原有多项式、signed gain、有限参数最优值和奇异干扰恢复检查。
新增 423 套各向异性配置的 8460 个 prefix、120 套完整二维交错层级的 570 个中间阶段；
768 套对齐层级的整数递推及 10 个取整边界构造；
4 套二维/三维分支图的终端分配、路径 KL 和有限 softmax 保证；
同步回归/分类最优分配与误差目标可行性。
新端口检查还独立比较端口子集式、所有查询子集式与增广流；
并在二维/三维、有墙与无墙图上逐步核验五次 sweep 的 group 汇总、常数广播、合流 policy 与有限参数保证。
新增 120 套 DAG 的反链/端口宽度式，与独立下界循环流在最优值下方、取等和上方比较；
64 棵树的显式最优门值、沿途读取与有限参数保证；
3600 个有限图像单边种子和 1296 个 R=0、无 margin 的完整选择性阶梯前沿。
本轮再增加完整控制记录的三项误差恒等式、嵌套信息增量；
一般任务的条件均值量化与全部有限编码器枚举比较；
24 套实际 strict 选序扫描的部分到达取等及归一化恢复；
6 套 m=1..6 的网格 MST 构造，共 126 棵不同树，在每个源区间用两点精确积分检查 $4^{-m}$，
独立 Kruskal、树递归、探针比例和归一化共同核验。
4 套自适应阶段预算、60 个联合码的实际选序扫描，再核验 fresh lane groups、identity residual
及逐阶段 common affine normalization 后的全部码保留与精度取等。
本轮增加 224 套联合读出预算：闭式、子水平集积分、实际 clipped carriers 的分段精确积分三方比较，
含零 head、零特征直径、异构 source slopes 和增益重标定；
54 套 noiseless isotropic/width/decoder 案例、24 套一般特征 QP 与重复输入，核对 primal/dual/扩展；
36 套 RMS/LN 的范数、完整归一化 Jacobian 与实际 head 投影证书；
7 套 cross-entropy 的 primal/dual 取等证书，另核对 prior/conditional entropy 两端；
180 套带权二分类冲突图，与所有顶点覆盖枚举、独立增广流和实际扩展读出比较，另查 3 个临界阈值案例。
新增 3 套实数权重的多元 profile 矩阵复合、最低阶和实际余项间隙，以及 12 套带归一化的解析复合完整导数；
同次数项合并、参数相消后升阶与分数阶余项均单独核对。
240 套正载体计算核验精确接缝集合，覆盖单位/非单位步长、不均匀边和空 phase；
1440 个方向预算核对完整 raw 组合、masked 组合、局部混合和实际可达进度；
全开、全闭、单个结构点和单个墙点均显式检查入口/出口 mask 与外侧残差。
本轮增加 48 套实际观测的平方/交叉熵/分类风险分解与取等条件、隐含背景的精确代价、嵌套观测增量，
24 套非嵌套 encoder 的双向信息比较，以及 Y=C、Y=CU 的明确隐藏背景案例。
35 套二分类 r/s 组合逐项验证上下边界、平衡先验的互补标记和中间混合取等，
另用 300 套独立联合分布检查整个区间；s=r 的非零信息收益也单独核对。
16 套二/三分类 posterior 码预算比较全部编码器、独立候选中心搜索与实际 helper scan 的读出，
包括确定标签、空码单元、有限概率平滑和 K=1/K=4 两端。
查询标记的三条 residual identity lanes 再经 6 阶段 common RMS/LN 检查，恢复查询索引及全部已达源。
另有 81 套一般半正定 prior/干扰与非零均值的独立潜变量投影核验；
27 套相反增益背景用联合 Gaussian 积分核对 component 误差与隐藏背景代价，
5 套不同均值、偏置、方差的 Gaussian mixture 用独立 prior×likelihood 积分核对后验；
96 套特征分辨率检查比较全局逆模量与直接兼容目标区间，包含跨背景混淆与实际提供背景码两种情况。
全稿验收新增 868 套完整 strict block 的位集传播矩阵，与 2660 个独立正数载体源列逐项比较；
2660 个 prefix 同时核对最早可达索引的必要充分判据与各类闭式，覆盖零半径、边界、两种起步和 raw/masked 接缝。
另有 240 套交错尺度序列共 800 个阶段，直接比较完整 profile 与实际正数递归，保留粗细变换中的种子与空洞。
显式 sweep 检查增加有限截断的势函数、无单一线性势的无限族，以及最高维字典序例子。
跨背景统一构造另有 5184 套实际载体记录核验：同一套参数、变化的 gate masks、隐藏背景、含零值的源、全部查询，
经过三阶段 RMS/LN 后恢复相同格式的 R。记录级平方/交叉熵最优值与隐藏背景差额逐项吻合，
独立源复制同时达到条件 reach floor；反例中的隐藏标签代价恰为 1/16，未被免费提供给 head。
有限检查用于找反例与回归，完整数学证明另写入本地稿。

本地稿已同步主文与证明，历史表图未改数值。正文和 Impact Statement 保持 8 页，全文 52 页；
最终编译通过，零 overfull、零未定义引用。52 页重新渲染，新增公式/证明与主文页面另作放大检查。
ICML 空脚注 anchor 的既有提示保留，不影响公式、引用或排版。
旧工作笔记和备份不再作为当前定理入口。
窗口精确公式、截面容量章节、scatter/gather 分叉、视频及新读写架构均未重新扩入主线。

远端状态最后确认仍是 11-30，不能当今天的实时状态：
当时旧协议 81 个任务暂停排队（Pathfinder 20、HVM C88 10、分割 51）。
本轮未连接服务器或操作队列。
本地新水网和数据准备原型保留原状，不能据文件存在宣称实验完成。

## 5. 数学强化逐项验收

验收覆盖当前稿的 1 个正式定义、3 个主定理、3 个推论、5 个引理、9 个命题，
以及它们引用的未编号误差、分配、预算与恢复公式。
逐项重推定义与证明，核对达到构造、实际算子及历史结果标签；相关证明入口列在下表。
本轮补全了任意 stencil 的字典序判据、一般 strict 层级的完整状态与化简判据、
跨背景共享载体的实际可观测记录取等，替换了此前不充分的表述。

| 验收对象 | 已落地的结论、证明与构造 | 实际对应及独立核验 |
|---|---|---|
| 依赖定义与最小深度 | 主定理 1、Chains、正载体与解析 generic 证明；在原始 product domain 定义单坐标依赖，完整 block 按实际顺序组合。源复制有常数 lanes 的归一化构造。 | 实际 gate 分支、局部算子、状态通道、注入及读出均保留；正数递归与独立支持检查对照。 |
| 扫描顺序与正交覆盖 | 主定理 2：无有限正循环、pointed cone 与至多 d 层字典序势等价，维数界有达到例子；有限 stencil 压成单势，最近邻恰需全部 orthants。 | 有限依赖图拓扑排序、非最近邻循环及字典序族核验；flips 对应实际 head groups。 |
| 增益、三类选择性与路由 | 主定理 3：固定列的 entropy 最优值、isotropic 的 $(d-1)^{-k}$、路由效率 1；增益—效率精确分离，近等号刚性和有限 logit 最优预算。 | signed、零列和空路径按同一约定处理；谱半径稳定响应、有限 softmax 与熵/KL 核验。 |
| 完整传播与全部路径 | Complete-block profile、min-plus 及实际 Jacobian 包络；连续选择性值/导数同时递推，原输入复用门控有不增加费用的替代载体；所有路径用同一 KL 变分式计账。 | 真实乘积求导、归一化、门控复用、路径多重性、异构实数价格与前后缀独立比较。 |
| 严格阶段与深度—渗透率 | Phases、精确 junction 集合和 footprint 支撑函数；统一有限图像种子、任意起步、R=0、多对阶段、不同半径/价格及 β 饱和规律。 | 真实 raw/masked 关系、边界与零状态进入同一构造和势证书；不补入实际没有的空 phase。 |
| 尺度与局部稀释 | 精确坐标取整、完整 scale-state profile、prefix 化简 iff；独立轴、masked/coupled 零半径种子有显式递推，对齐层级保留整数闭式和紧的 $2S-2$ 对齐预算。 | 868 套完整 block/2660 源列、2660 prefix、800 个新增交错尺度阶段；明确修正 {0,2} 可达而 1 不可达的反例。 |
| 实际任务风险与共同取等 | 平方、交叉熵、分类错误共用 Bayes 风险分解；均值、posterior、共同最优类别给出相应 iff。载体 oracle 跨背景恢复实际记录 R，其最优风险及未提供背景的精确差额都有共同读出构造。 | 48 套实际观测、非嵌套比较、二分类完整紧区间，以及 5184 套共享载体/RMS/LN/零值/查询核验；区分已知位置编号的载体 oracle 和实际网络。 |
| 有限控制与目标编码 | 可观察码、部分到达和不可区分配置的精确失真；条件均值/KL posterior 量化；MST 的 $2^m$ 配置、$4^{-m}$ 精度及自适应预算都有 strict scan 或最近邻树取等。 | 编码器穷举、独立中心枚举、实际 helper probes、树构造、跨阶段 normalization 与 tie 处理。 |
| 解码、归一化与宽度 | 联合控制/连续斜率/特征直径的精确 noiseless 曲线，完整特征距离的回归与 CE 对偶、margin mincut；线性 width/read-out 代价及非嵌套模型比较。 | clipped carriers、QP primal/dual、log-loss 两端、冲突图阈值与标量重标定核验；放大与宽度按实际预算计入。 |
| 多查询与恢复 | 终端/沿途读取由固定初始 ports 与带权反链给出 iff 和精确最优分配；有限参数同时保证。全局逆模量及一般奇异 Gaussian component/隐藏背景误差均有完整证明。 | 五次 sweep 构造、独立循环流/mincut、有限图像兼容区间、潜变量投影与 Gaussian 积分核验。 |
| 合成与已有真实任务 | corridors 对应原语/完整 block；城市、水文、血管、立体按各自实际传播与条件信息解释；普通分割、catchment、宽度对照保留测量。 | 旧 b0、独立 sum4 与已发表 mixer 按真实算子标记；548 个结果宏与实验章节的数值未改；不把几何参考当训练网络硬上限。 |
| 通用 CV 与文档 | 卷积、尺度、残差、窗口/全图支持和目标信息进入同一关系及风险式；dense reach 后的表示与读出代价也有精确判据。当前 MD 是统一入口，旧文件明确归档。 | 已核对 VMamba 表 10、MambaVision 论文全文和官方窗口代码；使用已有证据解释稀释，不新增架构、视频或训练任务。 |

最终核验：38 组 NumPy 数学检查通过；论文标签/引用无重复或缺失；正文与 Impact Statement 8 页，全文 52 页，
零 overfull、零未定义引用，最终 PDF 已渲染复核。完整证明与有限检查分别提供论证和回归证据。
本轮数学强化与全稿验收据此完成。

后续正式实验仍按第 3 节的最小补跑清单执行。当前指令保持不启动正式训练，连通性重训、
大模型检查和新数据任务均保持未启动；远端历史状态也不替换为未经确认的实时状态。
本文件统一维护当前结论和后续实验，历史审查保留证据，不再维护第二套计划。
