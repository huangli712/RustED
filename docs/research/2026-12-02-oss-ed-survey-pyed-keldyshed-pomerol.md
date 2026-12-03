# RustED 外部参考调研报告：pyed · KeldyshED.jl · Pomerol

> 调研方式：三个仓库均浅克隆到临时目录 `/tmp/opencode/ed-survey/`（**未触碰 `/home/yun/Working/devel/Red` 及 nQIST / Feynman**），逐文件阅读源码；活跃度、许可证、release 数据来自 GitHub API（2026-12-02 查询）。所有引用均为固定 commit 的 permalink。
>
> **版本快照**
>
> | 代码 | commit SHA（本次阅读） | 最后提交 | 创建 | commits | release |
> |---|---|---|---|---|---|
> | pyed | `248bd34aa1ba974dc77dad4d8004631fc83d5515` | 2026-06-22 | 2017-04-18 | 66 | 0.0.1 (2025-03-21) |
> | KeldyshED.jl | `40e53e2058bb2d40e2e46eb97776a228d27cc401` | 2026-06-04 | 2019-05-22 | 133 | v0.7.0 (2023-06-20) |
> | Pomerol | `9e1552cfa27ecd2676d5f95f9899eada26b932d4` | 2026-09-05 | 2014-06-11 | 1025 | 2.3 (2026-05-09) |

---

## 1. pyed

### a. 仓库 / 作者 / 许可证 / 活跃度 / 语言 / 构建
- **仓库**：[HugoStrand/pyed](https://github.com/HugoStrand/pyed)（TRIQS 官方文档列为 external application）。
- **作者**：Hugo U. R. Strand（Örebro University），版权 2017–；[LICENSE.txt L1-L17](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/LICENSE.txt#L1-L17)。
- **许可证**：GPL-3.0（`setup.py` 写 "GPL3"，GitHub API 因 COPYING.txt 为全文而显示 NOASSERTION）。
- **活跃度**：低频维护。2026 年的提交全部是 TRIQS API 迁移、DLR 网格支持、2026-01-29 新增玻色 / Fermi-Bose Fock 空间、2026-04 由 Nils Wentzell 加 CMake 子项目文件。21 stars，1 release（[Zenodo 10.5281/zenodo.15063916](https://zenodo.org/records/15063916)）。
- **语言 / 构建**：纯 Python 包；[`setup.py`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/setup.py#L1-L8)（setuptools）+ 仅两行的 [`CMakeLists.txt`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/CMakeLists.txt#L1-L2)。硬依赖 **TRIQS**（`triqs.operators`、`triqs.gfs`、`triqs.utility.mpi`）、numpy、scipy。GitHub 语言统计显示 "Jupyter Notebook" 只是因为文档 notebook 体积最大。

### b. 适用范围
- 有限**费米**多体体系；README 明言目的是“为随机求解器提供小体系精确解作为 benchmark”（[Readme.md L5-L9](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/Readme.md#L5-L9)）。
- 2026-01 起新增**软核玻色**与 **Fermi-Bose 混合**空间的矩阵生成器（见 c），但无纯自旋（spin-S）模块。

### c. Hilbert 空间构造
- **编码**：整数 `0..2^N-1`，用 `np.unpackbits` 展开为占据位；全空间，**无任何对称性分块**（[`SparseMatrixFockStates.py L101-L157`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L101-L157)）。
- 玻色：`Nmax**N` 个“立方”指标，`_cubic_idx_to_state` 按进制拆位，**占据数取 0..Nmax-1**（参数名叫 Nmax，实为能级数，[L171](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L171)、[L223-L233](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L223-L233)）。
- Fermi-Bose：`sparse.kron(c_dag, Ib)` / `kron(If, b_dag)` 直积（[L257-L267](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L257-L267)）。
- **对称性**：无粒子数 / Sz / SU(2) / 动量 / 点群 / 自旋反转 / 粒子空穴 / 宇称分块——一概没有。

### d. 哈密顿量表示
- **算符代数**：直接复用 TRIQS `Operator` 表达式（`c`, `c_dag`），`SparseMatrixRepresentation.sparse_matrix` 逐项（term）将每个因子映射到 `c_dag[i]` 或其 `getH()` 后做稀疏矩阵乘积并累加（[L58-L81](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L58-L81)）。
- **生成算符矩阵构造算法**：向量化——对所有基态一次性置位、`sign = (-1)^(右侧占据位数)`、`packbits` 回整数、构造 COO→CSR（[L121-L157](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L121-L157)，符号规则在 [L138-L140](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseMatrixFockStates.py#L138-L140)）。这就是“算符作用于基态 + 费米符号规则”的 numpy 实现。
- **存储**：scipy CSR（`dtype=float64` 的单位阵 + 复系数项），整空间单矩阵。无不可约表示 / Clebsch-Gordan。

### e. 对角化
- [`_diagonalize_hamiltonian`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L51-L71)：`nstates=None` 时 **`np.linalg.eigh(H.todense())` 全谱稠密**（LAPACK）；给定 `nstates` 时用 **`scipy.sparse.linalg.eigsh(k, which='SA')`**（ARPACK Lanczos）或非厄米 `eigs(which='SR')`。能量以 E₀ 平移。
- **并行**：仅 GF 矩阵元按算符对用 `triqs.utility.mpi.slice_array` + `mpi.all_reduce` 分发（[`TriqsExactDiagonalization.py L29-L43`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/TriqsExactDiagonalization.py#L29-L43)）；对角化本身无并行，无 GPU。

### f. 观测量与 Green 函数
- 配分函数 Z、自由能 Ω、密度矩阵 ρ = U·diag(e^{-βE}/Z)·U†（[L74-L83](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L74-L83)、[L124-L134](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L124-L134)）；期望值（稠密 ρ 路径或稀疏本征矢循环，[L96-L121](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L96-L121)）。
- **G(τ)**：任意两算符的 −⟨T O₁(τ)O₂(0)⟩，本征基下 `einsum` 直接求和（[L311-L327](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L311-L327)）；**G(iωₙ)** Lehmann 和，ξ=±1 区分费米/玻色统计（[L330-L354](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L330-L354)），但文档注明“目前不支持玻色型频率响应”（[Documentation.ipynb L219](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/doc/Documentation.ipynb#L219)）。
- **高频尾**：用嵌套对易子 [[H,b],…] 的期望值直接算 c_k（[L357-L405](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L357-L405)）。
- **多时间关联函数**（pyed 最有特色的部分）：G⁽³⁾(τ₁,τ₂)、G⁽⁴⁾(τ₁,τ₂,τ₃) 仅在**时间排序四面体**内计算，再把 [0,β)³ 立方体分解为 6 个四面体并带置换符号填充（[`CubeTetras.py L65-L76`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/CubeTetras.py#L65-L76)、[L263-L308](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/SparseExactDiagonalization.py#L263-L308)）；平方分解为 2 个三角形（`SquareTriangles.py`）。另有 Wick 型断连 G₄（`set_g40_tau`）。
- **无**：实时间 / Keldysh、Lehmann 极点列表导出、双粒子 Matsubara 函数、顶点、磁化率模块（只能当两算符响应算）、动力学结构因子、纠缠熵。

### g. 杂质特有
- 无：没有 Δ(iω) 离散化、没有 DMFT、没有非平衡 / 偏压 / 时间演化。只是通用有限体系求解器。

### h. 输入输出与界面
- Python API：`TriqsExactDiagonalization(H, fundamental_operators, beta)`，`set_g2_tau / set_g2_iwn / set_g3_tau / set_g4_tau[_matrix]` 直接写入 TRIQS `Gf`（`MeshImTime`、`MeshDLRImTime`、`MeshImFreq`、`MeshProduct`）（[`TriqsExactDiagonalization.py L48-L251`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/pyed/TriqsExactDiagonalization.py#L48-L251)）。
- HDF5 通过 TRIQS `HDFArchive`（见 [`benchmark/hubbard_atom_two_bathsites/calc.py L96-L104`](https://github.com/HugoStrand/pyed/blob/248bd34aa1ba974dc77dad4d8004631fc83d5515/benchmark/hubbard_atom_two_bathsites/calc.py#L96-L104)）；`ParameterCollection` 注册到 TRIQS h5 格式。无配置文件。

### i. 值得借鉴 / 局限
- **值得借鉴**：(1) 时间立方体 → 6 四面体的置换符号分解，是计算多时间关联函数最简洁的实现；(2) 用对易子期望值直接得到高频尾系数；(3) 向量化（位运算 + packbits）的费米符号计算；(4) “结果直接填入宿主 GF 容器”的 API 风格。
- **局限**：无对称性分块 → 指数爆炸；默认稠密全谱；玻色占据数 0..Nmax-1 的 API 怪癖；无 Lehmann 极点数据结构；代码量约 1.3 kLOC，是脚本级而非库级。

---

## 2. KeldyshED.jl

### a. 仓库 / 作者 / 许可证 / 活跃度 / 语言 / 构建
- **仓库**：[krivenko/KeldyshED.jl](https://github.com/krivenko/KeldyshED.jl)；文档 [krivenko.github.io/KeldyshED.jl](https://krivenko.github.io/KeldyshED.jl)（Documenter.jl）。
- **作者**：Igor Krivenko（2019–2026）；`evolution.jl` 与 Hugo U. R. Strand 合作；首版是 **TRIQS/atom_diag 的 Julia 移植**（[README L14-L18](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/README.md#L14-L18)）。
- **许可证**：GPL-3.0。
- **活跃度**：注册 Julia 包，v0.7.0；2026-05 合并 PR #11 支持复系数哈密顿量；CI 测 Julia 1.5–1.12（[CI.yml L23-L32](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/.github/workflows/CI.yml#L23-L32)）。15 stars。
- **语言 / 构建**：Julia ≥1.5；依赖 [`Keldysh.jl`](https://github.com/kleinhenz/Keldysh.jl) 0.6.1（MIT，**2023-05 后未更新**）、DataStructures、Distributed、SparseArrays（[Project.toml L6-L18](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/Project.toml#L6-L18)）。

### b. 适用范围
- 有限**费米**模型（杂质 / 小团簇）；明确用途是为 CT-HYB 与 N-crossing 近似提供辅助问题解（[docs/src/index.md L4-L12](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/docs/src/index.md#L4-L12)）。无玻色、无纯自旋。

### c. Hilbert 空间构造
- **编码**：`FockState = UInt64` 位掩码（≤64 个模式）（[hilbert.jl L155](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L155)）；`FullHilbertSpace` 维数 `1 << length(soi)`；`SetOfIndices` 是 `SortedDict{IndicesType, Int}`，**复合指标可混合 String/Int**（如 `(atom, "up", orb)`）（[L57-L60](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L57-L60)、[L194-L208](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L194-L208)）。
- **子空间**：`HilbertSubspace` = Fock 态列表 + 反向 `Dict`（[L365-L397](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L365-L397)）。
- **对称性 —— 自动静partition（TRIQS atom_diag 算法）**：Seth, Krivenko, Ferrero, Parcollet, *CPC* **200**, 274 (2016) 4.2（[DOI 10.1016/j.cpc.2015.10.023](https://doi.org/10.1016/j.cpc.2015.10.023)，[arXiv:1507.00175](https://arxiv.org/pdf/1507.00175)）：
  - Phase I：并查集（`IntDisjointSets`）把 H 作用后互相连通的基态合并（[hilbert.jl L879-L905](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L879-L905)）；
  - Phase II：对每个 (c†, c) 对做"zigzag"深度优先遍历，保证每个场算符**至多把一个子空间映到一个子空间**（[L942-L1018](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L942-L1018)）；
  - 额外 `symmetry_breakers` 参数：强制某些（可能破坏 H 对称性的）算符与 H 共享不变子空间（[ed_core.jl L119-L130](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/ed_core.jl#L119-L130)）。
- **语义要点**：该算法按 H 的连通性隐式发现 N、Sz、宇称以及隐藏守恒量（论文 Table 1：旋转不变 Slater 模型 276 块 vs 用 N+Sz 的 36 块），**但不对区块用量子数标记**，不提供“选取 N=3, Sz=0 块”的接口，也不做 SU(2) 多重态分组 / Clebsch-Gordan / 动量标记。
- 直积与商空间 `⊗`、`/`、`product_basis_map`、`factorized_basis_map`（[L281-L349](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L281-L349)）——为部分迹服务。

### d. 哈密顿量表示
- **算符代数**（`Operators` 模块）：`CanonicalOperator{dagger, indices}`，规范序 `c†₁ < c†₂ < … < c₂ < c₁`（[operators.jl L77-L97](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/operators.jl#L77-L97)）；`Monomial` 有序乘积；`OperatorExpr{S}` 多项式（S 可为 Float64 / ComplexF64）。
- **编译到位掩码**：每个单项式预处理成 `annihilation_mask / creation_mask / annihilation_count_mask / creation_count_mask`（[hilbert.jl L705-L773](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L705-L773)）；作用在 `StateDict`（稀疏字典态）上只需 AND / XOR + `count_ones` 奇偶性得符号（[L782-L799](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/hilbert.jl#L782-L799)）。count-mask 技巧值得抄。
- **矩阵构造**：逐列把单位矢量作用 H 得到每个子空间的**稠密** `Matrix{S}`（[ed_core.jl L170-L179](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/ed_core.jl#L170-L179)）。
- **本征基下的场算符块**：`cdag_matrices[n][sp] = U_to† · mat · U_from`（[L207-L238](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/ed_core.jl#L207-L238)）；`monomial_matrix` / `operator_blocks` 通过 `connection` 字典沿子空间链乘任意单项式（[L582-L675](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/ed_core.jl#L582-L675)）。
- 无不可约表示 / CG。

### e. 对角化
- 每个区块 **`LinearAlgebra.eigen(Hermitian/Symmetric)` 全谱稠密**（Julia LAPACK）（[ed_core.jl L181-L184](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/ed_core.jl#L181-L184)）；能量以全局基态平移，子空间按最低能量排序（L187-L196）。**无 Lanczos**。
- 并行：仅 GF 填充用 `Distributed.@distributed`（`DistributedGFFiller`，[gf.jl L157-L185](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/gf.jl#L157-L185)）；对角化串行。

### f. 观测量与 Green 函数 —— **KeldyshED.jl 的核心**
- `partition_function`、`density_matrix`（本征基下按块对角）（[evolution.jl L33-L48](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/evolution.jl#L33-L48)）。
- **围道 Green 函数**：G_ij(t₁,t₂) = −i Tr[ρ T_C c_i(t₁) c†_j(t₂)]，ρ = e^{−βH}/Z，在 **三种围道**上求值：`FullTimeGrid`（三分支 Konstantinov–Perel′ 围道）、`KeldyshTimeGrid`（二分支，初态为解耦热态 + 显式 β）、`ImaginaryTimeGrid`；标量 / 列表 / 矩阵值三种形式（[gf.jl L92-L134](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/gf.jl#L92-L134)、[L233-L310](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/gf.jl#L233-L310)、[L441-L452](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/gf.jl#L441-L452)）。围道排序由 `Keldysh.jl` 的 `heaviside(t1,t2)` 决定，结果为时间平移不变（只依赖 Δt）。
- 导出列表只有 `computegf`（[KeldyshED.jl L28-L42](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/KeldyshED.jl#L28-L42)）：**没有**专门的 G^R / G^A / G^> / G^< 投影函数（需自行按分支取 (t₁,t₂)），**没有** Matsubara 频率、双粒子函数、磁化率、顶点。
- **演化算符**：S(t,t′) = exp(−i∫H) 在本征基下逐块对角，返回 Keldysh.jl 的 `GenericTimeGF` 容器（[evolution.jl L65-L71](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/evolution.jl#L65-L71)）；`tofockbasis / toeigenbasis` 基变换（L83-L111）。
- **部分迹**：`partial_trace`、`reduced_density_matrix`、`reduced_evolution_operator` 对一组复合指标 `target_soi` 把环境自由度 trace 掉（[L127-L148](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/evolution.jl#L127-L148)、[L184-L254](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/evolution.jl#L184-L254)）。约化密度矩阵可用于纠缠熵，但包本身无纠缠测度函数。

### g. 杂质特有 —— 精确说明它做什么 / 不做什么
- **做**：**平衡态** ED（H 不含时）+ 把**平衡** GF 写到 Keldysh / KP 围道上（非平衡“格式”，但非非平衡物理）；精确的（含时无关）演化算符及其对环境的约化版本——这是为 N-crossing / CT-HYB 等提供辅助量的设计（docs 示例用两个耦合 Kanamori 原子，[example.md L132-L154](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/docs/src/example.md#L132-L154)）。
- **不做**：Δ(iω) 离散化（测试里 bath 能级由用户给定，[test/gf.jl L46-L56](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/test/gf.jl#L46-L56)）、DMFT 循环、偏压 / 非平衡稳态、含时 H 的实时演化（S(t,t′) 仅对不含时 H 精确）。

### h. 输入输出与界面
- Julia API；结果为 `Keldysh.jl` 容器（`TimeInvariantFullTimeGF` 等）；测试用 HDF5 读取 **ALPS 格式**参考 GF（`Keldysh.ALPSTimeGF`，[test/gf.jl L90-L105](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/test/gf.jl#L90-L105)）。无配置文件。

### i. 值得借鉴 / 局限
- **值得借鉴**：(1) 位掩码 + count-mask 的单项式编译与 O(1) 符号计算；(2) `symmetry_breakers` 机制（保证观测量算符不破坏分块）；(3) 混合类型复合指标；(4) 直积 / 商空间与部分迹的抽象（开放体系 / 约化密度矩阵一步到位）；(5) “connection 字典”作为子空间间的图，GF 求和按图遍历（[gf.jl L113-L132](https://github.com/krivenko/KeldyshED.jl/blob/40e53e2058bb2d40e2e46eb97776a228d27cc401/src/gf.jl#L113-L132)）。
- **局限**：全谱稠密对角化，无 Lanczos；仅费米；无 Matsubara 频率 / 双粒子；区块无量子数标签；依赖 2023 年起未更新的 Keldysh.jl。

---

## 3. Pomerol

### a. 仓库 / 作者 / 许可证 / 活跃度 / 语言 / 构建
- **仓库**：[pomerol-ed/pomerol](https://github.com/pomerol-ed/pomerol)（原 `aeantipov/pomerol`，已 301 重定向）；文档 [pomerol-ed.github.io/pomerol](http://pomerol-ed.github.io/pomerol/)（Doxygen）；TRIQS 接口 [pomerol-ed/pomerol2triqs](https://github.com/pomerol-ed/pomerol2triqs)（GPL-3.0，自述"Quick and dirty"，2026-11-29 仍有推送）。
- **作者**：Andrey Antipov、Igor Krivenko（现维护者），贡献者含 Iskakov、Otsuki、Wentzell、Strand、Kiese 等（[README L133-L144](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/README.md#L133-L144)、[CITATION.cff](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/CITATION.cff#L3-L20)）。
- **许可证**：**MPL-2.0**（2.0 起，[README L123-L125](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/README.md#L123-L125)）。
- **活跃度**：**三者中最活跃、最成熟**：1025 commits，release 1.3 (2019) → 2.0 (2021-11) → 2.1 (2022-12) → 2.2 (2025-09) → 2.3 (2026-05-09)；conda 包 `krivenko::pomerol`；50 stars。引用用 Zenodo DOI [10.5281/zenodo.17900](https://doi.org/10.5281/zenodo.17900)（**未找到期刊论文**）。
- **语言 / 构建**：C++11，CMake ≥3.11；依赖 **Eigen 3**（≥3.1，<5）、**libcommute ≥1.0.0**（Krivenko 的算符代数 DSL + `space_partition`，MPL-2.0，CMake 自动 FetchContent）、Boost 头文件、**MPI-3.0**；OpenMP 可选；Catch2 测试；`-DProgs=ON` 时需 gftools（HDF5 经 ALPSCore）（[CMakeLists.txt L11-L143](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/CMakeLists.txt#L11-L143)）。

### b. 适用范围
- 有限晶格上相互作用的**费米子 + 玻色子**，有限温（[README L11-L15](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/README.md#L11-L15)）。libcommute 表达式支持**任意静态类型的复合指标**（`IndexTypes...` 变参模板）。
- 预设 `LatticePresets`（指标 = (site: string, orbital: ushort, spin: enum{down=0, up=1, undef=-1})）：Level、Hopping、Magnetization、**Pairing**（2.2 新增，超导配对）、NupNdown、Spinflip、PairHopping、S±S∓、SzSz、SS、CoulombS、**CoulombP（Kanamori）**、BosonLevel、BosonInteraction、**HolsteinInteraction**（[LatticePresets.hpp](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/LatticePresets.hpp#L28-L761)）。
- 自旋：只以自旋-1/2 费米子形式出现，无独立 spin-S 算符。

### c. Hilbert 空间构造
- **编码**：libcommute `hilbert_space<IndexTypes...>` = 各基本空间的直积；费米基本空间维数 2，玻色基本空间维数 **`2^bits_per_boson`**（默认 1 → 只有 {0,1} 两个态！）（[HilbertSpace.hpp L76-L119](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/HilbertSpace.hpp#L76-L119)）；基态指标为混合进制整数。libcommute 的“稀疏 Hilbert 空间”被明确拒绝（L117-L118）。
- **对称性 —— 与 KeldyshED.jl 同源的自动分块**：`HilbertSpace::compute()` Phase I 用 H 调 libcommute `space_partition`，Phase II 对每个费米 (c†, c) 调 `merge_subspaces`（[L144-L169](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/HilbertSpace.hpp#L144-L169)）。**2.0 起废弃了“量子数”概念**（旧版 Symmetrizer 被移除，[CHANGELOG L112-L116](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/CHANGELOG.md#L112-L116)）。
- `StatesClassification` 存每块的 Fock 态列表 + 态→块索引（[StatesClassification.hpp L43-L118](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/StatesClassification.hpp#L43-L118)）。
- 同样**无**量子数标签、无 SU(2)/动量/点群/PH 的显式构造，无 CG。`doc/symmetry.tex` 讨论了单粒子指标置换对称性可减少 GF 分量计算，但结尾是"TODO: 是否有高效算法检查 P 的存在？"——**未实现**（[symmetry.tex L103](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/doc/symmetry.tex#L103)）。

### d. 哈密顿量表示
- **算符代数**：libcommute `expression<ScalarType, IndexTypes...>` DSL（含玻色生成/湮灭算符）。
- **区块矩阵**：`HamiltonianPart::prepareImpl` 用 libcommute `basis_mapper` 的 `mapped_basis_view` 把块内 Fock 态映射为视图，**逐列把单位 ket 作用 `loperator`**（即算符作用于基态 + 费米/玻色符号），得 **Eigen 稠密 `MatrixXd/MatrixXcd`**，并断言厄米（[HamiltonianPart.cpp L56-L76](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/HamiltonianPart.cpp#L56-L76)）。实/复类型**运行时**选择。
- **对角化**：`Eigen::SelfAdjointEigenSolver` 全谱，之后矩阵被本征矢矩阵 U 替换（[L90-L102](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/HamiltonianPart.cpp#L90-L102)）；`reduce(Cutoff)` 截掉高于 E₀+Cutoff 的本征值（L151-L172）。
- **单项式算符**：`MonomialOperator` = 任意 c/c†/a/a† 乘积，按 `Partition.find_connections` 得块对的 `boost::bimap`（左右各至多一块）（[MonomialOperator.hpp L57-L195](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/MonomialOperator.hpp#L57-L195)）；`MonomialOperatorPart::computeImpl` 先对源块本征矢列作用算符，再 `ULeft† * OURight` 并 `sparseView(Tolerance)` 舍入为 **Eigen 稀疏**（行主 + 列主两份）（[MonomialOperatorPart.cpp L48-L92](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/MonomialOperatorPart.cpp#L48-L92)）。派生类：`FieldOperator` / `CreationOperator` / `AnnihilationOperator`、`QuadraticOperator`（含反常 cc† / cc）、`QuarticOperator`。

### e. 对角化
- 全谱稠密（Eigen）；**无 Lanczos / ARPACK / PETSc**。
- **并行**：自研 `mpi_dispatcher` **master–worker 非阻塞 MPI**（[mpi_dispatcher.hpp L11-L120](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/mpi_dispatcher/mpi_dispatcher.hpp#L11-L120)）把各块分发到各 rank，随后 **`MPI_Bcast` 把每个块复制到所有 rank**（[Hamiltonian.cpp L27-L99](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/Hamiltonian.cpp#L27-L99)）——任务并行而非数据并行，内存不分布。OpenMP 用于 2PGF（README L90-91）。无 GPU。

### f. 观测量与 Green 函数 —— Pomerol 最强项
- `DensityMatrix`：Gibbs 权重按块存储，`truncateBlocks(Tol)` 标记可忽略块（[DensityMatrix.hpp L34-L87](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/DensityMatrix.hpp#L34-L87)）；`EnsembleAverage` 对任意单项式算符求 ⟨O⟩（含四次算符如双占据）。
- **单粒子 Matsubara GF**：`GreensFunction(S,H,F1,F2,DM)` 对任意两个场算符 → **正常与反常** GF；可按整数 n 给 iωₙ、按任意复 z 求值（因此可给实轴 ω+iη）、`of_tau(τ)` 给虚时（[GreensFunction.hpp L36-L147](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/GreensFunction.hpp#L36-L147)）。Lehmann 项 = `Residue/(z−Pole)`，残差 = F1·F2·(w_outer + w_inner)，用**索引追逐（chase indices）**遍历稀疏块（[GreensFunctionPart.cpp L23-L110](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/GreensFunctionPart.cpp#L23-L110)）。
- **TermList 极点合并**：`PoleResolution`（极点判同）、`CoefficientTolerance`（系数判零）——所有 Lehmann 类统一暴露（CHANGELOG 2.2）。
- **双粒子 Matsubara GF** χ_ijkl(iω₁,iω₂;iω₃,iω₄=ω₁+ω₂−ω₃)（[TwoParticleGF.hpp L50-L167](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/TwoParticleGF.hpp#L50-L167)）；实现分 **NonResonantTerm** 与 **ResonantTerm**（z₁=z₂、z₂=z₃ 共振处的 β·w 与 w−w′ 系数分开处理，[TwoParticleGFPart.cpp L267-L298](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/src/pomerol/TwoParticleGFPart.cpp#L267-L298)），双重追逐索引（L189-L265），支持算符次序置换与预计算频率列表缓存；`TwoParticleGFContainer` 管理全指标组合。
- **Vertex4**：Γ = χ − χ⁰（Wick 部分，带 Matsubara 容器缓存）（[Vertex4.hpp L31-L47](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/Vertex4.hpp#L31-L47)）。
- **Susceptibility**：玻色型 χ_AB(iωₙ) = ∫₀^β Tr[ρ A(τ)B]，`subtractDisconnected` 三种方式给连通部分，`of_tau`（[Susceptibility.hpp L40-L171](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/Susceptibility.hpp#L40-L171)）。
- **ThreePointSusceptibility**（2.1）：费米–玻色三点函数，PP / PH / xPH 三通道、两个频率（[ThreePointSusceptibility.hpp L44-L63](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/include/pomerol/ThreePointSusceptibility.hpp#L44-L63)）。
- **无**：实时间 / Keldysh、纠缠测度、专门的动力学结构因子（只能通过 z=ω+iη 与自选 A/B 自行组合）。

### g. 杂质特有
- 自带 `anderson_model` 可执行程序：`--U --ed --levels --hoppings`——**bath 能级与杂化由用户直接给定，不做 Δ(iω) 自动离散化**（[prog/anderson_model.hpp L40-L99](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/prog/anderson_model.hpp#L40-L99)）；另有 `hubbard2d_model.hpp`。无 DMFT 循环；作为 DMFT 杂质求解器需通过 pomerol2triqs 接 TRIQS（集成深度未逐一核对）。

### h. 输入输出与界面
- **C++ 库 API**，统一 `construct → prepare → compute` 三段式（[tutorial/example2site.cpp L34-L44](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/tutorial/example2site.cpp#L34-L44)，完整示例 L46-L383）。
- **2.0 起删除了旧的输入文件层 / `Lattice` 类**，现在只有 C++ API 与 CLI。可执行程序用 `args.hxx`：`--beta --calc_gf --calc_2gf --gf.eta --gf.step --gf.D --wf_min/max --wb_min/max --2pgf.indices --2pgf.reduce_tol --2pgf.coeff_tol`（[quantum_model.cpp L29-L47](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/prog/quantum_model.cpp#L29-L47)）。
- **输出**：gftools `grid_object.savetxt` 写纯文本 `.dat`（`gw_imfreq_*.dat`、`gw_refreq_*.dat`、`chi*.dat`、`spectrum.dat`，[L129-L261](https://github.com/pomerol-ed/pomerol/blob/9e1552cfa27ecd2676d5f95f9899eada26b932d4/prog/quantum_model.cpp#L129-L261)）；HDF5 需经 ALPSCore（gftools，可选）；TRIQS `Gf` 对象经 pomerol2triqs；conda 安装。

### i. 值得借鉴 / 局限
- **值得借鉴**：(1) **Lehmann 表示的数据结构**——`TermList` 以极点分辨率哈希合并 coinciding poles、系数容差剪枝、**2PGF 共振项/非共振项分离**，这是三者中唯一正确处理 1/(iω+iν) 奇点的实现；(2) “追逐索引”的稀疏块乘法，避免稠密中间量；(3) `DensityMatrix::truncateBlocks` + `Hamiltonian::reduce` 的热权重截断；(4) 任意单项式算符（含玻色、Holstein）→ 块对连接 `bimap` 的统一抽象；(5) 运行时实/复分派；(6) 物理量容器（GFContainer / TwoParticleGFContainer / 3PSusc 容器）+ MPI 任务分发。
- **局限**：全谱稠密对角化；MPI 为复制式任务并行；玻色默认 2 态截断；区块无量子数标签、无 SU(2)/动量/CG；仅 Matsubara；C++11；无期刊论文；输入文件层已删。

---

## 4. 并排对比

| 维度 | pyed | KeldyshED.jl | Pomerol |
|---|---|---|---|
| 语言 / 许可证 | Python / GPL-3.0 | Julia / GPL-3.0 | C++11 / **MPL-2.0** |
| 活跃度（2026-12） | 低频维护，66 commits | 低频，133 commits | **高**，1025 commits，2.3 (2026-05) |
| 外部依赖 | TRIQS, numpy, scipy | Keldysh.jl（2023 停更） | Eigen 3, libcommute, Boost, MPI |
| 粒子种类 | 费米；玻色/Fermi-Bose 生成器（2026 新增） | 仅费米 | **费米 + 玻色（Holstein）** |
| 基态编码 | int 0..2^N−1 位展开 | `UInt64` 位掩码 | libcommute 混合进制直积 |
| 对称性 / 分块 | **无** | 自动静partition（TRIQS atom_diag 两阶段 + 并查集 + zigzag）+ `symmetry_breakers` | 同一算法（libcommute `space_partition`），2.0 起弃用量子数 |
| 量子数标签 / SU(2) / 动量 / 点群 / CG | 无 | 无（隐式发现，不可选块） | 无（同左；置换对称性仅 TODO） |
| 算符代数 | TRIQS `Operator` → CSR | 自研单项式 → **位掩码 + count-mask** | libcommute DSL（变参指标类型） |
| H 存储 | scipy CSR 整空间 | 每块稠密 `Matrix` | 每块稠密 Eigen 矩阵；算符块 Eigen 稀疏（容差） |
| 对角化 | `eigh` 全谱 / `eigsh` (ARPACK) | `eigen` 全谱（LAPACK） | `SelfAdjointEigenSolver` 全谱 |
| Lanczos | ✔（可选 nstates） | ✘ | ✘ |
| 并行 | GF 元 MPI 分发 | `Distributed.@distributed` 填 GF | **master–worker MPI（复制式）+ OpenMP（2PGF）** |
| 热力学 | Z, Ω, ρ, ⟨O⟩, 截断 ✘ | Z, ρ, 约化 ρ | ρ, ⟨O⟩, `truncateBlocks`, `reduce` |
| G(iωₙ) / G(τ) | ✔（τ 任意两算符；iωₙ 仅费米） | ✘ / 围道含虚时段 | ✔ 正常 + **反常**，任意 z 与 τ |
| Lehmann 极点数据结构 | ✘ | ✘ | ✔ TermList + 容差 |
| 实时 / Keldysh | ✘ | **✔ 2 分支与 3 分支 KP 围道 G；演化算符；约化演化算符** | ✘ |
| G⁽³⁾/G⁽⁴⁾ 多时间 | ✔ 虚时，四面体分解 | ✘ | ✔ Matsubara 2PGF + Vertex4 + 三点（PP/PH/xPH） |
| 磁化率（连通） | 仅两算符响应 | ✘ | ✔ 单能 + 三点 |
| 纠缠 | ✘ | 可由约化 ρ 自算 | ✘ |
| 杂质：Δ(iω) 离散化 | ✘ | ✘ | ✘（bath 参数手填） |
| 杂质：DMFT / 非平衡 / 偏压 | ✘ | ✘（平衡 ED 的围道 GF） | ✘（pomerol2triqs 可接 TRIQS） |
| I/O | TRIQS `Gf`, HDFArchive | Keldysh.jl 容器， HDF5/ALPS 读参考 | C++ API + CLI；`.dat` 文本；HDF5 经 ALPSCore；conda |
| 文档形式 | 单 notebook | Documenter 站点 + docstrings | Doxygen + tutorial 源文件 |

---

## 5. 其他值得注意的 ED 代码（简述）

- **TRIQS/atom_diag**（[triqs/triqs](https://github.com/triqs/triqs)，C++/Python，GPL-3.0，2026-10 仍活跃）：KeldyshED.jl 与 Pomerol 共同的算法祖先。自动静partition、用户量子数、粒子数窗口三种分块；块内 QR 全谱；Matsubara 原子 GF。文档自述"不是大规模 ED 求解器的替代品"。
- **QuSpin**（[quspin/QuSpin](https://github.com/quspin/QuSpin)，Python/Cython，BSD-3，2026-04 推送，340 stars）：晶格自旋/费米/玻色 ED 的事实标准；按 N、Sz、动量、自旋反转、粒子空穴、点群构造对称扇区，全谱与 Lanczos（ARPACK/PARPACK）、多种含时演化求解器与纠缠测度。本次仅核实了仓库元数据，功能描述来自既有了解（**未逐文件核对**）——若 RustED 需要显式对称扇区，这是三者之外的必看对象。
- **EDRIXS**（[EDRIXS/edrixs](https://github.com/EDRIXS/edrixs)，Fortran90 + Python，GPL-3.0；Wang, Fabbris, Dean, Kotliar, *CPC* 243, 151 (2019)）：针对 XAS/RIXS 的 ED，Lanczos + 并行 ARPACK + Krylov 子空间谱计算，MPI。请求中的"edrix"可能指此；独立名为 edrix 的包**未能定位**（unverified）。
- **EDIpack**（[EDIpack/EDIpack](https://github.com/EDIpack/EDIpack)，Fortran/C++，GPL-3.0，SciPost Phys. Codeb. 58）：基于 Lanczos 的**分布内存 MPI** 杂质 ED 求解器，支持正常 / s 波超导 / 自旋不守恒（SOC）问题与电声耦合，面向 DMFT；2025 年有 `EDIpack2py` Python API。对 RustED 的“Lanczos + DMFT”路线最具参考价值。
- **ALPS / ALPSCore**（[ALPSCore/ALPSCore](https://github.com/ALPSCore/ALPSCore)，C++，MIT，2026-09 推送）：通用框架（含 ED 求解器、全谱/Lanczos），其 HDF5/ALPS 格式被 Keldysh.jl（读参考 GF）与 gftools（Pomerol 程序 HDF5）用作互操作层。
- **TPRF 与“Hubbard 原子”基准**：pyed 本身就是 TRIQS 生态的 Hubbard 原子 / 小团簇基准工具（TRIQS 应用页列为 external application），TPRF 的双粒子响应函数测试依赖它；Pomerol 在 Zenodo 摘要中亦自述“常作为 CT-QMC 的 benchmark”。
- **SpinPack**：Lanczos 型自旋 ED（有限温 Lanczos、阻挫磁体），本次**未能定位官方仓库**（unverified）。
- 辅助库：**libcommute**（[krivenko/libcommute](https://github.com/krivenko/libcommute)，MPL-2.0）提供算符 DSL + `hilbert_space` + `space_partition` + `loperator`——RustED 若走 Pomerol 路线，需要在 Rust 中重写这一层；**gftools**（[pomerol-ed/gftools](https://github.com/pomerol-ed/gftools)，MIT，2022 后未更新）。

---

## 6. 对 RustED 范围讨论的直接启示（摘要）

1. **三者都没有显式对称扇区**（SU(2) 多重态、动量、点群、粒子空穴、CG 系数）。两套成熟实现都依赖 TRIQS 自动静partition：实现简单、自动发现隐藏守恒量，但区块不可按量子数检索。若 RustED 需要“N / Sz / k / 不可约表示”显式扇区（例如晶格团簇、谱函数按对称性标记），必须自行设计，QuSpin 是外部参考。
2. **三者都没有 Lanczos 主路径**（pyed 仅可选 ARPACK）；实用规模受限于块内全谱稠密对角化。若 RustED 要做大杂质 / 团簇，Lanczos 分支应参考 EDIpack 而非这三者。
3. **三者都不做 Δ(iω) 离散化与 DMFT 循环**——这部分 RustED 需全新设计。
4. 可直接吸收的构件：Pomerol 的 TermList/共振项 Lehmann 机制与 MPI 块分发；KeldyshED.jl 的位掩码算符编译、`symmetry_breakers`、部分迹/约化演化算符、围道 GF 框架；pyed 的四面体多时间分解与对易子高频尾。

---

## 7. 未验证事项清单

- Pomerol 是否有期刊论文：仅找到 Zenodo DOI，**未找到期刊发表**。
- `pomerol2triqs` 的功能范围（仅核实仓库存在、许可证、2026-11-29 推送，未读源码）。
- Pomerol `TwoParticleGFContainer` / `IndexContainer4.hpp` / `hubbard2d_model.hpp` 存在但未逐行阅读。
- KeldyshED.jl `OperatorExpr` 的内部容器类型（只读了 `operators.jl` 前 150 行）。
- QuSpin 的功能细节仅来自既有知识，未逐文件核对。
- "edrix" 与 "SpinPack" 的官方仓库未定位。
