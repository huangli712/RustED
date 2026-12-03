# RustED 生态调研报告：Rust 语言 ED 工具、可复用构建块与相邻多体代码

> 调研日期：2026-12-02。所有版本/日期来自 crates.io API、GitHub REST API（匿名）、`git clone --depth 1` 得到的提交 SHA 以及 docs.rs。
> 标记说明：✅ = 已下载源码/克隆仓库并阅读；🟡 = 仅通过 registry/docs.rs/README 核实存在与状态；❌ = 无法访问或未核实。

## 0. 方法与局限（必读）

- 环境中 **没有可用的 `gh`**（shim 空壳），也无 GitHub token；匿名 API 很快触发共享 IP 限流，因此 GitHub 覆盖面来自：topic 页面（`exact-diagonalization`/`condensed-matter`/`quantum-many-body` + language:Rust）、若干关键词/README 搜索、crates.io 搜索、代码搜索引擎、网页搜索。**未能执行 GitHub 代码搜索**，可能遗漏无 README/无 topic 的个人仓库。
- Zenodo 从本环境不可达（连接被重置）→ Zenodo **未核实**。arXiv API 返回 403，但 arXiv 网页搜索可用：`Rust AND "exact diagonalization"`、`Rust AND Hubbard`、`Rust AND "quantum Monte Carlo"` 均 **0 结果**（标题/摘要级别）。Physics StackExchange/Reddit 未检索到专门讨论 Rust ED 的帖子；唯一相关博客是 two-pass Lanczos 的实现文章（见 C）。
- 按要求**未调研** `huangli712/nQIST`（本地 nQIST 项目）与 Feynman；它们仅出现在搜索结果元数据中。
- GitHub topic 页面（语言筛选 Rust）的事实：`exact-diagonalization` → **仅 1 个仓库**（antoinedelagrave/hubbard-model-ed）；`condensed-matter` → 1 个（phonon-lattice，非 ED）；`quantum-many-body` → **0 个**。这本身就说明 Rust ED 生态极为稀疏。

**一句话结论**：Rust 目前没有一个可替代 pyed/Pomerol 的、面向杂质模型 Green's 函数的研究级 ED 库；最接近“完整格点 ED 工具包”的是 `qmbed`（但 GitHub 仓库已 404、单线程、GF 实现未核实）；工程质量最高的参考实现是 `jburgy/hubbard`（Hubbard 专用、对称_sector + 无矩阵 Lanczos）；`qslib` 与 `quantum-magnetism` 系列属于早期参考实现。构建块层面 Rust 生态足够用（faer、krylov-rs、sprs、struqture、rayon/mpi、pyo3/maturin、sparse-ir），但 MPI 级分布式 ED、LOBPCG、continued-fraction GF 等在 Rust 中**都是空白**。

---

## A. Rust 语言 ED 工具（按成熟度/相关度排序）

### A1. `qmbed` / QMBED — 功能最完整的 Rust 原生 ED 工具包（🟡 仓库已不可达）

- URL：https://crates.io/crates/qmbed ｜ https://docs.rs/qmbed/latest/qmbed/ ｜ https://pypi.org/project/qmbed/ ｜ https://github.com/matrixlab-research/QBED（**调研时 404**）｜ 源码包 https://static.crates.io/crates/qmbed/qmbed-0.2.0.crate
- 作者/许可：PyPI owner "mrbug228"（"Matrix Lab"）；MIT。crates.io 0.2.0（2026-07-27，20 次下载，1 star）；PyPI 0.2.0（2026-07-27，提供 CPython 3.10–3.14 的 Linux/macOS/Windows wheel）。GitHub 搜索索引显示创建于 2026-07-22、最后推送 2026-07-27，但仓库与项目文档站（matrixlab-research.github.io/QBED）现已 404。**无论文、无署名机构**。
- 范围：spin-1/2、玻色子、无自旋/有自旋费米子、光子、张量积与用户自定义基；格点为主，未见专门的杂质模型/浴离散化 API。
- 基编码：小系统用 `u128`；大系统用定宽 `WideState<WORDS>`（U256/U1024/U4096/U16384）；另有 `BigUint`（`num_bigint`）用于超出路径。`BinaryState` trait 只暴露一个 `bit(index)` 查询，使子系统/纠缠收缩算法与存储表示无关：

```rust
// docs.rs/qmbed/latest/src/qmbed/basis/mod.rs.html （行 26-29）
pub trait BinaryState: Copy + Eq + Hash {
    fn bit(&self, index: usize) -> Result<bool>;
}
```
- 对称性：`LatticeSymmetryMap`（平移/晶格对称）、`ClosureSymmetryMap`（用户闭包）、`ExchangeStatistics`、`SymmetryReducer`/`MatrixSymmetryReducer` 生成 `GeneralBasis<Parent>`（README 示例 `SpinBasis1D::builder(12).up(6).momentum(0)`）。约化约定集中在 `ReductionImage{representative, phase, orbit_size}`，系数为 `phase/sqrt(orbit_size)`（basis/mod.rs 行 50-99）。源码关键词统计：momentum 64、parity 29、U256/U1024/U4096/U16384 各 38；**spin_inversion/particle_hole 关键词为 0**（自旋翻转/粒子-空穴对称未在源码中以这些名字出现，不能断言支持）。
- 算符与存储：`LocalOperator{Identity,Number,Z,Raising,Lowering,X,Y,Custom}` → `OpProduct`（支持多 split 的张量积）→ `OperatorSpec`+`Coupling` → `OperatorBuilder::build(MatrixFormat::{Dense,Csc,Csr,Dia,matrix-free})`；`LinearOperator` trait 为"窄腰"，矩形算符可连接不同粒子/对称 sector。
- 本征求解：**自研 restarted Lanczos**（`eigsh`/`EigshOptions`/`EigshWorkspace`、`lanczos_iter/full/ritz`，带 DGKS 选择性重正交、残差证据），`eigh` 与移位 CSC 分解走 **faer 0.24.4**（`ShiftedLinearSolver`，shift-invert），小维度自动切到稠密（交叉阈值 128/256）。关键词：lanczos 128、krylov 125、davidson 0、arnoldi 0、lobpcg 0。**无 rayon/sprs/MPI**（关键词均为 0），README 明言"built-in runtime is single-rank CPU"。
- 观测量/动力学：FTLM/LTLM（`ftlm_static_iteration` 等）、Krylov 时间演化（`evolve*`、`expm_multiply`）、Floquet、谱/动力学响应、纠缠熵、Lindblad 生成器、参数扫描复用 plan。README 宣称 "spectral and dynamical response"，但源码中 **continued_fraction/lehmann 关键词为 0** → 杂质模型意义上的 Green's 函数（Lehmann 表示）**未核实**。
- 成熟度评估：功能面很广、约 2.3 万行 src + 18 个集成测试文件，但 1 star、20 次下载、无外部引用、GitHub 已消失 → **高 bus factor 风险，不建议作为依赖**；值得借鉴的是设计（见建议）。

### A2. `qslib-quantum`（lere01/qslib）— “约定优先”的多用途量子模拟库，exact 子 crate 面向小系统（✅）

- URL：https://github.com/lere01/qslib ｜ https://crates.io/crates/qslib-quantum ｜ https://docs.rs/qslib-quantum-exact ｜ 文档 https://lere01.github.io/qslib/ ｜ 克隆 HEAD `588c034ff1563cc67ea965e3350fab3e3a4bc80d`（2026-07-27）
- 许可/活跃度：Apache-2.0；crates.io 0.2.1（2026-07-28），core 416 次下载；0 star；创建 2026-07-19。
- 范围：Cargo workspace 拆为 `qslib-quantum-{core,exact,variational,sse,io,cli}` + PyO3 包；README 自述"convention-first stage"，并有 `docs/conventions.md` 固化科学约定（例：位含义 `σ^a|b⟩=(1-2b)|b⟩`，位打包小端 `m=Σ b_i 2^i`，site 0 为最低位）。
- 基编码/哈密顿量：`qslib-core` 提供 `PackedState`/`BasisState`/`BasisBit`、`PauliString`/`Hamiltonian`、`symmetry.rs`（晶格群、site 置换、自旋反转、投影）。
- 本征求解：`qslib-exact`（单文件 crate，`#![forbid(unsafe_code)]`）：稠密用**确定性 real-Jacobi 参考求解器**，稀疏 CSR 用**全重正交 Lanczos**，只求最低本征对并报告残差；显式 `ExactBasis{states: Vec<BasisState>, lookup: HashMap<Vec<u64>, usize>}`（lib.rs 行 110-115）。文档头明确"deliberately small-system oriented"：
  https://github.com/lere01/qslib/blob/588c034ff1563cc67ea965e3350fab3e3a4bc80d/crates/qslib-exact/src/lib.rs#L1-L8
- 观测量：期望值、Pauli 关联、结构因子、二分熵、热力学量（`β²Var(H)` 热容）、谱演化 `exp(-iHt)`。**无 Green's 函数**。
- 成熟度：早期/参考实现级。设计上“约定文档 + 语言无关 conformance fixtures（含基序、系数、矩阵布局、校验和）”这一做法值得 RustED 借鉴。

### A3. `jburgy/hubbard` — 工程质量最高的无矩阵对称-sector Lanczos ED（Hubbard 专用，✅）

- URL：https://github.com/jburgy/hubbard ｜ HEAD `a9e847aa3887ccbc0976d1cb1bc624eef0243cdb`（2026-09-27）｜ Apache-2.0 ｜ 创建 2019-06-08 ｜ 0 star ｜ 1356 行 Rust，仅依赖 `clap` + `rayon`（测试用 nalgebra）。
- 范围：倾斜正方格（边长为两平方和 `u²+v²`，≤32 格点）上的 Hubbard 模型基态，CLI；无 Green's 函数。
- 基编码与 ranking：按 `N↑`/`N↓` 固定，位掩码 `u32`；用**组合数系统 ranking，拆成低/高两张查找表**（Lin, PRB 42, 6561）：
  https://github.com/jburgy/hubbard/blob/a9e847aa3887ccbc0976d1cb1bc624eef0243cdb/src/combinations.rs#L1-L10
- 对称性：平移群 × 点群 D₄（`lattice.rs` 构造 8 个元素及旋转/反射宇称），sector 由晶格动量（Γ 或 M）与一维 irrep（A1/A2/B1/B2）选择；README 示例 16 格点 sector 含 1,297,076 个态、128 个对称操作、两向量仅 19.8 MiB。费米子符号在对称操作下通过置换逆序数计算（`permute` 返回是否变号，basis.rs 行 9-19）， hopping 符号由 `between(i,j)` 掩码的 popcount 决定。
- 本征求解：标准单向量 Lanczos（rayon 并行生成每行 `y ← Hx − βy`，**H 从不存储**）；三对角问题用 **Sturm 序列二分 + 逆迭代**（tridiagonal.rs 行 18-35），残差 `‖Hψ−Eψ‖ = |β_last · ritz_last|` 无需构造 Ritz 向量（lanczos.rs 行 19-22）；确定性 splitmix64 起始向量保证两遍一致。测试 `tests/spectrum.rs` 234 行。
- 成熟度：个人项目，但设计紧凑、物理正确性细节（符号、稳定子、轨道代表）处理认真；**是 RustED 自研“平移+点群对称 + 无矩阵 Lanczos”模块的最佳参考**。

### A4. `key262yek/exact_diagonalization` — XXZ/Heisenberg 链 ED 库（玩具/学术，✅）

- URL：https://github.com/key262yek/exact_diagonalization ｜ HEAD `fbe0fcae9b0934bf779bbeb44efab18b82eb0d0d`（2022-08-02）｜ **无 LICENSE、无 README** ｜ 创建 2021-02-05 ｜ 0 star ｜ 49 个 .rs 文件（含大量 example）。
- 范围：1D XXZ（最近邻/次近邻）基态、quench、功统计、叠加态演化；仅自旋。
- 基编码：`usize` 位串；`states/bit_fns.rs` 实现 `is_rep`（平移代表元）、`cyclic_move`、`period`、`sum_bit`（逐位计数而非 `count_ones`）：https://github.com/key262yek/exact_diagonalization/blob/fbe0fcae9b0934bf779bbeb44efab18b82eb0d0d/src/states/bit_fns.rs#L79-L86 ；依赖 `bitvec 0.22`、`fnv`。
- 对称性：`bases/momentum.rs`（动量 sector）与 `bases/number.rs`（Sz 守恒）；`states/symmetry.rs`。
- 本征求解：**稠密** `ndarray-linalg 0.14`（OpenBLAS）。
- 成熟度：学习/研究脚本级，2022 年后无更新；可参考其动量基 API 命名，不建议依赖。

### A5. `antoinedelagrave/hubbard-model-ed` — 1D Hubbard 稠密 ED（玩具，✅）

- URL：https://github.com/antoinedelagrave/hubbard-model-ed ｜ HEAD `eb9472c45a70b736d5a8f373727998016e8eb2dd`（2024-06-05）｜ MIT ｜ 3 star ｜ 创建 2023-06-01 ｜ GitHub 上**唯一**同时打了 `exact-diagonalization`+Rust topic 的仓库。
- 范围：1D Hubbard 链（最近邻 hopping，PBC），仅输出本征值到 CSV。
- 基编码：整数 i32，布局 `|n₁↑…n_L↑ ; n₁↓…n_L↓>`，手写产生/湮灭算符与符号（fock_space.rs 行 1-15：https://github.com/antoinedelagrave/hubbard-model-ed/blob/eb9472c45a70b736d5a8f373727998016e8eb2dd/src/fock_space.rs#L1-L15 ）。
- 本征求解：按连通块调用 LAPACK `sspevd`（稠密 packed，f32），无对称性约化；rayon 并行在 TODO 中未完成。
- 成熟度：教学级。

### A6. `quantum-magnetism` / `cluster-green` / `cluster-embedding` / `keldysh-green`（MonumentalSystems/commutator-rs）— 极小“参考实现”crate 族（✅ 源码包）

- URL：https://github.com/MonumentalSystems/commutator-rs（HEAD `bff4212c1d2131fd89cb945710fa0d11a64b9398`，2026-10-10）｜ https://crates.io/crates/quantum-magnetism ｜ https://docs.rs/quantum-magnetism ｜ https://crates.io/crates/cluster-green ｜ https://crates.io/crates/cluster-embedding ｜ https://crates.io/crates/keldysh-green
- 许可/活跃度：MIT；均 0.1.0（2026-10-10/11），每 crate 10–70 次下载；1 star；与大量 Clifford 代数/实验管理 crate 同仓。
- `quantum-magnetism`（约 1.0k 行，无外部依赖）：有限受挫 spin-1/2 磁体的**无矩阵计算基哈密顿量 + 确定性 Lanczos 基态**（`SpinModel`/`SpinModelBuilder`、`Bond`、`LanczosConfig`、`GroundState` 含残差），观察量仅自旋分量/关联。
- `cluster-green`：CPT 用一粒子 cluster Green 函数的小矩阵基础（935 行）；`cluster-embedding`（1.7k 行）：VCA/DMFT 嵌入框架，`ImpuritySolver`/`ReferenceSolver` 由外部注入（docs.rs 明确“不是 ED 包”）；`keldysh-green`：实时非平衡 GF 的稠密参考算法（约定 `G^< = i⟨c†c⟩`）。
- 成熟度：早期“checked reference”层。对 RustED 的价值：DMFT/CPT 一侧的**接口形状**（注入式 `ImpuritySolver` trait）可作为 RustED 对外 impurity-solver API 的参考。

### A7. `emil-aagaard/quantum-spin-chains` — 任意 S 自旋链 ED（学术，✅）

- URL：https://github.com/emil-aagaard/quantum-spin-chains ｜ HEAD `4f7a28624ec2c730ea9df0c046efd9e9a45c7565`（2024-08-13）｜ **无 LICENSE** ｜ 0 star ｜ 806 行。
- 范围：一般 S 的有限自旋链（S=1 AFH、AKLT 示例），硕士论文产物。
- 基编码/对称性：只在“实系数 + Sz 本征 + 时间反演不变 + 反射不变 + 平移不变”的子空间中工作（`symmetries.rs`/`basis.rs`）；本征求解用**幂迭代**（只求基态）。
- 成熟度：学术练习级；亮点是显式利用时间反演/反射对称缩小空间的思路。

### A8. `spintronics`（cool-japan）中的 ED 模块 — Heisenberg 基准求解器（✅）

- URL：https://github.com/cool-japan/spintronics ｜ https://crates.io/crates/spintronics ｜ 模块文档 https://docs.rs/spintronics/latest/spintronics/frustrated/rvb/exact/index.html ｜ HEAD `02ae43eec3c065aea425fc0926dde8b509dd2f4b`（2026-07-07）｜ Apache-2.0 ｜ 32 star ｜ crate 0.3.2（2026-07-06）。
- 本体是自旋电子学/磁动力学库（2012 测试、330 个 .rs 文件，sciRS2 生态）；ED 仅作为 RVB 变分基态的校验基准存在：`ExactDiagonalization::ground_state_sz0` 在 Sz=0 sector 用**无矩阵 Lanczos + 全重正交**（N ≤ 16，4×4 开放正方格 C(16,8)=12870 维），基为 `u64` 掩码（bit i=0 为 up），`HashMap<u64,usize>` 反查，Sz=0 基通过 `count_ones()==n/2` 枚举；另有 `dense_ground_state`（N≤6）。另有 `examples/pimc_heisenberg_chain.rs`（PIMC）。
- 成熟度：ED 部分为内部基准，非通用 API。

### A9. `jyjeanne/quantaRS` — “QuTiP/ITensor 的 Rust 替代”愿景项目，Hubbard 仍是 stub（✅）

- URL：https://github.com/jyjeanne/quantaRS ｜ HEAD `4fb26400b92460725862232d06f746e6db0ccc68`（2026-06-13，单次提交）｜ README 声称 MIT OR Apache-2.0，但 GitHub **未检测到 LICENSE 文件** ｜ 1 star。
- 内容：`quantars-core`（稠密 `Operator`/`Ket`，`Hamiltonian` 构造时校验 Hermiticity）、`quantars-linalg`（含 `lanczos.rs`、dense/sparse 后端、SVD）、`quantars-manybody`（Ising/Heisenberg 模型 + DMRG/TEBD/TDVP）、开放系统（Lindblad、MCWF）、wgpu GPU、TCP 分布式、PyO3。
- 注意：`models/hubbard.rs` 明确写着 "Stub implementations ... Full implementations are planned for v0.5"（https://github.com/jyjeanne/quantaRS/blob/4fb26400b92460725862232d06f746e6db0ccc68/crates/quantars-manybody/src/models/hubbard.rs#L1-L3 ）。
- 成熟度：早期骨架；"每个算法都对照 ED 验证”的测试哲学值得借鉴。

### A10. `phyz-quantum`（ecto/phyz）— 格点规范理论的 ED 规模模拟（🟡 README 核实）

- URL：https://github.com/ecto/phyz ｜ https://crates.io/crates/phyz（0.4.1，2026-11-07，MIT）｜ 子 crate README https://github.com/ecto/phyz/blob/main/crates/phyz-quantum/README.md
- 内容：单纯复形上的 Kogut–Susskind 哈密顿量（SU(2) 量子链接/超立方/三角环面），模块 `hilbert`/`qubit_map`（Hilbert 空间与量子比特编码）、`gauss_law`（物理 sector 约束）、`lanczos`/`diag`（稀疏/稠密谱）、`observables`、`stabilizer`、全息纠缠诊断；自述 "research-grade, API expected to move"。
- 与 RustED 的关系：不是凝聚态格点模型，但其“Gauss 定律 sector 投影 + 无矩阵 Lanczos”与 ED 中的对称 sector 处理同构，可作横向参考（未克隆核查代码）。

### A11. 其他与 ED 擦边的 Rust 项目（简述）

- `JunkaiWang-TheoPhy/quantum-harness-129-workbench-rust`（AGPL-3.0，2026-07）：量子化学 FCI/Davidson/CC(n) 工作台（非格点模型），详见 C。
- `Ryo-wtnb11/symtn-apps/golden-chain/src/ed.rs`：Fibonacci 任意子链的融合路径基 ED oracle，用于校验 DMRG（MIT OR Apache-2.0）。
- `lukefleed/two-pass-lanczos`：矩阵函数 f(H)x 的两遍 Lanczos（见 B/C）。
- **未发现**：Rust 的 Kondo/Anderson 杂质 ED、Bose–Hubbard 专用 ED、TPQ、Kω 风格移位 Krylov 谱（GitHub `Kondo language:Rust` 的 13 个结果全是磁盘清理工具 `kondo`）。

---

## B. 可复用 Rust 构建块（全部经 crates.io API 核实；“状态”基于 `updated_at`）

### B1. 稀疏本征求解 / 稠密线性代数后端

| crate | 版本 | 状态 | 对 ED 的适用性 | 备注 |
|---|---|---|---|---|
| [krylov](https://crates.io/crates/krylov) | 0.4.0 | 活跃（2026-11-21；2026-10 新建） | **高**：无矩阵 Lanczos/块 Lanczos/Arnoldi、带预条件块的 Davidson、`exponentiate`(expm·v)、linsolve、SVD | KrylovKit.jl 风格；CGS2 正交；调用方持有 workspace；小稠密问题用 `colmat`，无需 BLAS/LAPACK；MSRV 1.96；275 次下载 |
| [eigenvalues](https://crates.io/crates/eigenvalues) | 0.4.0 | 停滞（2021） | 中：Davidson（DPR/GJD）+ MRR 对称求解，`DavidsonEngine` trait 可接无矩阵 | 911 行；ndarray + ndarray-linalg |
| [lanczos](https://crates.io/crates/lanczos) | 0.2.0 | 安静（2024-08） | 低：nalgebra 稠密/稀疏 `eigsh` | 390 行，MIT/Apache |
| [arpack](https://crates.io/crates/arpack) | 0.0.3 | 早期（2026-06） | 中：ARPACK-NG 安全封装（对称/Arnoldi，f32/f64/c32 测试） | 仅 64 位指针；需系统 ARPACK-NG ≥3.8（pkg-config）；https://github.com/ultimatile/arpack-rs |
| [arpack-ng](https://crates.io/crates/arpack-ng) | 0.2.2 | 停滞（2023-08），1.05 万下载 | 中：直接绑定 `arpack-ng-sys` | crates.io 未列仓库 |
| [sprs](https://crates.io/crates/sprs) | 0.11.6 | 活跃（2026-10） | 高（存储/互操作）：CSR/CSC/COO、并行 matvec | **无本征求解器** |
| [nalgebra-sparse](https://crates.io/crates/nalgebra-sparse) | 0.12.0 | 活跃（2026-05） | 中：sprs 之外的替代存储 | 无本征求解器 |
| [faer](https://crates.io/crates/faer) | 0.24.4 | 活跃（2026-06），637 万下载 | **高**：纯 Rust 稠密 Hermitian 本征/分解；稀疏分解（qmbed 用其做移位 CSC 分解） | 无 BLAS 依赖；推荐作默认稠密后端 |
| [colmat](https://crates.io/crates/colmat) | 0.34.0 | 活跃（2026-11，tensor4all 的 faer 分支） | 中高：稠密+稀疏 linalg，**调用方持有线程池**（MPI 友好） | 被 krylov 0.4 依赖 |
| [faier](https://crates.io/crates/faier) | 0.25.2 | 分支（2026-10，"AI-assisted fixes"） | 低 | 不建议作为科学基线 |
| [ndarray-linalg](https://crates.io/crates/ndarray-linalg) | 0.18.1 | 维护中（2026-01） | 高：LAPACK 稠密（heev/syev 等） | 需 LAPACK 后端 |
| [lapack](https://crates.io/crates/lapack) / [lapack-src](https://crates.io/crates/lapack-src) / [lapack-sys](https://crates.io/crates/lapack-sys) | 0.20.0 / 0.13.0 / 0.15.0 | 维护中（2025） | 中：原生 LAPACK 封装与后端选择 | 配合 netlib/openblas/MKL |
| [openblas-src](https://crates.io/crates/openblas-src) / [netlib-src](https://crates.io/crates/netlib-src) / [intel-mkl-src](https://crates.io/crates/intel-mkl-src) | 0.10.16 / 0.9.0 / 0.8.1 | 活跃 / 维护中 / **停滞（2022-09）** | 后端 | MKL crate 老但仍 128 万下载 |
| [nalgebra](https://crates.io/crates/nalgebra) / [nalgebra-lapack](https://crates.io/crates/nalgebra-lapack) | 0.35.0 / 0.28.0 | 活跃（2026-05） | 中：通用稠密、LAPACK 分解 | — |
| [matrixmultiply](https://crates.io/crates/matrixmultiply) / [gemm](https://crates.io/crates/gemm) | 0.3.11 / 0.19.0 | 活跃 | 中：gemm 内核 | — |
| [sleef](https://crates.io/crates/sleef) | 0.3.3 | 活跃 | 低：SIMD 数学函数，**非本征求解器** | — |
| [scirs2-linalg](https://crates.io/crates/scirs2-linalg) / [oxiblas](https://crates.io/crates/oxiblas) / [oxiblas-sparse](https://crates.io/crates/oxiblas-sparse) / [scirs2-sparse](https://crates.io/crates/scirs2-sparse) | 0.6.5 / 0.2.4 | 活跃（2026） | 未评估：纯 Rust BLAS/LAPACK 生态（cool-japan） | 本征能力未核实 |
| [ruttice](https://crates.io/crates/ruttice) | 0.10.1 | 活跃（2026-11） | 低/横向：格点 QCD 工具箱，含“任意向量(主机/设备)上的 Krylov 本征/奇异值” | 23 次下载；未评估 |
| [superlu](https://crates.io/crates/superlu) | 0.3.2 | **废弃（2017）** | 低 | — |

**不存在（已核实 NOTFOUND，建议从清单删除）**：`lobpcg`、`rust-lapack`、`scalapack`、`elemental`、`suitesparse`、`umsolver`、`mumps`/`umfpack`/`cholmod`、`petsc`/`slepc`/`hypre` crate。**存在但与物理无关**：`eigen`（0.1.0 "app"）、`armadillo`（加密库）、`magma`（分组密码）。

### B2. 位基 / 状态向量操作

| crate | 版本 | 状态 | 适用性 | 备注 |
|---|---|---|---|---|
| [bitbasis](https://crates.io/crates/bitbasis) | 0.1.0 | 新（2026-06），395 次下载 | 中：量子比特位串操作 | **来自 GiggleLiu/yao-rs（BitBasis.jl 的 Rust 移植），并非 QuTiP**；540 行 |
| [bitvec](https://crates.io/crates/bitvec) | 1.1.1 | 活跃 | 低：通用位切片，热循环中慢于裸整数 | key262yek 使用 0.22 |
| [fixedbitset](https://crates.io/crates/fixedbitset) / [bit-set](https://crates.io/crates/bit-set) | 0.5.9 / 0.11.1 | 活跃 | 中：集合/访问标记 | — |
| `intrinsics` | 0.1.0 | — | 无关（likely/unlikely 提示） | **删除**；popcount/parity/前导零直接用 `u64::count_ones/leading_zeros/trailing_zeros`（jburgy、spintronics 均如此） |
| `bittest` | — | NOTFOUND | — | 删除 |

### B3. 稀疏排序 / 图分割

| crate | 版本 | 状态 | 适用性 | 备注 |
|---|---|---|---|---|
| [metis](https://crates.io/crates/metis) | 0.2.2 | 维护中（2024-10，LIHPC） | 中：METIS 封装（含填充降序排列） | https://github.com/LIHPC-Computational-Geometry/metis-rs |
| [scotch](https://crates.io/crates/scotch) | 0.2.1 | 安静（2023-06，LIHPC） | 中：SCOTCH 封装 | https://github.com/LIHPC-Computational-Geometry/scotch-rs |
| `amg` / `klu` | 0.1.0 / 0.0.0 | — | **无关**（Codex 会话工具 / 归档格式） | 删除 |

### B4. 并行与 GPU

| crate | 版本 | 状态 | 适用性 | 备注 |
|---|---|---|---|---|
| [rayon](https://crates.io/crates/rayon) | 1.12.0 | 活跃 | **高**：节点内并行 | 全局线程池在 MPI 多进程下需显式配置 |
| [threadteam](https://crates.io/crates/threadteam) | 0.6.1 | 活跃（2026-11，tensor4all） | 中高：OpenMP 风格线程团队 + 绑核 + libgomp 互操作 | MPI+threads 混合并行的替代方案 |
| [mpi](https://crates.io/crates/mpi)（rsmpi 项目） | 0.8.2 | 活跃（2026-07） | **高**：分布式 ED | crate 名是 `mpi`，`rsmpi` 不是 crate |
| [openmp-sys](https://crates.io/crates/openmp-sys) | 1.3.0 | 维护中（2025-10） | 低：链接 libgomp | `openmp` crate 不存在 |
| [cudarc](https://crates.io/crates/cudarc) | 0.19.10 | 活跃（2026-09），1311 万下载 | 高（若做 GPU） | CUDA 绑定首选 |
| [cust](https://crates.io/crates/cust) | 0.3.2 | **停滞（2022-02）** | 低 | Rust-GPU/Rust-CUDA（`rust-cuda` 不是 crate 名） |
| [wgpu](https://crates.io/crates/wgpu) | 30.0.2 | 活跃 | 中：跨平台 GPU 计算（quantaRS/caroli 使用） | — |
| [opencl3](https://crates.io/crates/opencl3) | 0.12.4 | 活跃 | 中 | — |
| [metal](https://crates.io/crates/metal) | 0.33.0 | 维护中（2025-12） | 低（Apple） | — |
| [ash](https://crates.io/crates/ash) / [vulkano](https://crates.io/crates/vulkano) | 0.38.0 / 0.35.2 | 2024-04 / 2025-08 | 中：Vulkan 计算（ketrs 用 Vulkan 做 GPU 态矢量） | — |
| `nccl` | — | 无关（配置文件库） | 删除 | — |

### B5. 序列化 / IO

| crate | 版本 | 状态 | 备注 |
|---|---|---|---|
| [serde](https://crates.io/crates/serde) / [serde_json](https://crates.io/crates/serde_json) / [ron](https://crates.io/crates/ron) / [bincode](https://crates.io/crates/bincode) / [postcard](https://crates.io/crates/postcard) | 1.0.229 / 1.0.154 / 0.12.3 / 3.0.0 / 2.0.0-rc.2 | 活跃 | 标准方案；bincode 3 与 postcard 2 均为新大版本 |
| [hdf5](https://crates.io/crates/hdf5) | 0.8.1 | **停滞（2021-11，aldanor）** | libhdf5 绑定，仍 205 万下载 |
| [hdf5-rust](https://crates.io/crates/hdf5-rust) | 2.0.0 | 新（2026-10-14，jscarr64） | 纯 Rust HDF5 读写、无 libhdf5；2143 次下载，需验证兼容/性能 |
| [netcdf](https://crates.io/crates/netcdf) | 0.12.1 | 维护中（2026-07，georust） | — |
| [ndarray-npy](https://crates.io/crates/ndarray-npy) | 0.11.0 | 活跃 | 与 NumPy 交换 |
| [arrow](https://crates.io/crates/arrow) / [parquet](https://crates.io/crates/parquet) | 60.2.0 | 活跃 | 列式结果存储（qslib-io 用 parquet） |
| [serde_yaml_ng](https://crates.io/crates/serde_yaml_ng) | 0.10.0 | 维护中 | YAML 输入 |

### B6. 外部语言绑定

| crate | 版本 | 状态 | 备注 |
|---|---|---|---|
| [pyo3](https://crates.io/crates/pyo3) / [maturin](https://crates.io/crates/maturin) | 0.30.1 / 1.16.0 | 活跃 | Python 绑定事实标准 |
| [cbindgen](https://crates.io/crates/cbindgen) / [safer-ffi](https://crates.io/crates/safer-ffi) | 0.29.4 / 0.2.0-rc1 | 活跃 | C ABI（qmbed 走 `qmbed-capi` C 边界供 Python/Julia 复用） |
| [uniffi](https://crates.io/crates/uniffi) / [cxx](https://crates.io/crates/cxx) | 0.33.0 / 1.0.205 | 活跃 | 多语言 / C++ 互操作 |
| [jlrs](https://crates.io/crates/jlrs) | 0.24.0 | 活跃 | Julia 绑定 |
| [rustler](https://crates.io/crates/rustler) | 0.39.0 | 活跃 | Erlang NIF，相关性低 |
| [jni](https://crates.io/crates/jni) | 0.22.4 | 活跃 | JVM |

### B7. 算符表达式 / 符号表示

| crate | 版本 | 状态 | 适用性 | 备注 |
|---|---|---|---|---|
| [struqture](https://crates.io/crates/struqture)（+ [struqture-py](https://crates.io/crates/struqture-py) 2.6.0、[qoqo_calculator](https://crates.io/crates/qoqo_calculator) 1.9.1） | 2.6.0 | 活跃（HQS，2026-10） | **高**：二次量子化算符表示（`FermionProduct`/`BosonProduct`/`SpinOperator`/`MixedOperator`），正规序自动带宇称符号，Jordan–Wigner/parity 变换，serde 序列化 | Apache-2.0；约 2.6 万行 |
| [comquats](https://crates.io/crates/comquats) | 0.8.0 | 活跃（2026，UIUC，GitLab） | 中高：可组合惰性算符代数，含 `Fock<N>` 阶梯算符 `Raise`/`Lower`/`LadderProd`，faer 后端 | 5.1 万行；https://gitlab.com/ybtweezer/comquats |
| [rug](https://crates.io/crates/rug) | 1.30.0 | 活跃 | 中：GMP/MPFR 高精度/精确有理数（对称特征标、精确系数） | — |
| [num-rational](https://crates.io/crates/num-rational) | 0.4.2 | 维护中 | 中：纯 Rust 有理数 | — |
| [nom](https://crates.io/crates/nom) | 8.0.0 | 活跃（2025-01） | 中：输入文件/算符字符串解析 | — |
| [meval](https://crates.io/crates/meval) | 0.2.0 | **停滞（2018）** | 低 | — |
| `symbolic` | 14.0.0-alpha.5 | 活跃 | **无关**（Sentry 栈符号化） | 删除 |
| [symengine](https://crates.io/crates/symengine) | 0.2.2 | 停滞（2020） | 低 | — |

### B8. 数值工具

| crate | 版本 | 状态 | 备注 |
|---|---|---|---|
| [num-complex](https://crates.io/crates/num-complex) / [num-traits](https://crates.io/crates/num-traits) / [num-bigint](https://crates.io/crates/num-bigint) / [num-integer](https://crates.io/crates/num-integer) | 0.4.6 / 0.2.19 / 0.5.1 / 0.1.47 | 维护中 | 基础 |
| [ndarray](https://crates.io/crates/ndarray)（`rayon` feature）/ [ndarray-stats](https://crates.io/crates/ndarray-stats) / [ndarray-rand](https://crates.io/crates/ndarray-rand) | 0.17.2 / 0.7.0 / 0.16.0 | 活跃 | 并行迭代器 |
| [argmin](https://crates.io/crates/argmin) | 0.11.0 | 维护中 | 优化器（VMC/SR 场景） |
| [rand](https://crates.io/crates/rand) / [rand_xoshiro](https://crates.io/crates/rand_xoshiro) / [rand_chacha](https://crates.io/crates/rand_chacha) / [rand_pcg](https://crates.io/crates/rand_pcg) | 0.10.4 / 0.8.2 / 0.10.0 / 0.10.3 | 活跃 | 可复现 RNG（Lanczos 起始向量、TPQ） |
| [statrs](https://crates.io/crates/statrs) / [itertools](https://crates.io/crates/itertools) / [approx](https://crates.io/crates/approx) / [hashbrown](https://crates.io/crates/hashbrown) / [fnv](https://crates.io/crates/fnv) | 0.19.1 / 0.15.0 / 0.7.0 / 0.17.2 / 1.0.7 | 活跃 | `hashbrown` 适合状态→索引查找表 |
| [sparse-ir](https://crates.io/crates/sparse-ir)（+ [sparse-ir-capi](https://crates.io/crates/sparse-ir-capi) 0.16.0） | 0.16.0 | 活跃（2026-11，SpM-lab） | **与 ED 高度相关**：IR/DLR 基、稀疏采样、ESPRIT/MiniPole 极点重建，用于 G(τ)/G(iω) 表示与解析延拓；https://github.com/SpM-lab/sparse-ir-rs |
| [quadprec](https://crates.io/crates/quadprec) | 0.2.1 | 新（2026-03） | 双双精度模拟 f128，病态线性代数 |
| `ganja` | — | NOTFOUND | 删除 |

---

## C. 值得研读的相邻 Rust 多体代码（基编码 / 哈密顿量作用方式）

- **`qmc`（Renmusxd/QMC_SSE，🟡）** — https://crates.io/crates/qmc ｜ https://docs.rs/qmc ｜ GPL-3.0-only，3.0.0-rc4（2026-01-07），6.4 万下载；SSE QMC（横场 Ising 与任意相互作用、并行回火、自相关）。仓库 `https://github.com/Renmusxd/QMC_SSE` 调研时无法匿名 clone。算符序列表示，无 Fock 基。
- **`qmc-rs`/`scamper`（UynajGI，✅）** — https://github.com/UynajGI/scamper（HEAD `0ab470da4743e7e090dbe4e841d1bba73ff822ff`，2026-11-26）；Carlo.jl 的 Rust 移植，crates `scamper`/`qmc-rs` 0.1.0-dev2（2026-09-02），含 MPI 后端、检查点、`VALIDATION.md`；连续时间格点 QMC + 自旋-玻色杂质求解（`QMC.rs/src/impurity/spin_boson/{wormhole,occupation,cluster}`，retarded bonds）。非费米型 Kondo/Anderson。
- **`ymd-physics/SSE-QMC-Heisenberg-Chain`（✅）** — https://github.com/ymd-physics/SSE-QMC-Heisenberg-Chain ｜ MIT，2025-05；Sandvik `ssebasic` 的 Rust+Python 复现（9 个 .rs）。学习 SSE 算符表的好样本。
- **`rh996/RustAFQMC`（✅）** — https://github.com/rh996/RustAFQMC ｜ 无许可证，2026-03，0 star，自述“agentic 自动研究生成、实验性”；faer + rayon；`alm-hamiltonian` 含 Hubbard/t-V/Kondo/LRC/z2-matter，均以单粒子传播子 `op_v/op_t` 表示（hubbard.rs 行 6-20），无多体基。
- **`Duumbo/impurity`（✅）** — https://github.com/Duumbo/impurity ｜ MIT，2023–2025；**不是 ED**，是 Hubbard 杂质的 Pfaffian 变分 Monte Carlo（Gutzwiller/Jastrow/Pfaffian、DVMC、`fock_state.rs`、`green.rs`、依赖 `pfapack`/`lapack`/MKL）。
- **`AtelierArith/mvmc-rs`（✅）** — https://github.com/AtelierArith/mvmc-rs ｜ GPL-3.0，484 个 .rs（2026-12-01）；Julia-mVMC 的 Rust 移植，含 `pfapack`、`sfmt19937`、`mvmc-greenr2k`；`docs/PORTING_PLAN.md` 记录其**位宇称（bit-parity）费米符号策略**，与 ED 的 JW 符号实现直接相关。
- **`JunkaiWang-TheoPhy/quantum-harness-129-workbench-rust`（✅）** — https://github.com/JunkaiWang-TheoPhy/quantum-harness-129-workbench-rust ｜ AGPL-3.0，2026-07；FCIDUMP→Determinant 基（alpha/beta 字符串、`apply_annihilation/apply_creation` 带符号）→ 无矩阵 sigma 构建 → **带磁盘向量存储与检查点的 Davidson**（davidson.rs 行 19-45：`DavidsonCheckpoint`、`DiskVectorStore`/`MemoryVectorStore`），子空间问题用 nalgebra `SymmetricEigen`；宣称 4.5 亿行列式 FCI。对“外存 Davidson/重启”设计有参考价值。
- **张量网络**：[tensor4all/tensor4all-rs](https://github.com/tensor4all/tensor4all-rs)（34★，MIT，QTT/TCI/TreeTN 含 DMRG/TDVP，C API 与 ITensors.jl 兼容 HDF5）与其运行时 [tensor4all/tenferro-rs](https://github.com/tensor4all/tenferro-rs)（87★，crates 0.12.0，2026-11-19；colmat/threadteam/strided 生态）；[ultimatile/ariadnetor](https://github.com/ultimatile/ariadnetor)（crates 0.0.8，MPS/MPO + `ariadnetor-algorithms` 的 Lanczos/DMRG 局部本征求解，可选 `arpack` 特性接 arpack-rs）；[hoomania/QuaTenNet](https://github.com/hoomania/QuaTenNet)（`qua_ten_net` 0.2.0，2025-06，ndarray 张量收缩）；`oxicuda-tn` 0.5.5（MPS/MPO/DMRG/TEBD/PEPS，CUDA）；[Ryo-wtnb11/symtn-rs](https://github.com/Ryo-wtnb11/symtn-rs) + [symtn-apps](https://github.com/Ryo-wtnb11/symtn-apps)（对称张量 DMRG + Fibonacci 链 ED oracle，Lanczos 走 `krylov` crate）；`jcmgray/cotengrust`（收缩序，AGPL）；`qc-tum/TNC`（分布式收缩）。
- **带 sector/位基态矢量的量子电路模拟器**：[Aethar01/ketrs](https://github.com/Aethar01/ketrs)（Apache-2.0，crates 0.2.3，2026-11-25）——`SectorBasis`/`SectorStatevector`/`RealSectorStatevector` **只存固定 Hamming 权重（粒子数/自旋/电荷）sector**，并与全态矢量交叉验证（`tests/sector.rs`）；另有 MPS/TEBD/TDVP/DMRG、Vulkan GPU、`EigenOptions`/`Eigenstate`。[cool-japan/quantrs](https://github.com/cool-japan/quantrs)（QuantRS2 v0.2.1，state-vector/MPS/stabilizer/GPU/MPI，crates `quantrs2-sim`）；[LordSaumya/quant-iron](https://github.com/LordSaumya/quant-iron)（crates 2.0.0，含 `models::heisenberg::heisenberg_1d`）；`wai-quantum` 0.12.0（https://docs.rs/wai-quantum ，量子化学 DMRG+FCI，仓库不在 GitHub，🟡）；`qsimulator`、`LogosQ`（XYZ-Heisenberg 电路 + TEBD）。未发现名为 `qsharp`/`qsharp-core`/`rqga` 的 crate（NOTFOUND），Microsoft Q# 模拟器未核实。
- **单粒子 Green's 函数 / 紧束缚**：[Arnwald/caroli](https://github.com/Arnwald/caroli)（crates `caroli-*` 0.1.0，2026-11-28：tight-binding、递归 GF、Keldysh `G^<`、KPM、Metal/CUDA Chebyshev）；[LiuyichenYanwushang/Rustb](https://github.com/LiuyichenYanwushang/Rustb)（`Rustb` 0.7.1，5.6 万下载；能带、Floquet-Sambe、面内外 Green's 函数；其 `hubbard` 模块是非共线 **Hartree-Fock** 平均场，非 ED）。
- **Rust DFT/量子化学代码**（均**不**构造 Hubbard/Heisenberg 多体哈密顿量）：[REST](https://doi.org/10.1063/1674-0068/cjcp2510156)（Rust 电子结构工具包，Rayon 并行，2025）、ARES（arXiv 2610.17854，平面波 DFT，22 crate）、[nmrtist/hartree](https://github.com/nmrtist/hartree)（`hartree` 0.2.3）、`ZengLLQ/orbital-forge`、`rustiq-chem-core`、`mopac_core`、`libcint` 0.6.2。
- **Pfaffian/Pauli 代数**：[lkdvos/paulistrings-rs](https://github.com/lkdvos/paulistrings-rs)（Apache-2.0，7★，2026-11-09；Pauli 串存为辛 bitvector，GF(2) 分桶跨线程/MPI/CUDA，Heisenberg 绘景算符演化）。
- **两遍 Lanczos**：[lukefleed/two-pass-lanczos](https://github.com/lukefleed/two-pass-lanczos)（23★，无许可证，2026-03；基于 faer，计算 f(H)v 只需 O(1) 个向量；配套博客 https://lukefleed.xyz/posts/cache-friendly-low-memory-lanczos ）——FTLM/时间演化中省内存的直接参考。
- **格点规范理论 ED**：`phyz-quantum`（见 A10）。
- 社区信号：[QuantumBFS/quantum.harness issue #129](https://github.com/QuantumBFS/quantum.harness/issues/129)（2026-07）公开征集"Rust 的 ED 工作台"，并写道 **"build this workbench in Rust, where nothing like it exists"**——佐证 Rust ED 参考实现的空缺。

---

## Recommendations for RustED

**不要把任何一个现有 Rust ED 项目作为依赖**：`qmbed` 功能最全但单线程、GitHub 已消失、Green's 函数实现不可核实；`qslib`、`quantum-magnetism` 处于参考实现阶段；`jburgy/hubbard` 是单一模型的 CLI。RustED 应自研核心，但有三处值得“借设计”：（1）`jburgy/hubbard` 的组合数两张表 ranking + 平移×点群 sector + Sturm/逆迭代三对角求解 + 无矩阵两向量 Lanczos（https://github.com/jburgy/hubbard/blob/a9e847aa3887ccbc0976d1cb1bc624eef0243cdb/src/combinations.rs#L1-L10 ）；（2）`qmbed` 的 `LinearOperator` 窄腰 + `ReductionImage{representative, phase, orbit_size}` 对称约化单一真源 + C ABI 供 Python/Julia 复用；（3）`qslib` 的“约定文档 + 语言无关 conformance fixtures”以及 `cluster-embedding` 的注入式 `ImpuritySolver` trait。此外 `quantum-harness-129` 的磁盘向量存储/检查点 Davidson 与 `two-pass-lanczos` 的低内存 f(H)v 可直接用于大 sector 的 FTLM。

**建议采用的基础依赖**：稠密/稀疏分解用 `faer`（纯 Rust、无 BLAS 依赖、含移位稀疏分解，可切换 `ndarray-linalg`+`lapack-src` 到 MKL/OpenBLAS）；无矩阵本征求解以自研 Lanczos（带 DGKS/全重正交与残差证据）为主，`krylov` 0.4 作对照/补充（块 Davidson、expm·v），`arpack` 0.0.3 作交叉验证而非生产依赖；`sprs` 仅用于 CSR 导出与互操作；算符表达式层可直接评估 `struqture` 2.6（成熟、带 JW/parity 变换与 serde）或自研精简 OpSum；Green's 函数输出接入 `sparse-ir` 0.16（IR/DLR、MiniPole）；并行用 `rayon` + `mpi`，在 MPI 多进程场景评估 `threadteam`；IO 用 `serde`/`bincode`/`ron` + `hdf5`（或验证新出的纯 Rust `hdf5-rust` 2.0）+ `ndarray-npy`；绑定用 `pyo3`+`maturin` 与 `cbindgen`/`safer-ffi`；数值基础 `num-complex`/`num-rational`/`hashbrown`/`rand_xoshiro`。

**Rust 生态目前无人填补、RustED 应明确纳入范围的空白**：（1）面向 Anderson/Kondo/多轨道杂质的 ED 杂质求解器——Lehmann/continued-fraction Green's 函数、Matsubara 与实频输出、自能与 DMFT 接口（现有 Rust 代码没有一个实现）；（2）MPI 分布式 ED（XDiag 式 Lin 表/子格编码、随机哈希分片）；（3）费米子 JW 弦哈密顿量的 rayon 并行无矩阵作用 + 固定粒子数 sector 枚举的通用实现（jburgy 仅 Hubbard）；（4）自旋翻转/粒子-空穴/SU(2) 破缺（SOC、非共线）sector 的系统化处理；（5）LOBPCG、移位 Krylov 谱（Kω 类）、TPQ；（6）与 QuSpin/HΦ/EDIpack 等的公开基准与验证套件（qmbed 自称有 QuSpin 兼容测试，但已无法核验）；（7）可靠维护的 SuiteSparse/METIS 级稀疏排序/分解绑定（Rust 中 `suitesparse`/`umfpack`/`cholmod` 均 NOTFOUND，`metis`/`scotch` 封装可用但更新慢）。

## 验证状态汇总

- ✅ 源码级核实（已下载/克隆）：qmbed 0.2.0 源码包、qslib、jburgy/hubbard、key262yek/exact_diagonalization、hubbard-model-ed、quantum-magnetism/cluster-green/keldysh-green/cluster-embedding 源码包、quantum-spin-chains、spintronics、quantaRS、symtn-apps、krylov-rs、arpack-rs、ariadnetor、RustAFQMC、quantum-harness-129、Duumbo/impurity、mvmc-rs、scamper、sparse-ir-rs、paulistrings-rs、SSE-QMC-Heisenberg-Chain、QuaTenNet、two-pass-lanczos、ketrs、quant-iron、struqture 2.6.0、comquats 0.8.0、lanczos、eigenvalues、bitbasis、qmc 源码包。
- 🟡 仅 registry/README 核实：phyz/phyz-quantum、qmbed 的 GitHub 活跃度、quantrs2、wai-quantum、caroli、Rustb、oxicuda-tn、tensor4all-rs/tenferro-rs、cotengrust、TNC、hartree、REST/ARES（论文）、Section B 中未下载源码的全部 crate（版本/日期来自 crates.io API）。
