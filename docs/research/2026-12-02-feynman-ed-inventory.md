<results>
<files>
- /home/yun/Working/devel/Feynman/src/ed/mod.rs - ED 模块入口（34 行），公共重导出清单
- /home/yun/Working/devel/Feynman/src/ed/basis.rs - 粒子数扇区基态编码与费米子符号（197 行）
- /home/yun/Working/devel/Feynman/src/ed/model.rs - SectorModel trait、扇区本征求解、扇区间湮灭算符矩阵（78 行）
- /home/yun/Working/devel/Feynman/src/ed/jacobi.rs - 手写循环 Jacobi 对称本征求解器（127 行）
- /home/yun/Working/devel/Feynman/src/ed/hubbard.rs - HubbardModel、ThermalState、RealTimeEvolution（547 行）
- /home/yun/Working/devel/Feynman/src/ed/kanamori.rs - KanamoriModel（452 行）
- /home/yun/Working/devel/Feynman/src/lib.rs - crate 根，`pub mod ed`（:15），`#![forbid(unsafe_code)]`（:11）
- /home/yun/Working/devel/Feynman/Cargo.toml - 唯一依赖 kadanoffbaym（仅 ED 单元测试使用）
- /home/yun/Working/devel/Feynman/tests/born2.rs - 2B 近似 vs ED（硬判据 + 误差表 p3）
- /home/yun/Working/devel/Feynman/tests/gw.rs - GW 近似 vs ED（同模式，误差表写 p5）
- /home/yun/Working/devel/Feynman/tests/tph.rs - TPH 近似 vs ED（同模式，ERROR_DIR 仍指向 p5）
- /home/yun/Working/devel/Feynman/tests/tpp.rs - TPP 近似 vs ED（同模式，ERROR_DIR 仍指向 p5）
- /home/yun/Working/devel/Feynman/tests/kanamori.rs - Kanamori 2B/HF vs ED（半满 μ 二分、误差曲线仅打印）
- /home/yun/Working/devel/Feynman/scripts/ed-vs-nqist/src/main.rs - Feynman ED 与 nQIST EdReference 的校准脚本（仅报告）
- /home/yun/Working/devel/Feynman/docs/theory/born2.md -  ED 参考的设计说明与 Lehmann 公式（:144-178）
- /home/yun/Working/devel/Feynman/docs/theory/kanamori.md -  相互作用定义、 ED 参考（:154-163）
- /home/yun/Working/devel/Feynman/docs/acceptance/p3-cases.md - ED 单元测试阈值表、nQIST 校准结果
- /home/yun/Working/devel/Feynman/docs/acceptance/p8-cases.md - Kanamori ED 单元测试阈值、E 用例定义
- /home/yun/Working/devel/Feynman/PLAN.md - :106, :173-177, :310, :313-314 ED 角色与验收策略
- /home/yun/Working/devel/Feynman/docs/acceptance/approximation-error/p3/ - 二聚体淬火/原子淬火/平衡 vs U 误差表
- /home/yun/Working/devel/Feynman/docs/acceptance/approximation-error/p5/ - GW 误差表
</files>

<answer>

# Feynman ED 模块功能清单（供 RustED 定义边界）

所有路径以 `/home/yun/Working/devel/Feynman/` 为根。凡未能亲自验证之处标注 **[unverified]**。

---

## 1. 位置与结构

ED 位于 `src/ed/`，是 crate `feynman` 的一个公共模块（`src/lib.rs:15` `pub mod ed;`）。整个 crate `#![forbid(unsafe_code)]`（`src/lib.rs:11`）。

| 文件 | 行数 | 内容 |
|---|---|---|
| `src/ed/mod.rs` | 34 | 模块文档 + 公共重导出 |
| `src/ed/basis.rs` | 197 | `Sector`（粒子数扇区）、`act`、JW 符号；单测 ：113-197 |
| `src/ed/model.rs` | 78 | `SectorEig`、`SectorModel` trait、`annihilation`/`rotate` |
| `src/ed/jacobi.rs` | 127 | `eigh_symmetric` 循环 Jacobi；单测 ：74-127 |
| `src/ed/hubbard.rs` | 547 | `HubbardModel`、`ThermalState`、`RealTimeEvolution`；单测 ：431-547 |
| `src/ed/kanamori.rs` | 452 | `KanamoriModel`；单测 ：275-452 |
| **合计** | **1435** | 其中约 434 行为单元测试，约 1000 行为实现 |

模块树（`src/ed/mod.rs:20-24`）：`mod basis; mod hubbard; mod jacobi; mod kanamori; mod model;` 全部私有，仅通过 `pub use` 暴露（见 。

模块级设计声明（`src/ed/mod.rs:8-18`）：「a spin Hubbard cluster of at most four sites (`hubbard`) and a cluster with the Kanamori interaction of at most eight spin-orbitals (`kanamori`), with no dependency beyond `std`」。

**无 `examples/` 目录**（已验证）。`configs/*.toml` 五个示例文件中 `[cluster]`/`[kanamori]` 表均为空，不涉及 ED。`scripts/chain-*-vs-kb/` 三个脚本不使用 ED；仅 `scripts/ed-vs-nqist/` 使用。

---

## 2. 支持的模型

仅两种模型，均为**常数参数**、**实对称**、**自旋守恒**（无自旋轨道耦合、无超流反常项、无非局域 V 键）。

### 2.1 自旋 Hubbard 团簇 `HubbardModel`（`src/ed/hubbard.rs:36-52`）

```rust
pub const MAX_SITES: usize = 4;                                          // :33
pub struct HubbardModel {
    pub n_sites: usize,               // 1..=MAX_SITES
    eps: Vec<f64>,                    // 在位能 eps_i，每格点一个
    hopping: Vec<(usize, usize, f64)>,// (i, j, t_ij)，i != j，每键一条
    u: Vec<f64>,                      // U_i，每格点一个
    mu: f64,                          // 化学势
}
pub fn new(n_sites: usize, eps: Vec<f64>, hopping: Vec<(usize, usize, f64)>,
           u: Vec<f64>, mu: f64) -> HubbardModel                      // :57-63
```

哈密顿量 `K = h - mu N + H_U`（文档 ：19-20），实现（:93-125）：
- 对角：`-mu * popcount(s) + Σ_i eps_i (n_{i↑}+n_{i↓}) + Σ_i U_i n_{i↑} n_{i↓}`
- 跃迁：每条 `(i, j, t)` 生成**两个方向** `(j→i)` 和 `(i→j)`、**两个自旋**的 `c†_{dst σ} c_{src σ}`，振幅 `+t`（:104-121）。即单条键等价于 `t (c†_{iσ}c_{jσ} + c†_{jσ}c_{iσ})`；要得到习惯上的 `-t` 需传入负值。
- 约束：`1..=4` 格点（:64-67），`eps.len() == n_sites`，`u.len() == n_sites`（:68-69），`i < n_sites && j < n_sites && i != j`（:70-75）。

### 2.2 Kanamori 多轨道团簇 `KanamoriModel`（`src/ed/kanamori.rs:35-60`）

```rust
pub const MAX_SPIN_ORBITALS: usize = 8;                                  // :32
pub struct KanamoriModel {
    pub n_sites: usize,
    pub n_orb: usize,                // 每格点轨道数
    eps: Vec<f64>,                   // eps_m，每个 site-orbital 一个
    hopping: Vec<(usize, usize, f64)>, // (m, m', t)，site-orbital 之间，自旋守恒
    u: Vec<f64>,                     // U_m
    up: Vec<f64>,                    // U'_m
    j: Vec<f64>,                     // J_m
    mu: f64,
}
pub fn new(n_sites: usize, n_orb: usize, eps: Vec<f64>, hopping: Vec<(usize, usize, f64)>,
           u: Vec<f64>, up: Vec<f64>, j: Vec<f64>, mu: f64) -> KanamoriModel  // :66-75
```

约束：`n_sites >= 1`、`n_orb >= 1`、`2*n_sites*n_orb <= 8`（:76-82）；`eps/u/up/j` 长度均为 `n_sites*n_orb`（:83-90）。

`H_int` 按 `docs/theory/kanamori.md`  的**物理形式**构建（`interaction_matrix` :166-239）：
- 对角：`Σ_m U_m n_{m↑} n_{m↓}`（:178）
- 对角：每对同格点轨道 `m < m'`：`(U'-J)(n_{m↑}n_{m'↑} + n_{m↓}n_{m'↓}) + U'(n_{m↑}n_{m'↓} + n_{m↓}n_{m'↑})`（:182-183）
- 非对角：自旋翻转 `-J (S⁺_m S⁻_{m'} + S⁻_m S⁺_{m'})`（:186-205），对跃迁 `+J (P†_{mm'} + P_{mm'})`（:208-227）
- 轨道对的 `(U', J)` 取两轨道的平均值（`pair` :116-121）
- **不包含**理论文档中的非局域 `V_ab` 键项（`kanamori.md:24`）——ED 模型只有 on-site 项

`one_body_matrix`（:136-159）与 Hubbard 相同的 `h - mu N` 形式；`sector_matrix`（:252-259）= 两者逐元素相加。

### 2.3 不支持的模型
Heisenberg、t-J、Anderson 杂质、Kondo、plaquette、自定义链、Holstein/Hubbard-Holstein、晶格（k 空间）——**均无** ED 实现。`grep -rn "ed::"` 全库仅命中上述两模型及 `ed-vs-nqist` 脚本。

---

## 3. 基与 Hilbert 空间

**编码**：`u32` 位掩码，自旋轨道 `a = 2·(site-orbital) + σ`（σ=0 ↑, 1 ↓）占据位 `a`（`basis.rs:14-15`；`hubbard.rs:17`；`kanamori.rs:20`）。所有模型共用一个密集块的自旋存储约定，与库的 `density_matrix` 索引一致。

**扇区**：按总粒子数 `N` 分扇区（`Sector::new(n_orb, particles)`，`basis.rs:36-53`），扇区内模式按整数升序（:43-47）。

```rust
pub struct Sector {
    pub states: Vec<u32>,    // 升序占据模式
    index: Vec<usize>,       // 长度 2^n_orb，模式 -> 位置，usize::MAX 表示不存在
}
pub fn new(n_orb: usize, particles: usize) -> Sector            // :36, assert n_orb <= 16 (:37)
pub fn len(&self) -> usize                                       // :56
pub fn is_empty(&self) -> bool                                   // :61
pub fn position(&self, s: u32) -> usize                          // :67
pub fn annihilate(&self, lower: &Sector, a: usize, p: usize) -> (f64, usize)  // :74
pub fn create(&self, upper: &Sector, a: usize, p: usize) -> (f64, usize)      // :87
```

**索引缓存**：`index` 是大小为 `2^n_orb` 的直接寻址表（:48-51），O(1) 查找；`n_orb ≤ 16` 为硬断言（:37），但模型层面进一步限制到 8（。

**费米子符号**：Jordan-Wigner `(-1)^{Σ_{b<a} n_b}`，实现为 `(s & ((1 << a) - 1)).count_ones()`（:79, :92, :105；`hubbard.rs:423-429`）。多算符串 `apply(s, &[(create?, mode), ...])` 从右向左依次作用（`kanamori.rs:265-273`）。

**对称性利用**：**仅总粒子数 N**。无 Sz、无 S²、无动量 k、无点群、无自旋反转、无粒子-空穴。扇区数 `n_spin_orbitals + 1`（`hubbard.rs:86-90`；`kanamori.rs:247-250`）。

**规范系综**：热态是所有 N 扇区上的巨正则迹，所有扇区共用一个能量零点 `emin`（`hubbard.rs:192-197`），`Z` 跨扇区求和（:198-212）。无正则系综/固定 N 选项。

---

## 4. 哈密顿量构建

- **存储**：每个扇区一个**稠密行主序 `Vec<f64>`**，大小 `dim²`（`sector_matrix` 返回 `Vec<f64>`）。无稀疏格式、无 matrix-free。
- **构建方式**：按列扫描——对每个列基矢 `|s⟩`（位置 p）设置对角元，再把每个算符项作用于 `|s⟩` 得到行索引 q，`k[q*dim + p] += amp`（`hubbard.rs:103, 119`；`kanamori.rs:145, 152, 231, 234`）。
- Hubbard 单次遍历构建（:96-123）；Kanamori 分成 `one_body_matrix` + `interaction_matrix` 后相加（:252-259），后者是 `pub` 以便测试单独计算 `E_int`。
- 无缓存索引映射（除 `Sector.index`）、无扇区分块以外的特殊技术、无并行。
- Kanamori 的设计意图（`kanamori.md:156-161`）：参考与近似「共享同一裸顶点的定义」，单元测试验证 tuple 列表逐元素重现物理哈密顿量（`kanamori.rs:391-451`，阈值 1e-13）。

---

## 5. 对角化后端

**唯一后端：手写循环 Jacobi 旋转**（`src/ed/jacobi.rs`），无 LAPACK、无 ndarray/nalgebra/sprs、无 rayon、无线程。

```rust
pub fn eigh_symmetric(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>)   // :14
```
- 输入行主序实对称 `n×n`；输出升序本征值 + 列为本征矢的 `n×n` 行主序矩阵（:11-13, :61-71）。
- 最多 100 次扫描（:24）；收敛判据：非对角范数 `≤ 1e-15 × Frobenius 范数`（:32）；跳过 `≤ 1e-18 × norm` 的元素（:37）。
- 旋转角 `θ = ½ atan2(2a_pq, a_qq - a_pp)`（:41）。
- 排序用 `total_cmp`（:62）。
- 单测 `eigenpairs_reproduce_the_matrix`（:89-126）：随机 6×6 含简并对，`|Av - λv| < 1e-13`，正交性 `< 1e-13`。

**全谱**：每个扇区都求**全部**本征值和本征矢（`ThermalState::new` 对每个扇区调用 `eigh_symmetric`，`hubbard.rs:183-191`）。无 Lanczos/Arnoldi、无部分谱、无基态专用接口。

注意 `SectorEig` 是 `pub(crate)`（`model.rs:18`），**本征值不直接对外暴露**；外部可通过 `eigh_symmetric(&model.sector_matrix(&sector), sector.len())` 获取（如 `kanamori.rs:335` 所示）。

---

## 6. 观测量

全部由 `ThermalState`（平衡）和 `RealTimeEvolution`（淬火后）提供。**通用引擎**是接受任意扇区矩阵的 `expectation`。

| 量 | API | 位置 |
|---|---|---|
| 任意扇区算符热平均 `<A>` | `pub fn expectation(&self, particles: usize, a: &[f64]) -> f64` | `hubbard.rs:221` |
| 密度 `ρ_ab = <c†_b c_a>` | `pub fn density_matrix(&self, model: &impl SectorModel) -> Vec<f64>` | :263 |
| Matsubara 格林函数 `G_ab(τ)`, 0≤τ≤β | `pub fn green(&self, model: &impl SectorModel, a: usize, b: usize, tau: f64) -> f64` | :287 |
| `<n_{iσ}>`（Hubbard 专用） | `pub fn density(&self, model: &HubbardModel, i: usize, sigma: usize) -> f64` | :237 |
| `<n_{i↑}n_{i↓}>`（Hubbard 专用） | `pub fn double_occupancy(&self, model: &HubbardModel, i: usize) -> f64` | :247 |
| 投影算符 `Π_{a∈modes} n_a` 扇区矩阵（Kanamori） | `pub fn projector(&self, sector: &Sector, modes: &[usize]) -> Vec<f64>` | `kanamori.rs:125` |
| `H_int` 扇区矩阵（用于 E_int） | `pub fn interaction_matrix(&self, sector: &Sector) -> Vec<f64>` | :166 |
| 淬火后 `<A(t)>` | `pub fn expectation(&self, particles: usize, a: &[f64], t: f64) -> f64` | `hubbard.rs:377` |
| `<n_{iσ}>(t)` | `pub fn density(&self, model: &HubbardModel, i: usize, sigma: usize, t: f64) -> f64` | :397 |
| `<n_{i↑}n_{i↓}>(t)` | `pub fn double_occupancy(&self, model: &HubbardModel, i: usize, t: f64) -> f64` | :407 |

**Lehmann 表示**（`born2.md:161-164`；实现 `hubbard.rs:287-307`）：
```
G_ab(τ) = -(1/Z) Σ_N Σ_{m∈N} Σ_{n∈N+1} e^{-β(E_m - e_min)} e^{τ(E_m - E_n)} <m|c_a|n><n|c†_b|m>
```
权重已归一化（`weights = e^{-β(E-emin)}/Z`），`<m|c_a|n>` 由 `annihilation`/`rotate`（`model.rs:44-78`）旋入本征基。约定 `G_ab(τ) = -<T c_a(τ) c†_b(0)>`，`ρ_ab = -G_ab(β)`（`hubbard.rs:21-23`）。

**实时演化**（`RealTimeEvolution::new(model0, model1, beta)` :328-374）：初态为 `K_0` 的热态，在 `K_1` 下 `ρ(t) = e^{-iK_1 t} ρ_0 e^{iK_1 t}` 逐扇区演化；`<A(t)> = Σ_{kl} M_kl A_kl cos((E_k - E_l)t)`（:377-394）。仅支持**淬火到常数哈密顿量**（`born2.md:173-178`）。

**不存在的量**：比热、熵、磁化、自旋关联函数、结构因子、纠缠熵、Matsubara 频率 G(iω)、实时/ retarded/lesser G、Keldysh、自能、磁化率、谱函数、Lanczos 递推、形状因子。`Z` 内部计算但不暴露。Kanamori 模型的 `density`/`double_occupancy` 便捷方法不可用（硬绑定 `&HubbardModel`），须用 `expectation` + `projector`（如 `tests/kanamori.rs:345-358`）。

---

## 7. 杂质相关特性

**无**。无 Anderson/Kondo 杂质求解器接口、无 Δ(iω) 输入、无 bath 离散化、无 DMFT 耦合、无自旋轨道/非对角杂化、无超导反常项。

`scripts/ed-vs-nqist/src/main.rs:45-67` 把「U 只在一个格点的二聚体」当作杂质 + bath 与 nQIST 对照，但 Feynman 侧只是普通的 `HubbardModel::new(2, vec![e0, e1], vec![(0, 1, t)], vec![u, 0.0], mu)`（:47），不是杂质求解器接口。

---

## 8. 输出与接口

**公共重导出**（`src/ed/mod.rs:26-34`）：
```rust
pub use basis::Sector;
pub use hubbard::{HubbardModel, RealTimeEvolution, ThermalState};
pub use kanamori::KanamoriModel;
pub use model::SectorModel;
pub use hubbard::MAX_SITES;
pub use kanamori::MAX_SPIN_ORBITALS;
pub use jacobi::eigh_symmetric;
```

**trait**（`src/ed/model.rs:30-39`）：
```rust
pub trait SectorModel {
    fn n_spin_orbitals(&self) -> usize;
    fn sectors(&self) -> Vec<Sector>;
    fn sector_matrix(&self, sector: &Sector) -> Vec<f64>;
}
```
`Sector` 公共且字段/构造器公开，外部 crate **可实现** `SectorModel` 并传入 `ThermalState::new`/`RealTimeEvolution::new`/`green`/`density_matrix`（均接受 `&impl SectorModel`）。

`pub(crate)`（不可外部使用）：`SectorEig`、`annihilation`、`rotate`、`act`、`KanamoriModel::one_body_matrix`。私有：`HubbardModel::{number_matrix, double_matrix}`、`ThermalState::link`、`KanamoriModel::pair`、`apply`、`jordan_wigner`、`occupied`。

**调用方式**：纯 Rust API，无 CLI、无 JSON/HDF5/二进制输出。从 `Cluster` 构造 ED 模型的桥接在测试中（`tests/born2.rs:135-147` `ed_models`：读 `cluster.u_initial(i)`、`cluster.u_at(i, 1.0)`、`cluster.mu(1.0)`，`eps = 0`、`t = 1` 硬编码）。

**文件输出（测试产物）**：
- 误差表纯文本，列 `case t observable approximation reference difference`，数值用 `kadanoffbaym::io::fmt_g17`（17 位有效数字）（`born2.rs:329`；`docs/acceptance/approximation-error/p3/dimer-quench.txt:1`）
- 平衡表列 `# U n_approx n_exact d_approx d_exact`（`born2.rs:344`）
- `tests/golden/*.txt` 金标准是近似算法自身的回归，**不含 ED 值**（`born2.rs:395-417`）

---

## 9. 调用点清单（file:line / 比较量 / 容差）

### 9.1 `src/ed/` 内部单元测试（ED 自身正确性）

| 位置 | 测试 | 比较 | 容差 |
|---|---|---|---|
| `src/ed/basis.rs:119-134` | `sector_sizes_and_positions` | 扇区大小 = C(n,k)，索引回查 | 精确 |
| `src/ed/basis.rs:138-191` | `canonical_anticommutation_relations` | `{c_a, c†_a} = 1`，`{c_a, c†_b} = 0`，n=4 全扇区全态 | 1e-15（:164, :186） |
| `src/ed/jacobi.rs:89-126` | `eigenpairs_reproduce_the_matrix` | `Av = λv`、正交、升序 | 1e-13 |
| `src/ed/hubbard.rs:454-493` | `free_cluster_matches_from_ham` | U=0 二聚体 (eps=(0.2,-0.1), t=1.3, mu=0.4, β=5)：`G^M(τ)` 4×4 全分量 21 点 vs `kadanoffbaym::equilibrium::from_ham`；`ρ` 4×4 vs `density_matrix`；`n` | 1e-12（:482, :491, :492） |
| `src/ed/hubbard.rs:498-514` | `hubbard_atom_analytic` | 原子 (U=1.7, μ=0.6, β=4)：`Z`、`n_up=n_dn`、`d`、`G(0) = -(1-n)`、`G(β) = -n`、`ρ = -G(β)` | 1e-14 |
| `src/ed/hubbard.rs:518-546` | `evolution_conserves_...` | 无淬火时 `<n(t)>`、`<d(t)>` = 热值；任意淬火 `N(t)` 守恒 | 1e-13 / 1e-14（:545） |
| `src/ed/kanamori.rs:331-342` | `two_electron_spectrum` | 本征值 = {U'-J ×3, U'+J, U+J, U-J}，(U=2, U'=1.2, J=0.3) | 1e-12 |
| `src/ed/kanamori.rs:346-385` | `reduces_to_the_hubbard_model` | U'=J=0 时扇区矩阵与 `HubbardModel` 逐元素相等；热密度相等 | 1e-13 |
| `src/ed/kanamori.rs:391-451` | `tuples_reproduce_the_hamiltonian` | `BareVertex` tuple 作用 vs `interaction_matrix`，1 和 2 格点、非均匀耦合 | 1e-13 |

### 9.2 集成测试（近似算法 vs ED，ED 作为基准）

| 位置 | 测试 | 比较 | 容差 |
|---|---|---|---|
| `tests/born2.rs:36` 导入；`:135-147` `ed_models` | — | — | — |
| `tests/born2.rs:162-216` | `zero_interaction_matches_ed_and_the_free_solution`（二聚体 U=0, μ=0.7, 阶数 2/4） | `G^M_ab(τ_m)` 全 4×4, m=0..=ntau vs `state.green`（:180-188）；`ρ^M` 4×4 vs `state.density_matrix`（:189-195）；`n_{iσ}(t)` 所有步 vs 平衡 `ρ_ed` 对角（:199-207） | **硬判据** 1e-9（:214-215）；n(t) 1e-3 / 1e-5（:209） |
| `tests/born2.rs:265-306` `error_rows`；`:315-390` | `approximation_error_tables`（E，仅报告） | 二聚体淬火 U:0→2 μ=1、原子淬火 U:0→1.5 μ=0.5：`n_i(t)`、`d_total(t)` vs `RealTimeEvolution`；平衡 μ=1, U∈{0.5,1,2,3,4}：`n`、`d` vs `ThermalState` | 无阈值；写入 `docs/acceptance/approximation-error/p3/`（:55-58） |
| `tests/gw.rs:34, :133-145, :160-214, :273-314, :323-401` | 同上（GW） | 同上；平衡 U∈{0.5,1,2,3}（:355，U=4 为 RPA 极点） | 同上；写入 `p5/`（:53-55） |
| `tests/tph.rs:34, :133-145, :160-214, :239-280, :289-` | 同上（TPH） | 同上 | 同上；**ERROR_DIR = `p5/`**（:53-55） |
| `tests/tpp.rs:34, :133-145, :160-214, :239-280, :289-` | 同上（TPP） | 同上 | 同上；**ERROR_DIR = `p5/`**（:53-55） |
| `tests/kanamori.rs:44` 导入；`:324-340` `ed_model`（1 或 2 格点 × 2 轨道，跃迁 (0,2,t),(1,3,t)） | — | — | — |
| `tests/kanamori.rs:344-359` | `ed_observables` | `ρ_00`、`ρ_22`、`E_int/格点`（via `expectation` + `interaction_matrix`）、`G_00(β/2)` | — |
| `tests/kanamori.rs:363-381` | `half_filling_mu` | 用 ED 的 `density_matrix` 做 `N(μ)` 二分（区间 [-10,10]，200 次），求半满 μ | — |
| `tests/kanamori.rs:612-649` | `e_error_curves_against_the_exact_diagonalization`（E，仅报告） | Kanamori 原子/二聚体，U'=U-2J, J=U/8, U∈{0.5,1,2,3}：`n_(0↑)`、`n_(1↑)`、`E_int`、`G_00(β/2)` 的 ED/HF/2B 三列 | 仅 `eprintln`（:643-646），**不写文件**，无阈值 |

### 9.3 开发脚本

| 位置 | 内容 | 容差 |
|---|---|---|
| `scripts/ed-vs-nqist/src/main.rs:1-2` 导入；`:17-44` 原子 (U=1.7, μ=0.6, β=5)；`:47-112` 二聚体 U 在 site 0 (eps=(0.2,-0.1), t=1.3) | Feynman `st.density`/`st.double_occupancy`/`st.green` vs nQIST `EdReference::expectation`/`greens_tau`；τ∈{0, 0.37, 1.1, 2.5, β} | 仅打印最大差（:113）；文档记录最差 **6.7e-16**（`p3-cases.md:30-36`）**[unverified，未运行]** |

---

## 10. 规模

| 用例 | 自旋轨道 | 全空间 | 最大扇区 | 位置 |
|---|---|---|---|---|
| Hubbard 原子 | 2 | 4 | 2 | `hubbard.rs:501`；`born2.rs:98-103` |
| Hubbard 二聚体 | 4 | 16 | 6 | `hubbard.rs:448`；`born2.rs:62-73` |
| Hubbard 上限 | 8 | 256 | 70 = C(8,4) | `hubbard.rs:31-33` |
| Kanamori 原子 (1 格点 × 2 轨道) | 4 | 16 | 6 | `kanamori.rs:287-298` |
| Kanamori 二聚体 (2 × 2 轨道) | 8 | 256 | 70 | `kanamori.rs:408-412`；`tests/kanamori.rs:324-329` |
| Kanamori 上限 | 8 | 256 | 70 | `kanamori.rs:32, :11` |
| `Sector` 硬上限 | 16 | 65536 | 12870 | `basis.rs:37` |

**无 ED 专门计时记录**（已检索 PLAN.md、docs/acceptance/*.md，未发现）。`p8-cases.md:49` 的 P 用例记录的是 2B 运行的内存/时间，不是 ED。β 典型值 4 或 5，μ 0.4–1.5，U 0–4。

---

## 11. 依赖

`Cargo.toml:8`：唯一依赖 `kadanoffbaym = { path = "../KadanoffBaym" }`，edition 2024（:4），`rust-toolchain.toml` 为 `stable`。

**ED 实现本身零依赖**（`mod.rs:12`、`jacobi.rs:9`「no dependency beyond `std`」）。`kadanoffbaym` 仅在 `hubbard.rs` 单测中用作 U=0 参考（:435-442）。使用了 `usize::is_multiple_of`（`basis.rs:105`、`hubbard.rs:424`），需要较新的 stable 工具链 **[具体最低版本 unverified]**。

---

## 12. 已知限制、未实现、痛点

1. **尺寸硬上限**：Hubbard ≤ 4 格点、Kanamori ≤ 8 自旋轨道（`hubbard.rs:33,64-67`；`kanamori.rs:32,79-82`）。
2. **仅 N 对称性**，无 Sz/S²/k（。
3. **仅常数参数模型**；实时仅支持「淬火到常数哈密顿量」（`born2.md:177-178`：「Drives that are not a quench to a constant Hamiltonian are not covered by the reference」）。`RealTimeEvolution` 要求两模型自旋轨道数相同（`hubbard.rs:333-337`）。
4. **仅实 f64**，无复哈密顿量、无自旋轨道、无超导。
5. **无基态专用 API**，本征值不对外暴露（。
6. **便捷方法硬绑定 `HubbardModel`**：`density`/`double_occupancy` 不泛型于 `SectorModel`（`hubbard.rs:237,247,397,407`）。
7. **无缓存**：`green` 和 `density_matrix` 每次调用都重新计算 `link`（扇区间湮灭矩阵）（`hubbard.rs:269, :291`），`rotate`/`expectation` 为 O(dim⁴)（`model.rs:63-78`；`hubbard.rs:221-234`）。在 dim ≤ 70 下可接受，但不可扩展。
8. **误差表路径不一致**（事实陈述）：`tests/tpp.rs:53-55` 与 `tests/tph.rs:53-55` 的 `ERROR_DIR` 均指向 `p5/`，与 `gw.rs:53-55` 相同，三者会互相覆盖同名文件；而 `p6-cases.md:42` 声称交付到 `p6/{tpp,tph}/`。`docs/acceptance/approximation-error/` 下**只有 `p3/` 和 `p5/`**，`p6/`、`p8/` 不存在。
9. **p8 误差曲线未落盘**：`p8-cases.md:47` 声称「delivered to `docs/acceptance/approximation-error/p8/`」，但 `tests/kanamori.rs:612-649` 只 `eprintln`（:643-646），不写文件。
10. **Kanamori ED 不含 V_ab 键**（2.2），理论文档的完整 H_int 与 ED 模型范围不一致。
11. `p3-cases.md:13-14`：`pyed` 未安装、未使用——外部 ED 工具校验缺失。
12. 验收策略（`PLAN.md:310, :313-314`）：**硬性 ED 等价只用于零相互作用配置**；有限耦合 ED 用例「只交付近似误差曲线（只报告，不设阈值）」。

---

## 13. 设计说明与公式

**`docs/theory/born2.md` :144-178）**：
- 基：`2 n_sites` 自旋轨道占据数基，`a = 2 i + σ`，按 N 分扇区，尺寸 ≤ C(8,4)=70（:146-150）
- `K = h - mu + H_U` 实对称，Jacobi 对角化（:150-151）
- 热态公式（:155）：`<A> = (1/Z) Σ_N Σ_n e^{-βE^(N)_n} <n|A|n>`，「never the ground state alone」（:152）
- Lehmann 公式（:162-163）：见 
- `G(0)` 取 `0⁺`，`τ = β` 用 `ρ^M = -G^M(β)`，均与 `from_ham` 在 U=0 校验（:167-171）
- 淬火演化 `ρ(t) = e^{-iK_1 t} ρ_0 e^{iK_1 t}`（:173-176）
- 审稿要点 5（:214-216）：「other drives have no exact reference」

**`docs/theory/kanamori.md`**：
- :19-30）完整 H_int 公式（含 ED 未实现的 V_ab 项）；两电子谱 `{U'-J ×3, U'+J, U+J, U-J}`（:45-48）；`U' = U - 2J` 不强制（:38-39）
- :62-91）反对称化裸顶点 tuple 表示，ED 与近似共享（:156-161）
- :154-163）ED 参考：常数耦合、「at most four spin-orbitals more than the Hubbard reference allows」（即 8 vs Hubbard 的 8——此句表述与代码不一致，代码两者上限均为 8）**[文档措辞与 `hubbard.rs:33` / `kanamori.rs:32` 对照后判定为文档笔误，不影响功能]**

**`PLAN.md`**：
- `:106` 目录树标注「ed/ 小型精确对角化」
- `:173` 「零依赖的小型精确对角化，支持格点数不超过 4 的自旋 Hubbard 团簇；支持热迹（按粒子数扇区对角化后做热平均，不能只用基态），格林函数分量要用到相邻粒子数扇区；给出密度、双占据数和选定格林函数分量」
- `:177` P3 验收：零相互作用与 ED 一致为「本阶段唯一的硬性 ED 判据」；有限耦合「只报告，不设阈值」
- `:310` 四类测试之 2：小体系 ED 的使用策略；负责阶段 2B→P3, GW→P5, TPP/TPH→P6, Kanamori 2B→P8, Migdal/Hubbard-Holstein→P12（后两者**尚无 ED 实现**），晶格 →P9/P11「以小环对照的形式给出」
- `:313` 误差曲线交付格式：「时间、观测量或分量、近似值、同配置的精确对角化化参考值、差值」
- `:314` 「与精确对角化一致到 10⁻⁶ 只用于零相互作用的测试配置」（建议值，待校准）

---

## RustED 功能边界总结（Feynman 侧必须覆盖的最小集）

| 类别 | 必须 |
|---|---|
| 基 | `u32` 位掩码，`a = 2·(site-orbital) + σ`，N 扇区，直接寻址索引表，JW 符号 |
| 模型 | 自旋 Hubbard（≤4 格点，eps_i/t_ij/U_i/μ 常数）、Kanamori（≤4 site-orbital，U/U'/J 每轨道，轨道对取平均，含自旋翻转与对跃迁，不含 V 键） |
| 构建 | 稠密行主序实对称，按列扫描，`c†_dst c_src` 双向双自旋 |
| 对角化 | 全谱实对称（Jacobi 或等价），精度 ~1e-13 |
| 平衡观测量 | 巨正则热迹（跨扇区统一 e_min）、`<A>` 任意扇区算符、`ρ_ab`、`G_ab(τ)` Lehmann、`n_{iσ}`、`<n_{i↑}n_{i↓}>`、投影算符、`E_int` |
| 实时 | 淬火到常数 K_1 的 `<A(t)>`、`n(t)`、`d(t)` |
| 接口 | `SectorModel` trait 可外部实现；`eigh_symmetric` 公共 |
| 不需要 | 任何  列为「不存在」的量 |

</answer>

<next_steps>
1. 与负责 nQIST 的代理报告合并：`scripts/ed-vs-nqist` 显示两库在 Hubbard 原子/二聚体上比较 `n_{iσ}`、`d`、`G(τ)`，RustED 需同时满足两边的符号约定（Feynman：`ρ = -G(β)`，`G = -<T c c†>`）。
2. 对  第 8、9 条（误差表路径不一致、p8 未落盘）和  的文档笔误，建议在定义 RustED 边界前向用户确认是否需要修复或仅作记录。
3. 若 RustED 需要超出 Feynman 范围的能力（Sz 对称性、更大尺寸、复哈密顿量、基态 API），须由 nQIST 侧报告或用户需求驱动——Feynman 侧不构成需求来源。
</next_steps>
