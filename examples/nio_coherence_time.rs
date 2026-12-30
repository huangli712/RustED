//! RustED inputs for the Ni coherence audit and the independent Cu readout test.
//! Only scratch matrices go under target; no library or static NiO data are changed.

#[path = "nio/model.rs"]
#[allow(dead_code, reason = "Only the single-ion Hamiltonian is needed here")]
mod model;
#[path = "nio/spectra.rs"]
#[allow(
    dead_code,
    reason = "Reuse the NiO geometry and diagonalization without its static scans"
)]
mod spectra;

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use std::fs::create_dir_all;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::blocks::BlockBasis;
use rusted::hilbert::{Factor, FactorId, Space, Spin};
use rusted::lineshape::Broadening;
use rusted::operators::Expr;
use rusted::realtime::StateEvolutionOpts;
use rusted::xray::{LineWidth, TransientState, Transition, TransitionKind, ValenceShell, XasOpts};

use rusted::atomic::{angular_momentum, spin_orbit};
use rusted::dense::with_spin;
use rusted::realtime::{evolve_state, midpoint_steps};
use rusted::xray::{rixs_transient, spectroscopy_sectors, xas};

use model::{Field, Ion, Monopoles, Parameters};
use spectra::Solved;

use model::{EG, T2G};

use model::{build, d_modes, field_matrix, hopping, l_modes, level, rebuilt, valence_modes};
use spectra::{absorption_of, channels, geometry, scattering_options};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// Row-major interleaved real and imaginary binary64, little endian.
fn matrix(path: &Path, name: &str, m: &DenseMat) -> Result<()> {
    let mut file = BufWriter::new(File::create(path.join(format!("{name}.bin")))?);
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            let z = m.get(i, j);
            file.write_all(&z.re.to_le_bytes())?;
            file.write_all(&z.im.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

// A d9 hole and a p5 core hole. In either sector the closed shell only
// adds a constant. Orbital-only hole energies and spin-orbit parameters
// are from Phys. Rev. B 99, 115120 (2019), Table I and the M-edge splitting.
fn copper() -> Result<Solved> {
    let mut factors = Vec::new();
    for (site, size) in [(0, 5), (1, 3)] {
        for orbital in 0..size {
            for spin in [Spin::Up, Spin::Down] {
                factors.push(Factor::Fermion {
                    site,
                    orbital,
                    spin,
                });
            }
        }
    }
    let space = Space::new(factors)?;
    let transition = Transition {
        core: (10..16).map(FactorId::new).collect(),
        valence: d_modes(),
        kind: TransitionKind::Dipole { radial: 1.0 },
        valence_shell: ValenceShell::Complete,
    };
    let mut d = spin_orbit(2, 0.102)?;
    for (a, gap) in [1.832, 1.77, 1.77, 0.0, 1.58].into_iter().enumerate() {
        for i in [2 * a, 2 * a + 1] {
            d.add_to(i, i, Complex::from(-gap));
        }
    }
    let h_initial = Expr::from_one_body(&space, &transition.valence, &d)?;
    let h_hole = h_initial.clone()
        + Expr::from_one_body(&space, &transition.core, &spin_orbit(1, 2.41 / 1.5)?)?;
    let (initial, holes) = spectroscopy_sectors(
        &space,
        &h_initial,
        &h_hole,
        &transition,
        &[(transition.valence.as_slice(), 9)],
    )?;
    Solved::new(Ion {
        space,
        h_initial,
        h_hole,
        transition,
        initial: initial.into_iter().map(BlockBasis::Fock).collect(),
        holes: holes.into_iter().map(BlockBasis::Fock).collect(),
    })
    .map_err(Into::into)
}

// Local 3d magnetic dipole L + 2S in units of the Bohr magneton.
fn moments() -> [DenseMat; 3] {
    let plus = angular_momentum(2).plus;
    let mut raising = with_spin(&plus);
    for a in 0..5 {
        raising.add_to(2 * a, 2 * a + 1, Complex::from(2.0));
    }
    let mut x = DenseMat::zeros(10);
    let mut y = DenseMat::zeros(10);
    for i in 0..10 {
        for j in 0..10 {
            let p = raising.get(i, j);
            let m = raising.get(j, i).conj();
            x.set(i, j, (p + m).scale(0.5));
            y.set(i, j, (p - m) * Complex::new(0.0, -0.5));
        }
    }
    [x, y, field_matrix(Field { b_z: 1.0, h_z: 0.0 })]
}

fn export(dir: &Path, solved: &Solved, ligand: &[FactorId]) -> Result<()> {
    create_dir_all(dir)?;
    let ([first], [hole]) = (solved.first.blocks(), solved.hole.blocks()) else {
        return Err("expected one block per sector".into());
    };
    for (name, energy) in [("valence", &first.evals), ("core", &hole.evals)] {
        let mut file = BufWriter::new(File::create(dir.join(format!("{name}.txt")))?);
        for e in energy {
            writeln!(file, "{:.16e}", e - first.evals[0])?;
        }
        file.flush()?;
    }
    for (name, d) in ["x", "y", "z"].into_iter().zip(channels(&solved.ion)?) {
        let blocks = solved.first.cross(&solved.hole, &d, 0, 0.0)?;
        let [(0, dipole)] = blocks.as_slice() else {
            return Err("missing Cartesian dipole".into());
        };
        matrix(dir, name, dipole)?;
    }
    // Lz + Sz on all valence shells. The filled core is a scalar.
    let jz = field_matrix(Field {
        b_z: 1.0,
        h_z: -1.0,
    });
    let space = &solved.ion.space;
    let mut generator = Expr::from_one_body(space, &d_modes(), &jz)?;
    if !ligand.is_empty() {
        generator = generator + Expr::from_one_body(space, ligand, &jz)?;
    }
    for (name, moment) in ["mx", "my", "mz"].into_iter().zip(moments()) {
        let op = Expr::from_one_body(space, &d_modes(), &moment)?;
        let m = solved
            .first
            .op_in_eigenbasis(&op, &first.basis, &first.basis, 0.0)?;
        matrix(dir, name, &m)?;
    }
    for (name, op) in [("jz", generator), ("nd", level(space, &d_modes(), 1.0)?)] {
        let m = solved
            .first
            .op_in_eigenbasis(&op, &first.basis, &first.basis, 0.0)?;
        matrix(dir, name, &m)?;
    }
    Ok(())
}

// Retain the original synthetic drive for the audit. This scalar phase on
// symmetry-adapted ligand combinations is NOT an optical Peierls pump on O sites.
fn reference(dir: &Path, solved: &Solved, p: &Parameters) -> Result<()> {
    let first = &solved.first.blocks()[0];
    let n = first.evals.len();
    let ground = first
        .evals
        .iter()
        .take_while(|&&e| e - first.evals[0] < 1e-8)
        .count();
    if ground != 3 {
        return Err("expected a triply degenerate ground level".into());
    }
    let mut j = hopping(p.v_eg, p.v_t2g);
    for a in 0..10 {
        let z = j.get(a, a + 10) * Complex::new(0.0, 1.0);
        j.set(a, a + 10, z);
        j.set(a + 10, a, z.conj());
    }
    let drive = Expr::from_one_body(&solved.ion.space, &valence_modes(), &j)?;
    let current = solved
        .first
        .op_in_eigenbasis(&drive, &first.basis, &first.basis, 0.0)?;
    matrix(dir, "drive", &current)?;
    let steps = midpoint_steps(800, 0.01, |t| {
        let u = t - 4.0;
        let a = 0.05 * (-u * u / 3.0).exp() * (6.826 * u).sin();
        solved.ion.h_initial.clone() + drive.clone().scale(Complex::from(a))
    });
    let opts = StateEvolutionOpts {
        keep_state: true,
        ..StateEvolutionOpts::default()
    };
    let mut states = Vec::new();
    for i in 0..ground {
        let psi: Vec<_> = (0..n).map(|r| first.evecs.get(r, i)).collect();
        let mut path = evolve_state(
            &solved.ion.space,
            &steps,
            &first.basis,
            &psi,
            0.01,
            800,
            &opts,
        )?;
        if path.norm_error > 1e-9 || path.times.last() != Some(&8.0) {
            return Err("failed midpoint norm or time check".into());
        }
        states.push((
            1.0 / ground as f64,
            0,
            path.states.pop().ok_or("no final state")?,
        ));
    }
    let pure =
        TransientState::from_states(solved.first.clone(), vec![(1.0, 0, states[0].2.clone())])?;
    let rho = TransientState::from_states(solved.first.clone(), states)?;
    matrix(
        dir,
        "pure",
        pure.density_matrix(0).ok_or("missing pure state")?,
    )?;
    matrix(
        dir,
        "mixed",
        rho.density_matrix(0).ok_or("missing mixture")?,
    )?;
    let (incoming, outgoing) = geometry(&solved.ion, 23.6_f64.to_radians())?;
    let mut file = BufWriter::new(File::create(dir.join("reference.tsv"))?);
    writeln!(file, "kind\tgamma\tsigma\tincident\tloss\tintensity")?;
    let energies = [-5.94, -4.74, 1.04];
    let losses = [-0.54, 0.0, 0.34, 0.55, 1.06];
    let thermal = solved.thermal(1e4)?;
    for sigma in [0.25, 0.5, 1.0, 2.0] {
        let opts = XasOpts {
            omega: energies.to_vec(),
            edge: 0.0,
            cutoff: 1e-12,
            broadening: Broadening::Gaussian(sigma),
            width: LineWidth::Constant,
        };
        let stationary = xas(&thermal, &solved.hole, &incoming, &opts)?;
        for (w, y) in energies.iter().zip(stationary.intensity) {
            writeln!(file, "thermal\t0\t{sigma}\t{w}\t0\t{y:.16e}")?;
        }
    }
    for gamma in [0.12, 0.24, 0.48] {
        let abs = absorption_of(solved, &rho, &incoming, &energies, gamma)?;
        for (w, y) in energies.iter().zip(abs.intensity) {
            writeln!(file, "xas\t{gamma}\t0\t{w}\t0\t{y:.16e}")?;
        }
        let sigma = 0.09;
        let opts = scattering_options(&energies[..2], &losses, gamma, sigma, false);
        for d in &outgoing {
            let map = rixs_transient(&rho, &solved.hole, &incoming, d, &opts)?;
            for (w, row) in map.omega_in.iter().zip(map.intensity) {
                for (loss, y) in losses.iter().zip(row) {
                    writeln!(file, "rixs\t{gamma}\t{sigma}\t{w}\t{loss}\t{y:.16e}")?;
                }
            }
        }
    }
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/nio-coherence");
    let p = Parameters::merzoni();
    let ion = Solved::new(build(&p, Monopoles::Slater, &EG, &T2G, 1.0)?)?;
    let ligand = l_modes();
    export(&dir, &ion, &ligand)?;
    let cu = copper()?;
    let cu_dir = dir.join("cu");
    export(&cu_dir, &cu, &[])?;
    // Unit perturbation of the hole splitting E_zx - E_zy. Its trace
    // vanishes on the intermediate, completely filled d shell.
    let d = d_modes();
    let split = level(&cu.ion.space, &d[2..4], -0.5)? + level(&cu.ion.space, &d[4..6], 0.5)?;
    let basis = &cu.first.blocks()[0].basis;
    let v = cu.first.op_in_eigenbasis(&split, basis, basis, 0.0)?;
    matrix(&cu_dir, "orthorhombic", &v)?;
    // A local odd z displacement allows the in-plane electric dipole to
    // connect x^2-y^2 with zx and zy. Only the relative sign is specified.
    for (name, orbital, sign) in [("vib_x", 1, 1.0), ("vib_y", 2, -1.0)] {
        let mut q = DenseMat::zeros(5);
        q.set(orbital, 3, Complex::from(sign));
        q.set(3, orbital, Complex::from(sign));
        let op = Expr::from_one_body(&cu.ion.space, &d, &with_spin(&q))?;
        let m = cu.first.op_in_eigenbasis(&op, basis, basis, 0.0)?;
        matrix(&cu_dir, name, &m)?;
    }
    for (name, h_z) in [("weak", 0.01), ("exchange", 0.12)] {
        let other = Solved::new(rebuilt(&ion.ion, &p, Field { b_z: 0.0, h_z })?)?;
        export(&dir.join(name), &other, &ligand)?;
    }
    for (name, ratio) in [("no_soc", 0.0), ("half_soc", 0.5), ("strong_soc", 1.25)] {
        let changed = Parameters {
            zeta_d: p.zeta_d * ratio,
            ..p
        };
        let other = Solved::new(rebuilt(&ion.ion, &changed, Field::NONE)?)?;
        export(&dir.join(name), &other, &ligand)?;
    }
    let bare = Solved::new(build(&p, Monopoles::Slater, &EG, &T2G, 0.0)?)?;
    export(&dir.join("ionic"), &bare, &ligand)?;
    reference(&dir, &ion, &p)?;
    println!(
        "RustED matrices, midpoint states and reference cuts: {}",
        dir.display()
    );
    Ok(())
}
