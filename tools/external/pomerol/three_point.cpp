//
// Project : RustED (风荷)
// File    : tools/external/pomerol/three_point.cpp
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the three-point susceptibilities of a Hubbard atom and of
//           a two-site Hubbard cluster by Pomerol
//
// Usage: three_point [--sites 1|2] [--U U] [--t T] [--mu MU]
//        [--beta BETA] [--n-min N] [--n-max N]
//
// The three-point susceptibility of Pomerol in its three channels,
//   chi(i w_1, i w_2) = int_0^beta dtau_1 dtau_2 e^{-i w_1 tau_1}
//                       e^{s i w_2 tau_2} Tr[T_tau rho c^dag_1(tau_1) c_2 c^dag_3 c_4],
// with the operators of the site A, c^dag_1 = c^dag_up, c_2 = c_up,
// c^dag_3 = c^dag_down and c_4 = c_down, and the fermionic frequencies
// w_n = (2 n + 1) pi / beta (include/pomerol/ThreePointSusceptibility.hpp):
//   PP    s = -1, the operators at the times tau_1, 0^+, tau_2, 0
//   PH    s = +1, the operators at the times tau_1, tau_2, 0^+, 0
//   xPH   s = +1, the operators at the times tau_1, 0, 0^+, tau_2
//
// With one site the Hamiltonian is U n_up n_down - mu (n_up + n_down).
// With two sites a second site of the same kind hybridizes with the
// first by -t: the cluster of the tutorial of Pomerol.
//
// Every Lehmann term is kept and the energy poles are resolved at
// 1e-14. To show that the result does not depend on that resolution,
// every channel is computed a second time at 1e-6 and the largest
// distance is written to consistency.txt.
//
// case.txt holds the parameters and spectrum.dat the sorted
// eigenvalues; PP.dat, PH.dat and xPH.dat hold `n_1 n_2 Re Im`.
//

#include <pomerol.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace Pomerol;

namespace {

// The command line as `--option value` pairs.
std::map<std::string, std::string> options(int argc, char* argv[]) {
    std::map<std::string, std::string> parsed;
    for(int i = 1; i + 1 < argc; i += 2)
        parsed[argv[i]] = argv[i + 1];
    return parsed;
}

// A real option, `fallback` when absent.
double real(std::map<std::string, std::string> const& parsed,
            std::string const& key,
            double fallback) {
    std::map<std::string, std::string>::const_iterator found = parsed.find(key);
    return found == parsed.end() ? fallback : std::atof(found->second.c_str());
}

// An integer option, `fallback` when absent.
long integer(std::map<std::string, std::string> const& parsed,
             std::string const& key,
             long fallback) {
    std::map<std::string, std::string>::const_iterator found = parsed.find(key);
    return found == parsed.end() ? fallback : std::atol(found->second.c_str());
}

// The Matsubara frequency `w_n = (2 n + 1) pi / beta` as its imaginary value.
ComplexType matsubara(long n, double beta) {
    return ComplexType(0.0, M_PI / beta * (2.0 * n + 1.0));
}

// A channel of the susceptibility, and its name.
struct Definition {
    std::string name;
    Pomerol::Channel channel;
};

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = pMPI::rank(MPI_COMM_WORLD);

    std::map<std::string, std::string> parsed = options(argc, argv);
    long sites = integer(parsed, "--sites", 1);
    double U = real(parsed, "--U", 4.0);
    double t = real(parsed, "--t", 1.0);
    double beta = real(parsed, "--beta", 10.0);
    long n_min = integer(parsed, "--n-min", -2);
    long n_max = integer(parsed, "--n-max", 2);
    // the default of the tutorial is mu = U/2
    double mu = parsed.count("--mu") != 0 ? real(parsed, "--mu", 0.0) : U / 2;
    // every Lehmann term is kept and the energy poles are resolved
    // finely
    double pole_resolution = 1e-14;
    double coefficient_tolerance = 1e-16;
    // the coarser resolution of the consistency check
    double coarse_resolution = 1e-6;

    LatticePresets::RealExpr HExpr = LatticePresets::CoulombS("A", U, -mu);
    if(sites > 1) {
        HExpr += LatticePresets::CoulombS("B", U, -mu);
        HExpr += LatticePresets::Hopping("A", "B", -t);
    }

    IndexClassification<std::string, unsigned short, LatticePresets::spin> IndexInfo =
        MakeIndexClassification(HExpr);
    auto HS = MakeHilbertSpace(IndexInfo, HExpr);
    HS.compute();

    StatesClassification S;
    S.compute(HS);

    Hamiltonian H(S);
    H.prepare(HExpr, HS, MPI_COMM_WORLD);
    H.compute(MPI_COMM_WORLD);

    DensityMatrix rho(S, H, beta);
    rho.prepare();
    rho.compute();

    if(rank == 0) {
        // the consistency table is written channel by channel: drop the one of an earlier run
        std::remove("consistency.txt");

        RealVectorType evals(H.getEigenValues());
        std::sort(evals.data(), evals.data() + evals.size());
        std::ofstream spectrum("spectrum.dat");
        spectrum << std::setprecision(17);
        for(long i = 0; i < evals.size(); ++i)
            spectrum << evals[i] << '\n';

        std::ofstream parameters("case.txt");
        parameters << std::setprecision(17);
        parameters << "sites " << sites << '\n'
                   << "U " << U << '\n'
                   << "t " << t << '\n'
                   << "mu " << mu << '\n'
                   << "beta " << beta << '\n'
                   << "n_min " << n_min << '\n'
                   << "n_max " << n_max << '\n'
                   << "pole_resolution " << pole_resolution << '\n'
                   << "coefficient_tolerance " << coefficient_tolerance << '\n';
    }

    std::set<ParticleIndex> f;
    for(ParticleIndex ind = 0; ind < IndexInfo.getIndexSize(); ++ind)
        f.insert(ind);
    FieldOperatorContainer Operators(IndexInfo, HS, S, H, f);
    Operators.prepareAll(HS);
    // the default tolerance of 1e-8 would drop matrix elements
    Operators.computeAll(1e-16);

    ParticleIndex up = IndexInfo.getIndex("A", 0, LatticePresets::up);
    ParticleIndex dn = IndexInfo.getIndex("A", 0, LatticePresets::down);
    AnnihilationOperator const& C_up = Operators.getAnnihilationOperator(up);
    AnnihilationOperator const& C_dn = Operators.getAnnihilationOperator(dn);
    CreationOperator const& CX_up = Operators.getCreationOperator(up);
    CreationOperator const& CX_dn = Operators.getCreationOperator(dn);

    std::vector<Definition> channels = {{"PP", PP}, {"PH", PH}, {"xPH", xPH}};

    for(Definition const& definition : channels) {
        ThreePointSusceptibility chi(definition.channel, S, H, CX_up, C_up, CX_dn, C_dn, rho);
        chi.PoleResolution = pole_resolution;
        chi.CoefficientTolerance = coefficient_tolerance;
        chi.prepare();
        chi.compute(false, FreqVec2(), MPI_COMM_WORLD);

        // the same channel at the coarser resolution
        ThreePointSusceptibility coarse(definition.channel, S, H, CX_up, C_up, CX_dn, C_dn, rho);
        coarse.PoleResolution = coarse_resolution;
        coarse.CoefficientTolerance = coefficient_tolerance;
        coarse.prepare();
        coarse.compute(false, FreqVec2(), MPI_COMM_WORLD);

        if(rank != 0)
            continue;
        double distance = 0.0;
        std::ofstream out(definition.name + ".dat");
        out << std::setprecision(17);
        for(long n1 = n_min; n1 <= n_max; ++n1) {
            for(long n2 = n_min; n2 <= n_max; ++n2) {
                ComplexType z1 = matsubara(n1, beta);
                ComplexType z2 = matsubara(n2, beta);
                ComplexType value = chi(z1, z2);
                distance = std::max(distance, std::abs(value - coarse(z1, z2)));
                out << n1 << ' ' << n2 << ' ' << value.real() << ' ' << value.imag() << '\n';
            }
        }
        std::ofstream consistency("consistency.txt", std::ios_base::app);
        consistency << std::setprecision(17);
        consistency << definition.name << ' ' << distance << '\n';
    }

    MPI_Finalize();
    return 0;
}
