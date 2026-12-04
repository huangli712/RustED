//
// Project : RustED (风荷)
// File    : tools/external/pomerol/pairing.cpp
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the normal and the anomalous single-particle Green's
//           functions of a Hubbard atom with a pairing term by Pomerol
//
// Usage: pairing --U U --mu MU --Delta DELTA --beta BETA
//        [--n-min N] [--n-max N] [--ntau N]
//
// The Hamiltonian is the one of test/GF1siteAnomalousTest.cpp,
//   U n_up n_down - mu (n_up + n_down) + Delta (c^dag_up c^dag_down + h.c.),
// the pairing term being LatticePresets::Pairing. It does not conserve
// the particle number, so that <T c c> does not vanish.
//
// Every function is the one of GreensFunction for a pair of operators,
//   F_12(t) = -<T F_1(t) F_2(0)>,
// in the files `<name>.dat` (n, Re F(i w_n), Im F(i w_n), with
// w_n = (2 n + 1) pi / beta) and `<name>_tau.dat` (k, t, Re F(t),
// Im F(t), with t = k beta / ntau; the ends hold the limits of the
// interior):
//   g_dn_dn    c_dn,      c^dag_dn   the normal function
//   f_up_dn    c_up,      c_dn       the anomalous function
//   f_dn_up    c_dn,      c_up       its negative
//   f_up_up    c_up,      c_up       zero
//   f_dn_dn    c_dn,      c_dn       zero
//   fd_up_dn   c^dag_up,  c^dag_dn   the anomalous function of the creation operators
//   fd_dn_up   c^dag_dn,  c^dag_up   its negative
//
// Every Lehmann term is kept and the energy poles are resolved at 1e-14.
// To show that the result does not depend on that resolution, every
// function is computed a second time at 1e-6 and the largest distance
// is written to consistency.txt.
//
// case.txt holds the parameters and spectrum.dat the sorted
// eigenvalues.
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

// A Green's function of a pair of operators, and its name.
struct Function {
    std::string name;
    FieldOperator const* first;
    FieldOperator const* second;
};

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = pMPI::rank(MPI_COMM_WORLD);

    std::map<std::string, std::string> parsed = options(argc, argv);
    double U = real(parsed, "--U", 1.0);
    double mu = real(parsed, "--mu", 0.4);
    double Delta = real(parsed, "--Delta", 0.1);
    double beta = real(parsed, "--beta", 10.0);
    long n_min = integer(parsed, "--n-min", -20);
    long n_max = integer(parsed, "--n-max", 32);
    long ntau = integer(parsed, "--ntau", 40);
    // every Lehmann term is kept and the energy poles are resolved
    // finely
    double pole_resolution = 1e-14;
    double coefficient_tolerance = 1e-16;
    // the coarser resolution of the consistency check
    double coarse_resolution = 1e-6;

    // The Hamiltonian of test/GF1siteAnomalousTest.cpp.
    LatticePresets::RealExpr HExpr =
        LatticePresets::CoulombS("A", U, -mu) + LatticePresets::Pairing("A", Delta);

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
        // the consistency table is written function by function: drop the one of an earlier run
        std::remove("consistency.txt");

        RealVectorType evals(H.getEigenValues());
        std::sort(evals.data(), evals.data() + evals.size());
        std::ofstream spectrum("spectrum.dat");
        spectrum << std::setprecision(17);
        for(long i = 0; i < evals.size(); ++i)
            spectrum << evals[i] << '\n';

        std::ofstream parameters("case.txt");
        parameters << std::setprecision(17);
        parameters << "U " << U << '\n'
                   << "mu " << mu << '\n'
                   << "Delta " << Delta << '\n'
                   << "beta " << beta << '\n'
                   << "n_min " << n_min << '\n'
                   << "n_max " << n_max << '\n'
                   << "ntau " << ntau << '\n'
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

    std::vector<Function> functions = {
        {"g_dn_dn", &C_dn, &CX_dn}, {"f_up_dn", &C_up, &C_dn},
        {"f_dn_up", &C_dn, &C_up},   {"f_up_up", &C_up, &C_up},
        {"f_dn_dn", &C_dn, &C_dn},   {"fd_up_dn", &CX_up, &CX_dn},
        {"fd_dn_up", &CX_dn, &CX_up},
    };

    for(Function const& function : functions) {
        GreensFunction F(S, H, *function.first, *function.second, rho);
        F.PoleResolution = pole_resolution;
        F.CoefficientTolerance = coefficient_tolerance;
        F.prepare();
        F.compute();

        // the same function at the coarser resolution
        GreensFunction coarse(S, H, *function.first, *function.second, rho);
        coarse.PoleResolution = coarse_resolution;
        coarse.CoefficientTolerance = coefficient_tolerance;
        coarse.prepare();
        coarse.compute();

        if(rank != 0)
            continue;
        double distance = 0.0;
        std::ofstream imfreq(function.name + ".dat");
        imfreq << std::setprecision(17);
        for(long n = n_min; n <= n_max; ++n) {
            ComplexType z = matsubara(n, beta);
            ComplexType value = F(z);
            distance = std::max(distance, std::abs(value - coarse(z)));
            imfreq << n << ' ' << value.real() << ' ' << value.imag() << '\n';
        }
        std::ofstream itau(function.name + "_tau.dat");
        itau << std::setprecision(17);
        for(long k = 0; k <= ntau; ++k) {
            double tau = beta * k / ntau;
            ComplexType value = F.of_tau(tau);
            distance = std::max(distance, std::abs(value - coarse.of_tau(tau)));
            itau << k << ' ' << tau << ' ' << value.real() << ' ' << value.imag() << '\n';
        }
        std::ofstream consistency("consistency.txt", std::ios_base::app);
        consistency << std::setprecision(17);
        consistency << function.name << ' ' << distance << '\n';
    }

    MPI_Finalize();
    return 0;
}
