//
// Project : RustED (风荷)
// File    : tools/external/pomerol/gw_imfreq.cpp
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Matsubara and retarded Green's functions of a periodic
//           Hubbard cluster by Pomerol, with every Lehmann term kept
//
// Usage: gw_imfreq --x X --y Y [--t T] [--tp TP] [--U U] [--mu MU]
//        --beta BETA [--eta ETA] [--n-min N] [--n-max N]
//        [--omega-max D] [--omega-step S]
//
// The Hamiltonian is the one of prog/hubbard2d_model.hpp: U n_up n_down
// - mu (n_up + n_down) on every site and -t (c^dag_i c_j + h.c.) on
// every oriented pair of nearest neighbours of the periodic cluster,
// so that each bond of a 2x2 cluster appears twice. The example
// programs merge the Lehmann terms closer than 1e-8 and drop the
// residues below 1e-8; here every term is kept, so that the tables are
// exact up to the roundoff.
//
// Written to the working directory: case.txt (the parameters),
// spectrum.dat (the sorted eigenvalues) and, per channel,
// gw_imfreq_<a>_<b>.dat (n, Re G, Im G at i omega_n) and
// gw_refreq_<a>_<b>.dat (omega, Re G^R, Im G^R at omega + i eta). The
// channels are (S0, S_x) with the spin down, over the first row.

#include <pomerol.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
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

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = pMPI::rank(MPI_COMM_WORLD);

    std::map<std::string, std::string> parsed = options(argc, argv);
    size_t size_x = static_cast<size_t>(integer(parsed, "--x", 2));
    size_t size_y = static_cast<size_t>(integer(parsed, "--y", 2));
    double t = real(parsed, "--t", 1.0);
    double tp = real(parsed, "--tp", 0.0);
    double U = real(parsed, "--U", 10.0);
    double beta = real(parsed, "--beta", 1.0);
    double eta = real(parsed, "--eta", 0.05);
    double omega_max = real(parsed, "--omega-max", 6.0);
    double omega_step = real(parsed, "--omega-step", 0.05);
    long n_min = integer(parsed, "--n-min", -20);
    long n_max = integer(parsed, "--n-max", 32);
    // the default of prog/hubbard2d_model.hpp is U/2
    double mu = parsed.count("--mu") != 0 ? real(parsed, "--mu", 0.0) : U / 2;

    size_t L = size_x * size_y;
    std::vector<std::string> names(L);
    for(size_t i = 0; i < L; ++i)
        names[i] = "S" + std::to_string(i);

    LatticePresets::RealExpr HExpr;
    for(size_t i = 0; i < L; ++i)
        HExpr += LatticePresets::CoulombS(names[i], U, -mu);
    for(size_t y = 0; y < size_y; ++y) {
        for(size_t x = 0; x < size_x; ++x) {
            size_t pos = y * size_x + x;
            if(size_x > 1) {
                size_t right = y * size_x + (x + 1) % size_x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[right]),
                                                 std::max(names[pos], names[right]),
                                                 -t);
            }
            if(size_y > 1) {
                size_t up = ((y + 1) % size_y) * size_x + x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[up]),
                                                 std::max(names[pos], names[up]),
                                                 -t);
            }
            if(std::abs(tp) > 1e-10 && size_x > 1 && size_y > 1) {
                size_t right = ((y + 1) % size_y) * size_x + (x + 1) % size_x;
                size_t left = ((y + size_y - 1) % size_y) * size_x + (x + 1) % size_x;
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[right]),
                                                 std::max(names[pos], names[right]),
                                                 tp);
                HExpr += LatticePresets::Hopping(std::min(names[pos], names[left]),
                                                 std::max(names[pos], names[left]),
                                                 tp);
            }
        }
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

    // the spin-down modes of the first row
    std::set<ParticleIndex> f;
    std::vector<ParticleIndex> row;
    for(size_t x = 0; x < size_x; ++x) {
        ParticleIndex ind = IndexInfo.getIndex(names[x], 0, LatticePresets::down);
        f.insert(ind);
        row.push_back(ind);
    }
    FieldOperatorContainer Operators(IndexInfo, HS, S, H, f);
    Operators.prepareAll(HS);
    // the default tolerance of 1e-8 would drop matrix elements
    Operators.computeAll(1e-16);

    if(rank == 0) {
        RealVectorType evals(H.getEigenValues());
        std::sort(evals.data(), evals.data() + evals.size());
        std::ofstream spectrum("spectrum.dat");
        spectrum << std::setprecision(17);
        for(long i = 0; i < evals.size(); ++i)
            spectrum << evals[i] << '\n';

        std::ofstream parameters("case.txt");
        parameters << std::setprecision(17);
        parameters << "size_x " << size_x << '\n'
                   << "size_y " << size_y << '\n'
                   << "t " << t << '\n'
                   << "tp " << tp << '\n'
                   << "U " << U << '\n'
                   << "mu " << mu << '\n'
                   << "beta " << beta << '\n'
                   << "eta " << eta << '\n';
    }

    for(size_t x = 0; x < size_x; ++x) {
        GreensFunction GF(S,
                          H,
                          Operators.getAnnihilationOperator(row[0]),
                          Operators.getCreationOperator(row[x]),
                          rho);
        // the defaults of 1e-8 are the tolerances of the example programs
        GF.PoleResolution = 1e-14;
        GF.CoefficientTolerance = 1e-16;
        GF.prepare();
        GF.compute();
        if(rank != 0)
            continue;

        std::ostringstream imfreq_name;
        imfreq_name << "gw_imfreq_" << row[0] << '_' << row[x] << ".dat";
        std::ofstream imfreq(imfreq_name.str().c_str());
        imfreq << std::setprecision(17);
        for(long n = n_min; n <= n_max; ++n) {
            ComplexType z(0.0, M_PI / beta * (2.0 * n + 1.0));
            ComplexType g = GF(z);
            imfreq << n << ' ' << g.real() << ' ' << g.imag() << '\n';
        }

        std::ostringstream refreq_name;
        refreq_name << "gw_refreq_" << row[0] << '_' << row[x] << ".dat";
        std::ofstream refreq(refreq_name.str().c_str());
        refreq << std::setprecision(17);
        long count = std::lround(2 * omega_max / omega_step);
        for(long k = 0; k <= count; ++k) {
            double omega = -omega_max + k * omega_step;
            ComplexType g = GF(ComplexType(omega, eta));
            refreq << omega << ' ' << g.real() << ' ' << g.imag() << '\n';
        }
    }

    MPI_Finalize();
    return 0;
}
