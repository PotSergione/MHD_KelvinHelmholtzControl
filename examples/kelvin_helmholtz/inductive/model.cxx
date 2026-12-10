#include <bout/derivs.hxx>
#include <bout/boutcomm.hxx>
#include <bout/invert_laplace.hxx>
#include <bout/physicsmodel.hxx>
#include <bout/monitor.hxx>
#include <bout/field_factory.hxx>
#include <bout/solver.hxx>
#include <bout/globalfield.hxx>

#include <vector>
#include <fstream>
#include <cmath>
#include <memory>
#include <cstdio>
#include <string>

///////////////////////////////////////////////////////
// global variable to save the data for the python script
std::string output_dir = "data";

///////////////////////////////////////////////////////
// j_ext launches in the domain a predefined current density profile

double phi_ext(double UNUSED(delta), BoutReal X, BoutReal UNUSED(Z), BoutReal x_centre) {
  const double dx = X - x_centre;
  const double d = 0.05;
  const double scale_factor = 1.0 / (0.5 * (tanh(-2.0) - tanh(2.0)));
  return 1.0 / (2.0 * d)
         * (pow(1.0 / cosh((dx - 2.0 * d) / d), 2)
            - pow(1.0 / cosh((dx + 2.0 * d) / d), 2))
         * scale_factor;
}

/////////////////////////////////////////////////////////
class EextGenerator : public FieldGenerator {
public:
  EextGenerator() = default;

  EextGenerator(BoutReal delta_in, FieldGeneratorPtr Z, FieldGeneratorPtr X,
                std::shared_ptr<BoutReal> xpos)
      : delta(delta_in), Zgen(std::move(Z)), Xgen(std::move(X)),
        x_position_ptr(std::move(xpos)) {}

  void setXposition(std::shared_ptr<BoutReal> val_ptr) {
    x_position_ptr = std::move(val_ptr);
  }

  BoutReal generate(BoutReal x, BoutReal y, BoutReal z, BoutReal t) override {
    if (!x_position_ptr) {
      throw BoutException("phi_ext generator has null x_position_ptr");
    }
    if (!Zgen || !Xgen) {
      throw BoutException("phi_ext generator used before clone initialisation");
    }

    const BoutReal Z = Zgen->generate(x, y, z, t);
    const BoutReal X = Xgen->generate(x, y, z, t);
    return phi_ext(delta, X, Z, *x_position_ptr);
  }

  FieldGeneratorPtr clone(const std::list<FieldGeneratorPtr> args) override {
    if (args.size() != 3) {
      throw BoutException("External field expects 3 arguments (X, Z, delta)");
    }

    std::vector<FieldGeneratorPtr> argvec(args.begin(), args.end());

    FieldGeneratorPtr Xgen_new = argvec[0];
    FieldGeneratorPtr Zgen_new = argvec[1];
    FieldGeneratorPtr delta_new = argvec[2];

    const BoutReal delta_value = delta_new->generate(0.0, 0.0, 0.0, 0.0);

    return std::make_shared<EextGenerator>(delta_value, Zgen_new, Xgen_new,
                                           x_position_ptr);
  }

private:
  BoutReal delta{0.0};
  FieldGeneratorPtr Zgen{nullptr};
  FieldGeneratorPtr Xgen{nullptr};
  std::shared_ptr<BoutReal> x_position_ptr{nullptr};
};

class KH : public PhysicsModel {
private:
  // Evolving variables
  Field3D omega;
  Field3D phi;
  Field3D J;
  Field3D Apar;
  Field3D j_ext;

  // generators
  FieldGeneratorPtr psiext_gen;

  // Constants
  BoutReal Rem{0.0};
  BoutReal Re{0.0};
  BoutReal Al{0.0};

  // control variables
  BoutReal intensity{0.0};
  BoutReal next_intensity{0.0};
  BoutReal x_position{0.0};
  BoutReal m{0.0};
  BoutReal q{0.0};
  BoutReal control{0.0};

  std::shared_ptr<BoutReal> shared_x_position;
  std::shared_ptr<EextGenerator> eext_generator;

  std::unique_ptr<Laplacian> phiSolver;
  std::unique_ptr<Laplacian> AparSolver;
  bool record_evaluation = false;

protected:
  int init(bool UNUSED(restarting)) override {
    auto& options = Options::root();
    record_evaluation = options["evaluation"]["record"].withDefault(false);

    Re  = options["mhd"]["Re"].withDefault(1000);
    Rem = options["mhd"]["Rem"].withDefault(100);
    Al  = options["mhd"]["Al"].withDefault(0.1);

    x_position = options["mhd"]["x_position"].withDefault(0.5);
    shared_x_position = std::make_shared<BoutReal>(x_position);

    eext_generator = std::make_shared<EextGenerator>();
    eext_generator->setXposition(shared_x_position);

    FieldFactory::get()->addGenerator("phi_ext", eext_generator);

    FieldFactory* factory = FieldFactory::get();
    psiext_gen = factory->parse(
        options["mhd"]["psiext"]
            .doc("External current injector")
            .withDefault("0.0"),
        &options);

    j_ext = factory->create3D(psiext_gen);
    j_ext.setLocation(CELL_CENTRE);

    phiSolver  = Laplacian::create(&options["phiSolver"]);
    AparSolver = Laplacian::create(&options["AparSolver"]);

    SOLVE_FOR(omega, Apar);
    SAVE_REPEAT(phi, omega, Apar, J, intensity, m, q, control, next_intensity, j_ext);

    // Force consistent locations for all fields
    omega.setLocation(CELL_CENTRE);
    phi.setLocation(CELL_CENTRE);
    Apar.setLocation(CELL_CENTRE);
    J.setLocation(CELL_CENTRE);
    j_ext.setLocation(CELL_CENTRE);

    phi.setBoundary("dirichlet");
    Apar.setBoundary("neumann");
    J.setBoundary("dirichlet");
    j_ext.setBoundary("dirichlet");

    return 0;
  }

  int rhs(BoutReal time) override {
    mesh->communicate(Apar, omega);

    phi = phiSolver->solve(-omega);
    phi.setLocation(CELL_CENTRE);

    // Avoid Laplace(Field3D): in this setup it can enter problematic DDY / metadata paths
    J = -(D2DX2(Apar) + D2DZ2(Apar));
    J.setLocation(CELL_CENTRE);
    J.applyBoundary("dirichlet");

    j_ext.setLocation(CELL_CENTRE);
    j_ext.applyBoundary("dirichlet");

    control = m * time + q;

    mesh->communicate(phi, J, j_ext);

    ddt(omega) = - bracket(phi, omega, BRACKET_ARAKAWA)
                 + Al * bracket(Apar, J, BRACKET_ARAKAWA)
                 + (1.0 / Re) * (D2DX2(omega) + D2DZ2(omega));

    ddt(Apar) = - bracket(phi, Apar, BRACKET_ARAKAWA)
                - (1.0 / Rem) * J
                + (1.0 / Rem) * control * j_ext;

    return 0;
  }

  int outputMonitor(BoutReal simtime, int iter, int NOUT) override {
    const bool final_sample = record_evaluation && iter + 1 == NOUT;
    if (iter % 100 != 0 && !final_sample) {
      return 0;
    }

    const int rank = BoutComm::rank();
    MPI_Barrier(BoutComm::get());

    dataSaver();
    MPI_Barrier(BoutComm::get());
    if (final_sample) {
      if (rank == 0) {
        output.write("\nBOUT_CONTROL_READY step={} time={:.17g} final=1\n", iter, simtime);
        std::cout.flush();
      }
      return 0;
    }
    if (rank == 0) {
      std::cout << "\nOutput monitor, time = " << simtime
                << ", step " << iter << " of " << NOUT << " INPUT\n";
      std::cout.flush();
      std::cerr.flush();

      // m = (next_intensity - intensity) / 0.5; // 0.1 is equivalent to asking for 100 controls per episode. Better idea: 20
      // q = intensity - m * simtime;
      // intensity = next_intensity;
    }

    //if (iter != 0) {
      dataReader();
    //}

    if (rank == 0){
      m = (next_intensity - intensity) / 1.0; // 0.1 is equivalent to asking for 100 controls per episode. Better idea: 20
      q = intensity - m * simtime;
      intensity = next_intensity;
    }

    MPI_Bcast(&m, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());
    MPI_Bcast(&q, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());

    // Update shared control state seen by the generator
    *shared_x_position = x_position;

    // Rebuild external profile with current control state
    FieldFactory* factory = FieldFactory::get();
    j_ext = factory->create3D(psiext_gen, bout::globals::mesh, CELL_CENTRE, simtime);
    j_ext.setLocation(CELL_CENTRE);
    j_ext.applyBoundary("dirichlet");

    return 0;
  }

  int dataSaver() {
    mesh->communicate(omega, phi, Apar, j_ext, J);

    GlobalField3D g3d(mesh);
    g3d.gather(omega);

    GlobalField3D vyfield(mesh);
    vyfield.gather(DDZ(phi));

    if (g3d.dataIsLocal()) {
      auto& arr = g3d.getData();
      {
        const std::string tmp = output_dir + "/data.bin.tmp";
        std::ofstream outfile(tmp, std::ios::binary);
        if (arr.size() > 0) {
          outfile.write(reinterpret_cast<const char*>(&arr[0]),
                        arr.size() * sizeof(double));
        }
        outfile.close();
        std::rename(tmp.c_str(), (output_dir + "/data.bin").c_str());
      }

      auto& arr_vy = vyfield.getData();
      {
        const std::string tmp = output_dir + "/vx.bin.tmp";
        std::ofstream outfile_vy(tmp, std::ios::binary);
        if (arr_vy.size() > 0) {
          outfile_vy.write(reinterpret_cast<const char*>(&arr_vy[0]),
                           arr_vy.size() * sizeof(double));
        }
        outfile_vy.close();
        std::rename(tmp.c_str(), (output_dir + "/vx.bin").c_str());
      }
    }

    return 0;
  }

  void dataReader() {
    const int rank = BoutComm::rank();
    if (rank == 0) {
      std::cout.flush();
      std::cerr.flush();
      if (!(std::cin >> next_intensity >> x_position)) {
        std::cerr << "No input received. Keeping previous values.\n" << std::flush;
      } else {
        std::cout << "New intensity: " << next_intensity
                  << ", New position: " << x_position << "\n" << std::flush;
      }
    }
    MPI_Bcast(&next_intensity, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());
    MPI_Bcast(&x_position, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());
  }
};

int main(int argc, char** argv) {
  for (int i = 1; i < argc - 1; ++i) {
    if (std::string(argv[i]) == "-d") {
      output_dir = argv[i + 1];
    }
  }

  BoutInitialise(argc, argv);

  KH model;
  auto solver = Solver::create();
  solver->setModel(&model);
  solver->solve();

  BoutFinalise();
  return 0;
}
