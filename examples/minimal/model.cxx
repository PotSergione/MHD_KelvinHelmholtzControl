#include <bout/derivs.hxx>
#include <bout/globalfield.hxx>
#include <bout/physicsmodel.hxx>
#include <bout/solver.hxx>

#include <bout_control/control_interface.hxx>

#include <string>

std::string output_directory = "data";

class ControlledDecay : public PhysicsModel {
private:
  Field3D u;
  BoutReal control{0.0};

protected:
  int init(bool UNUSED(restarting)) override {
    SOLVE_FOR(u);
    SAVE_REPEAT(u, control);
    return 0;
  }

  int rhs(BoutReal UNUSED(time)) override {
    mesh->communicate(u);
    ddt(u) = 0.01 * (D2DX2(u) + D2DZ2(u)) - control * u;
    return 0;
  }

  int outputMonitor(BoutReal time, int iteration, int UNUSED(nout)) override {
    if (iteration != 0 && iteration % 10 != 0) {
      return 0;
    }
    mesh->communicate(u);
    GlobalField3D gathered(mesh);
    gathered.gather(u);
    if (gathered.dataIsLocal()) {
      bout_control::write_binary_atomic(output_directory + "/observation.bin",
                                        gathered.getData());
    }
    bout_control::barrier();
    bout_control::announce_ready(iteration, time);
    if (!bout_control::read_action(control)) {
      return 1;
    }
    return 0;
  }
};

int main(int argc, char** argv) {
  for (int index = 1; index < argc - 1; ++index) {
    if (std::string(argv[index]) == "-d") {
      output_directory = argv[index + 1];
    }
  }
  BoutInitialise(argc, argv);
  ControlledDecay model;
  auto solver = Solver::create();
  solver->setModel(&model);
  solver->solve();
  BoutFinalise();
  return 0;
}
