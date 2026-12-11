#include <bout/derivs.hxx>         // To use DDZ()
#include <bout/boutcomm.hxx>
#include <bout/coordinates.hxx>
#include <bout/invert_laplace.hxx> // Laplacian inversion
#include <bout/physicsmodel.hxx>   // Commonly used BOUT++ components
#include <bout/monitor.hxx>
#include <bout/field_factory.hxx>
#include <bout/solver.hxx>
#include <boost/math/special_functions/ellint_1.hpp>
#include <boost/math/special_functions/ellint_2.hpp>
#include <bout/globalfield.hxx>
#include <random>
#include <vector>
#include <fstream>
#include <iomanip>
#include <limits>
#include <cmath>

#include <cstdlib>
#include <filesystem>


///////////////////////////////////////////////////////
// global variable to save the data for the python script
std::string output_dir = "data";
///////////////////////////////////////////////////////

// Function coil_greens(Rc, Zc, X, Z) added to the
// input expression parser. This calculates the magnetic flux
// due to a single-turn toroidal coil centered in xaxis at height Zc and radius R, 
// evaluated at location X,Z in the domain.
 
// Calculate A_y flux at (X,Z) due to a unit current
double coil_greens(double Rc, double Zc, double X, double Z) {

  // Computes the magnetic vector potential A [V s/m] along the orthogonal direction e_y 
  // in a cartesian cooridnate frame, for a single coil located at (Rc, Zc), with a unit current.

  // Notice how, differently from usual definitions given in spherical of cylindrical geometry,
  // we are instead using cartesian coordinates for coherence with the slab geometry of the domain.  

  double xaxis = .5; // Lx = 1, so that the domain's midipoint is at x=.5
  double dx = X - xaxis; // Distance from the axis of symmetry. 
  double absdx = abs(dx);

  if (absdx < 1e-10) { // Avoid division by zero
    dx = 1e-10; 
    absdx = 1e-10;
  }

  double k2 = 4.* absdx * Rc / (SQ(absdx + Rc) + SQ(Z-Zc));

  if (k2 < 1e-10)  k2 = 1e-10; //avoid division by zero
  if (k2 > 1.0 - 1e-10) k2 = 1.0 - 1e-10;

  double mu0 = 4 * M_PI * 1e-7; // Vacuum permeability [H/m]
  double k = sqrt(k2);


  return  mu0/(M_PI * k) * sqrt(Rc/absdx) * ((2. - k2)*boost::math::ellint_1(k) - 2.*boost::math::ellint_2(k)) * dx/absdx;//boost takes k. not k2
}


///////////////////////////////////////////////////////
class CoilGenerator : public FieldGenerator {
public:
  CoilGenerator() = default;
  
  CoilGenerator(BoutReal Rc, BoutReal Zc, FieldGeneratorPtr Z, FieldGeneratorPtr X)
    : Rc(Rc), Zc(Zc), Zgen(Z), Xgen(X) {}
  
  BoutReal generate(BoutReal x, BoutReal y, BoutReal z, BoutReal t) override {
    // Calculate X,Z location of this (x,y,z) point
    BoutReal Z = Zgen->generate(x,y,z,t);
    BoutReal X = Xgen->generate(x,y,z,t);

    return coil_greens(Rc, Zc, X, Z);
  }
  FieldGeneratorPtr clone(const std::list<FieldGeneratorPtr> args) override {
    if (args.size() != 4) {
        throw BoutException("coil_greens expects 4 arguments (Rc, Zc, xpos, zpos)");
    }
    auto argsit = args.begin();
    BoutReal Rc_new = (*argsit++)->generate(0,0,0,0);
    BoutReal Zc_new = (*argsit++)->generate(0,0,0,0);
    FieldGeneratorPtr Xgen_new = *argsit++;  // 3rd arg = mesh:xpos
    FieldGeneratorPtr Zgen_new = *argsit;    // 4th arg = mesh:zpos
    // Constructor takes (Rc, Zc, Z, X) so pass Zgen first, Xgen second
    return std::make_shared<CoilGenerator>(Rc_new, Zc_new, Zgen_new, Xgen_new);
}
private:
  BoutReal Rc, Zc;  // Coil location, fixed
  FieldGeneratorPtr Zgen, Xgen; // Location, function of x,y,z,t
};


class KH : public PhysicsModel {
private:
    // Evolving variables
    Field3D omega; /// Vorticity field, defined as omega = curl(u) = -laplacian(phi) in 2D
    Field3D phi;
    Field3D psi_ext;
    Field3D psi_ext_c;
    Field3D Bx, Bz, vx, vz;
    Field3D J, curlJB;


    // generator for the coils
    FieldGeneratorPtr psiext_gen;

    // Constants
    BoutReal Re;
    BoutReal N;

    // control variables
    BoutReal intensity        = 0.0;
    BoutReal next_intensity   = 0.0;
    BoutReal m                = 0.0;
    BoutReal q                = 0.0;
    BoutReal control          = 0.0;
    BoutReal last_update_time = -1.0;

    std::unique_ptr<Laplacian> phiSolver;
    std::ofstream control_trace;
    bool record_evaluation = false;
    bool record_lorentz = false;

protected:
  int init(bool UNUSED(restarting)) {

    // ****************** Adding the coil generator *************
    // Add a function which can be used in input expressions
    // This calculates the Greens function for a coil
    FieldFactory::get()->addGenerator("coil_greens", std::make_shared<CoilGenerator>());

    /****************** Reading options *****************/
    // Get the options
    auto& options = Options::root();

    record_evaluation = options["evaluation"]["record"].withDefault(false);
    record_lorentz = record_evaluation && options["evaluation"]["record_lorentz"].withDefault(false);
    if (record_evaluation && BoutComm::rank() == 0) {
      control_trace.exceptions(std::ios::failbit | std::ios::badbit);
      control_trace.open(output_dir + "/applied_control.csv");
      control_trace << "output_step,time,applied_amplitude"
                    << (record_lorentz ? ",interaction_parameter,curl_j_cross_b_l2" : "") << '\n'
                    << std::setprecision(std::numeric_limits<BoutReal>::max_digits10);
    }

    /****************** Dimensional Numbers *****************/
    Re            = 1000; //delta * V0 / viscosity;
    N             = 12.0; //Ha_squared/Re;

    // External flux Psiext and toroidal electric field Eext can vary in time
    // so a generator is needed which can be evaluated at each step
    FieldFactory* factory = FieldFactory::get();
    psiext_gen            = factory->parse(
                              options["mhd"]["psiext"].doc("External magnetic potential [V s/m]").withDefault("0.0"), &options);
    psi_ext = 0;
    psi_ext               = factory->create3D(psiext_gen);

    mesh->communicate(psi_ext);

    /************ Create a solver for potential ********/
    phiSolver  = Laplacian::create(&options["phiSolver"]);


    /************ Tell BOUT++ what to solve ************/
    SOLVE_FOR(omega);

    // the convention u = curl(phi) implies omega = -laplacian(phi)
    phi = phiSolver->solve(-omega);
  
    // Output phi, omega, psi, J
    SAVE_REPEAT(phi, omega, intensity, m, q, control, next_intensity, psi_ext, vx, vz);
    SAVE_REPEAT(Bx, Bz, curlJB, J);

    return 0;
  }

  int rhs(BoutReal time) {

    // Run communications
    ////////////////////////////////////////////////////////////////////////////
    mesh->communicate(omega);

    // solve for phi with free slip bcs 
    // (phi=0 at the boundaries, but no condition on the normal derivative of phi, which allows for free slip)
    //  and with dirichlet bcs for omega (which is equivalent to free slip for phi since omega = -laplacian(phi))
    phi = phiSolver->solve(-omega);
    phi.applyBoundary("dirichlet");

    ////////////////////////////////////////////////////////////////////////////
    // piecewise linear with control fed every 5 milliseconds (world time) 
    // in sim time is every 10 adm time t
    control = m * time + q;

    ///////////////////////////////////////////////////////////////////////////
    mesh->communicate(phi, psi_ext);

    /////////////////// explicitly calculate the B field and velocity from the potentials, then J and curlJB
    /////////////////// NB: the DDX/DDZ operators require rescaling if the domain is not [0,1]x[0,1], but here we are using a unit box so they can be used directly.
    psi_ext_c = control * psi_ext; // scale the external flux by the control variable
    
    Bx = -DDZ(psi_ext_c);
    Bz =  DDX(psi_ext_c);

    vx = -DDZ(phi);
    vz =  DDX(phi);
    mesh->communicate(Bx, Bz, vx, vz);

    J = Bx * vz - vx * Bz ;
    mesh->communicate(J);  
    
    //////////////// NB: this is full curl JB
    curlJB = (DDX(Bx * J) +  DDZ(Bz * J));
    mesh->communicate(curlJB);

    // Vorticity evolution
    ddt(omega) = - bracket(phi, omega, BRACKET_ARAKAWA) // advection
                + N * curlJB                           // lorentz force in the inductionless approx
                + 1/Re * Delp2(omega)                  // viscous diffusion term
                ;       

    return 0;
  }

  int outputMonitor(BoutReal simtime, int iter, int NOUT) {
      double global_squared_norm = 0.0;
      if (record_lorentz) {
          // Cartesian x-z area integral over owned physical cells, excluding guard cells.
          const auto* coords = mesh->getCoordinates();
          double local = 0.0;
          for (const auto& i : curlJB.getRegion("RGN_NOBNDRY")) {
              local += SQ(curlJB[i]) * coords->dx[i] * coords->dz[i];
          }
          MPI_Reduce(&local, &global_squared_norm, 1, MPI_DOUBLE, MPI_SUM, 0, BoutComm::get());
      }
      if (control_trace.is_open()) {
          const BoutReal applied_amplitude = m * simtime + q;
          control_trace << iter << ',' << simtime << ',' << applied_amplitude;
          if (record_lorentz) {
              control_trace << ',' << N * SQ(applied_amplitude) << ',' << std::sqrt(global_squared_norm);
          }
          control_trace << std::endl;
      }
      const bool final_sample = record_evaluation && iter + 1 == NOUT;
      if (iter % 10 != 0 && !final_sample) return 0;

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
          output.write("\nOutput monitor, time = {:e}, step {:d} of {:d} INPUT\n", simtime, iter, NOUT);
          std::cout.flush();
          std::cerr.flush();
      }

      // All ranks call dataReader() — next_intensity is broadcast inside it to all ranks
      dataReader();

      // Compute on ALL ranks identically (next_intensity and intensity are already in sync)
      m = (next_intensity - intensity) / 0.1;
      q = intensity - m * simtime;
      intensity = next_intensity;

      output.write("\nOutput monitor, time = {:e}, step {:d} of {:d} m = {:e}, q = {:e}\n", simtime, iter, NOUT, m, q);

      return 0;
  }

  int dataSaver() {
    // Make sure fields have valid guard cells before taking derivatives
    mesh->communicate(omega, phi, psi_ext);

    // Materialize the derivative into a real Field3D (no temporary passed to gather)
    Field3D dphidz = DDZ(phi);
    mesh->communicate(dphidz);

    GlobalField3D g3d(mesh);
    g3d.gather(omega);

    GlobalField3D vyfield(mesh);
    vyfield.gather(dphidz);

    if (g3d.dataIsLocal()) {
        auto &arr = g3d.getData();
        if (arr.size() > 0) {
            std::ofstream outfile(output_dir + "/data.bin", std::ios::binary);
            outfile.write(reinterpret_cast<const char*>(&arr[0]),
                          arr.size() * sizeof(double));
        }

        auto &arr_vy = vyfield.getData();
        if (arr_vy.size() > 0) {
            std::ofstream outfile_vy(output_dir + "/vx.bin", std::ios::binary);
            outfile_vy.write(reinterpret_cast<const char*>(&arr_vy[0]),
                            arr_vy.size() * sizeof(double));
        }
    }
      return 0;
  }

  void dataReader(){
      const int rank = BoutComm::rank();

      if (rank == 0) {
        std::cout.flush();
        std::cerr.flush();
        if (!(std::cin >> next_intensity)) {
          std::cerr << "Rank 0: No input received." << std::endl << std::flush;
        } else {
          std::cerr << "Rank 0: Read next_intensity = " << next_intensity << std::endl << std::flush;
        }
      }

      MPI_Barrier(BoutComm::get());
      MPI_Bcast(&next_intensity, sizeof(BoutReal), MPI_BYTE, 0, BoutComm::get());
      //std::cerr << "TRUE RANK " << rank << ": next_intensity after bcast = " << next_intensity << std::endl << std::flush;
  }
};


int main(int argc, char **argv) {
    // Parse -d argument
    for (int i = 1; i < argc - 1; ++i) {
      if (std::string(argv[i]) == "-d") {
        output_dir = argv[i + 1];
      }
    }

    BoutInitialise(argc, argv);

    MPI_Barrier(BoutComm::get());

    KH *model = new KH(); 
    auto solver = Solver::create(); 
    solver->setModel(model); 
    solver->solve(); // Run the solver

    delete model;
    BoutFinalise(); 
    return 0;
}
