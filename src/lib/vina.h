#ifndef VINA_H
#define VINA_H

#include <chrono>
#include <iostream>
#include <string>
#include <stdlib.h>
#include <exception>
#include <vector>  // ligand paths
#include <cmath>   // for ceila
#include <boost/log/core.hpp>
#include <boost/log/trivial.hpp>
#include <boost/log/expressions.hpp>
#include <boost/program_options.hpp>
#include <boost/filesystem/fstream.hpp>
#include <boost/filesystem/exception.hpp>
#include <boost/filesystem.hpp>  // filesystem::basename
#include <boost/thread/thread.hpp>           // hardware_concurrency // FIXME rm ?
#include <boost/algorithm/string.hpp>
#include "parse_pdbqt.h"
#include "file.h"
#include "conf.h"
#include "affinity.h"
#include "model.h"
#include "common.h"
#include "cache.h"
#include "non_cache.h"
#include "quasi_newton.h"
#include "coords.h"  // add_to_output_container
#include "utils.h"
#include "scoring_function.h"
#include "precalculate.h"
#include "monte_carlo.h"
#include <memory>

#ifdef DEBUG
#    define DEBUG_PRINTF printf
#else
#    define DEBUG_PRINTF(...)
#endif


class Vina {
public:
    // Constructor
    Vina(const std::string& sf_name = "vina", int seed = 0, int verbosity = 1,
         bool no_refine = false, std::function<void(double)>* progress_callback = NULL) {
        m_verbosity = verbosity;
        m_receptor_initialized = false;
        m_ligand_initialized = false;
        m_map_initialized = false;
        m_seed = generate_seed(seed);
        m_no_refine = no_refine;
        m_progress_callback = progress_callback;
        gpu = false;
        reference_ligand_scale = 1.0;
        m_zero_guard = true;  // enable zero-guard by default
        num_reference_ligands = 0;
        reference_ligand_initialized = false;

        if (sf_name.compare("vina") == 0) {
            m_sf_choice = SF_VINA;
            set_vina_weights();
        } else if (sf_name.compare("vinardo") == 0) {
            m_sf_choice = SF_VINARDO;
            set_vinardo_weights();
        } else {
            std::cerr << "ERROR: Scoring function " << sf_name
                      << " not implemented (choices: vina or vinardo)\n";
            exit(EXIT_FAILURE);
        }
    }
    // Destructor
    ~Vina();

    int seed() { return m_seed; }
    void set_receptor(const std::string& rigid_name = std::string(),
                      const std::string& flex_name = std::string());
    void set_ligand_from_string(const std::string& ligand_string);
    void set_ligand_from_string(const std::vector<std::string>& ligand_string);
    void set_ligand_from_string_gpu(const std::vector<std::string>& ligand_string);
    void set_ligand_from_file(const std::string& ligand_name);
    void set_ligand_from_file(const std::vector<std::string>& ligand_name);
    void set_ligand_from_file_gpu(const std::vector<std::string>& ligand_name);
    void set_ligand_from_object_gpu(const std::vector<model>& ligands);
    void set_ligand_from_object(const std::vector<model>& ligands);
    // void set_ligand(OpenBabel::OBMol* mol);
    // void set_ligand(std::vector<OpenBabel::OBMol*> mol);
    // Post-docking electrostatic rescoring. The scoring function has no electrostatic term,
    // and adding one to the search is not possible without reworking the precalculated
    // tables, which are keyed by atom-type pair and so cannot express a per-atom charge.
    // Measured over 1977 crystal complexes, rescoring the retained poses with this term and
    // re-ranking moved 19 more targets to within 2 A of the deposited pose (p = 0.027). It
    // gives no benefit for library enrichment, where DUD-E-style decoys are matched to the
    // actives on net charge, so it is off unless asked for.
    void set_elec_weight(double w) { m_elec_weight = w; }
    double get_elec_weight() const { return m_elec_weight; }
    // Affinity rescoring: a model trained on measured binding constants, applied to a docked
    // pose. Needs a receptor, so it is unavailable in similarity search.
    bool load_affinity_model(const std::string& path, std::string& error);
    void set_affinity_weight(double w) { m_affinity_weight = w; }
    double get_affinity_weight() const { return m_affinity_weight; }
    bool has_affinity_model() const { return m_affinity.loaded(); }
    // Predicted pAffinity for a docked pose, or 0 when no model is loaded. The pose's own
    // docking total is the model's first feature, so it is passed in rather than recovered.
    double affinity_for_pose(const model& m, double total) const;
    double electrostatic_energy(const model& m) const;

    void set_vina_weights(double weight_gauss1 = -0.035579, double weight_gauss2 = -0.005156,
                          double weight_repulsion = 0.840245, double weight_hydrophobic = -0.035069,
                          double weight_hydrogen = -0.587439, double weight_glue = 50,
                          double weight_rot = 0.05846);
    void set_vinardo_weights(double weight_gauss1 = -0.045, double weight_repulsion = 0.8,
                             double weight_hydrophobic = -0.035, double weight_hydrogen = -0.600,
                             double weight_glue = 50, double weight_rot = 0.05846);
    std::vector<double> grid_dimensions_from_ligand(double buffer_size = 4);
    void compute_vina_maps(double center_x, double center_y, double center_z, double size_x,
                           double size_y, double size_z, double granularity = 0.5,
                           bool force_even_voxels = false);
    void load_maps(std::string maps);
    void randomize(const int max_steps = 10000);
    std::vector<double> score();
    std::vector<double> optimize(const int max_steps = 0);
    // Note: Despite the name, this function runs on CPU but launches GPU kernels for the search
    // The GPU performs Monte Carlo search, while CPU handles pre/post-processing and refinement
    void global_search_gpu(const int exhaustiveness = 8, const int n_poses = 20,
                           const double min_rmsd = 1.0, const int max_evals = 0,
                           const int max_step = 0, int num_of_ligands = 1,
                           unsigned long long seed = 181129, const int refine_step = 5,
                           const bool local_only = false, const bool create_new_stream = false);
    template <typename Config>
    void global_search_gpu(const int exhaustiveness = 8, const int n_poses = 20,
                           const double min_rmsd = 1.0, const int max_evals = 0,
                           const int max_step = 0, int num_of_ligands = 1,
                           unsigned long long seed = 181129, const int refine_step = 5,
                           const bool local_only = false){
    // Vina search (Monte-carlo and local optimization)
    // Check if ff, box and ligand were initialized
    if (!m_ligand_initialized) {
        std::cerr << "ERROR: Cannot do the global search. Ligand(s) was(ere) not initialized.\n";
        exit(EXIT_FAILURE);
    } else if (!m_map_initialized) {
        std::cerr << "ERROR: Cannot do the global search. Affinity maps were not initialized.\n";
        exit(EXIT_FAILURE);
    } else if (exhaustiveness < 1) {
        std::cerr << "ERROR: Exhaustiveness must be 1 or greater";
        exit(EXIT_FAILURE);
    }


    std::vector<output_container> poses_gpu;
    output_container poses;  // temp output_container
    std::stringstream sstm;
    rng generator(static_cast<rng::result_type>(m_seed));

    // Setup Monte-Carlo search
    monte_carlo_template mc;
    poses_gpu.resize(num_of_ligands, poses);

    // set global_steps with cutoff, maximun for the first version
    sz heuristic = 0;
    for (int i = 0; i < num_of_ligands; ++i) {
        heuristic
            = std::max(heuristic, m_model_gpu[i].num_movable_atoms()
                                      + 10 * m_model_gpu[i].get_size().num_degrees_of_freedom());
        mc.local_steps = unsigned((25 + m_model_gpu[i].num_movable_atoms()) / 3);
    }
    mc.global_steps = unsigned(70 * 3 * (50 + heuristic) / 2);  // 2 * 70 -> 8 * 20 // FIXME
    if (max_step > 0 && mc.global_steps > (unsigned)max_step) {
        mc.global_steps = (unsigned)max_step;
    }

    mc.max_evals = max_evals;
    mc.min_rmsd = min_rmsd;
    mc.num_saved_mins = n_poses;
    mc.hunt_cap = vec(10, 10, 10);
    mc.glue_weight = glue_weight();
    mc.threads_per_ligand = exhaustiveness;
    mc.num_of_ligands = num_of_ligands;
    mc.thread = exhaustiveness * num_of_ligands;
    mc.local_only = local_only;

    // Docking search
    sstm << "Performing docking (random seed: " << m_seed << ")";
    doing(sstm.str(), m_verbosity, 0);
    auto start = std::chrono::system_clock::now();

    mc.do_docking<Config>(m_model_gpu, poses_gpu, m_precalculated_byatom_gpu, m_data_list_gpu, m_grid,
           m_grid.corner1(), m_grid.corner2(), generator, m_verbosity, seed);
    auto end = std::chrono::system_clock::now();
    std::cout << "CUDA Kernel running time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << std::endl;
    done(m_verbosity, 1);
    start = std::chrono::system_clock::now();
    // Docking post-processing and rescoring
    refine_and_score_poses_gpu(poses_gpu, num_of_ligands, min_rmsd, refine_step);
    end = std::chrono::system_clock::now();
    std::cout << "poses saveing time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << std::endl;
    }
    std::string get_poses(int how_many = 9, double energy_range = 3.0);
    std::string get_poses_gpu(int ligand_id, int how_many = 9, double energy_range = 3.0);
    void enable_gpu() { gpu = true; }
    std::vector<std::vector<double> > get_poses_coordinates(int how_many = 9,
                                                            double energy_range = 3.0);
    std::vector<std::vector<double> > get_poses_energies(int how_many = 9,
                                                         double energy_range = 3.0);
    void write_pose(const std::string& output_name, const std::string& remark = std::string());
    void write_poses(const std::string& output_name, int how_many = 9,double energy_range = 3.0);
    void write_poses_gpu(const std::vector<std::string>& gpu_output_name, int how_many = 9,
                         double energy_range = 3.0);
    void write_maps(const std::string& map_prefix = "receptor",
                    const std::string& gpf_filename = "NULL",
                    const std::string& fld_filename = "NULL",
                    const std::string& receptor_filename = "NULL");
    void show_score(const std::vector<double> energies);
    void write_score(const std::vector<double> energies, const std::string input_name);
    void write_score_to_file(const std::vector<double> energies, const std::string out_dir,
                             const std::string score_file, const std::string input_name);

    // model and poses
    model m_receptor;
    model m_model;
    output_container m_poses;
    // gpu model vector and poses vector
    bool gpu;
    std::vector<model> m_model_gpu;  // list of m_model for gpu parallelism
    std::vector<output_container> m_poses_gpu;
    bool m_receptor_initialized;
    bool m_ligand_initialized;
    // scoring function
    scoring_function_choice m_sf_choice;
    flv m_weights;
    std::shared_ptr<ScoringFunction> m_scoring_function;
    precalculate_byatom m_precalculated_byatom;
    precalculate m_precalculated_sf;
    // gpu scoring function precalculated
    std::vector<precalculate_byatom> m_precalculated_byatom_gpu;
    triangular_matrix_cuda_t
        m_data_list_gpu[DefaultConfig::MAX_LIGAND_NUM];  // the pointer to precalculated output on GPU

    // maps
    cache m_grid;
    non_cache m_non_cache;
    bool m_map_initialized;
    // global search
    int m_seed;
    // others
    int m_verbosity;
    bool m_no_refine;
    std::function<void(double)>* m_progress_callback;

    std::string vina_remarks(const model& m, output_type& pose, fl lb, fl ub);
    // weight of the linear attraction (macrocycle closure) term, the last potential of the
    // Vina and Vinardo scoring functions
    fl glue_weight() const {
        return m_scoring_function->m_weights[m_scoring_function->m_num_potentials - 1];
    }
    output_container remove_redundant(const output_container& in, fl min_rmsd);
    void refine_and_score_poses_gpu(std::vector<output_container>& poses_gpu, int num_of_ligands,
                                    double min_rmsd, int refine_step);

    void set_forcefield();
    std::vector<double> score(double intramolecular_energy);
    std::vector<double> score_gpu(int i);
    std::vector<double> score_gpu(int i, double intramolecular_energy);
    std::vector<double> calculate_score(model& mdl, const precalculate_byatom& prec,
                                       double intramolecular_energy);
    std::vector<double> optimize(output_type& out, const int max_steps = 0);
    int generate_seed(const int seed = 0);

    double reference_ligand_scale;

    bool pure_docking;
    bool similarity_searching;
    bool hybrid_mode;
    double m_elec_weight = 0.0;
    double m_affinity_weight = 0.0;
    affinity_model m_affinity;
    bool m_zero_guard;  // enable zero-guard in hybrid mode (default: true)

    std::vector<model> reference_ligand_models;  // multiple reference ligands
    std::vector<std::string> reference_ligand_names;  // their file names, for messages
    size_t num_reference_ligands;                // count of reference ligands
    bool reference_ligand_initialized;

    void set_reference_ligands(const std::vector<std::string>& reference_ligand_filenames);
    void compute_ligand_maps(cache& ligand_grid, const std::vector<model>& ligand_models, const grid_dims& gd);
    void combine_grids(cache& grid, const cache& ligand_grid);
};

#endif
