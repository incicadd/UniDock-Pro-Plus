#include <cstdlib>
#include "common.cuh"
#include "curand_kernel.h"
#include "kernel.h"
#include "cuda_memory.hpp"
#include "types.cuh"
#include "math.h"
#include "warp_ops.cuh"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
/* Original Include files */
#include "cache.h"
#include "coords.h"
#include "model.h"
#include "monte_carlo.h"
#include "mutate.h"
#include "precalculate.h"
#include "quasi_newton.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

// The fixed-size GPU structs are chosen per size group (SmallConfig .. MaxConfig). Exceeding one
// of their limits writes past the end of a struct and corrupts the heap, which only shows up as a
// crash much later, so the limits are checked in every build: assert() is compiled out here
// (NDEBUG), and some of the checks used DefaultConfig's larger limits instead of the group's.
// True (after a warning) when the value does not fit, so that the caller can drop the one ligand
// rather than lose a run over millions of them. The warning names the file and line because the
// limit that was hit says more about where the ligand went wrong than the ligand itself does.
#define UDP_LIMIT_EXCEEDED(value, limit, what)                                                 \
    ((value) <= (limit)                                                                        \
         ? false                                                                               \
         : (std::cerr << "WARNING: skipping a ligand: " << (what) << ' ' << (value)            \
                      << " exceeds the limit " << (limit) << " of its ligand size group ("     \
                      << __FILE__ << ':' << __LINE__ << "). Please report this ligand.\n",     \
            true))

namespace cg = cooperative_groups;

template <typename Config>
std::vector<output_type> cuda_to_vina(output_type_cuda_t_<Config> results_ptr[],
                                      int thread);

/* Below is monte-carlo kernel, based on kernel.cl*/
template<typename Config>
__device__ __forceinline__ void get_heavy_atom_movable_coords(output_type_cuda_t_<Config> *tmp,
                                                              const m_cuda_t_<Config> *m_cuda_gpu) {
    int counter = 0;
    for (int i = 0; i < m_cuda_gpu->m_num_movable_atoms; i++) {
        if (m_cuda_gpu->atoms[i].types[0] != EL_TYPE_H) {
            for (int j = 0; j < 3; j++) tmp->coords[counter][j] = m_cuda_gpu->m_coords.coords[i][j];
            counter++;
        } else {
            // DEBUG_PRINTF("\n P2: removed H atom coords in
            // get_heavy_atom_movable_coords()!");
        }
    }
    /* assign 0 for others */
    for (int i = counter; i < Config::MAX_NUM_OF_ATOMS_; i++) {
        for (int j = 0; j < 3; j++) tmp->coords[i][j] = 0;
    }
}

__device__ __forceinline__ float generate_n(const float *pi_map, const int step) {
    return fabs(pi_map[step]) / M_PI_F;
}

__device__ __forceinline__ bool metropolis_accept(float old_f, float new_f, float temperature,
                                                  float n) {
    if (new_f < old_f) return true;
    const float acceptance_probability = exp((old_f - new_f) / temperature);
    return n < acceptance_probability;
}

__device__ __forceinline__ void write_back(output_type_cuda_t *results,
                                           const output_type_cuda_t *best_out) {
    memcpy(results->position, best_out->position, 3 * sizeof(float));
    memcpy(results->orientation, best_out->orientation, 4 * sizeof(float));
    memcpy(results->lig_torsion, best_out->lig_torsion,
           DefaultConfig::MAX_NUM_OF_LIG_TORSION * sizeof(float));
    memcpy(results->flex_torsion, best_out->flex_torsion,
           DefaultConfig::MAX_NUM_OF_FLEX_TORSION * sizeof(float));
    results->lig_torsion_size = best_out->lig_torsion_size;
    results->e = best_out->e;
    memcpy(results->coords, best_out->coords,
           DefaultConfig::MAX_NUM_OF_ATOMS * 3 * sizeof(float));
}
// MAX_THREADS_PER_BLOCK and MIN_BLOCKS_PER_MP should be adjusted according to
// the profiling results
#define MAX_THREADS_PER_BLOCK 128
#define MIN_BLOCKS_PER_MP 16
// Directional hydrogen-bond energy between one pose and the rigid receptor.
//
// Vina's own H-bond term is non-directional: a ramp in donor-acceptor surface distance that
// pays a pose for a close pair even when the hydrogen points away. This adds the angle. For
// every polar hydrogen H on a donor heavy atom D and every acceptor A in range,
//
//     contribution = f(d(H,A)) * g(angle D-H...A)
//     f = 1 below D_GOOD, falling linearly to 0 at D_BAD
//     g = 0 below 100 degrees, rising to 1 at 180
//
// counted for the ligand's donors against receptor acceptors and for receptor donors against
// the ligand's acceptors. The result is negative (favourable) and scaled by the caller.
//
// This cannot live in the precomputed grids: cache::populate_no_bias fills one grid per atom
// type by probing each point, so a grid value is a function of atom type and position with no
// orientation argument. Hence an off-grid evaluation against the receptor's polar atoms.
#define UDP_HB_D_GOOD 2.0f
#define UDP_HB_D_BAD 2.6f
#define UDP_HB_COS_MIN (-0.17364818f)   // cos(100 degrees)

template <typename Config>
__device__ __forceinline__ float udp_hb_pair(const float *h, const float *d, const float *a) {
    const float ax = a[0] - h[0], ay = a[1] - h[1], az = a[2] - h[2];
    const float r2 = ax * ax + ay * ay + az * az;
    if (r2 >= UDP_HB_D_BAD * UDP_HB_D_BAD) return 0.0f;
    const float r = sqrtf(r2);
    const float f = (r <= UDP_HB_D_GOOD) ? 1.0f
                                         : (UDP_HB_D_BAD - r) / (UDP_HB_D_BAD - UDP_HB_D_GOOD);
    const float dx = d[0] - h[0], dy = d[1] - h[1], dz = d[2] - h[2];
    const float n1 = sqrtf(dx * dx + dy * dy + dz * dz);
    if (n1 < 1e-6f || r < 1e-6f) return 0.0f;
    const float c = (dx * ax + dy * ay + dz * az) / (n1 * r);   // cos of D-H-A
    if (c > UDP_HB_COS_MIN) return 0.0f;
    const float g = (UDP_HB_COS_MIN - c) / (UDP_HB_COS_MIN + 1.0f);
    return f * g;
}

template <unsigned TileSize, typename Config>
__device__ float hbond_dir_energy_warp(cg::thread_block_tile<TileSize> &tile,
                                       const m_cuda_t_<Config> *m, const hb_cuda_t_<Config> *hb) {
    float acc = 0.0f;
    const int natoms = m->m_num_movable_atoms;

    // Ligand polar hydrogens against receptor acceptors. The donor heavy atom is the nearest
    // one within a bond length; the ligand is small enough that the scan is cheap.
    for (int i = tile.thread_rank(); i < natoms; i += tile.num_threads()) {
        if (m->atoms[i].types[1] != 12 /* AD_TYPE_HD */) continue;
        const float *h = m->m_coords.coords[i];
        int donor = -1;
        float best = 1.3f * 1.3f;
        for (int j = 0; j < natoms; ++j) {
            const int adj = m->atoms[j].types[1];
            if (adj != 2 && adj != 3 && adj != 5 && adj != 9 && adj != 10 && adj != 11) continue;
            const float *q = m->m_coords.coords[j];
            const float dx = q[0] - h[0], dy = q[1] - h[1], dz = q[2] - h[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best) { best = d2; donor = j; }
        }
        if (donor < 0) continue;
        for (int k = 0; k < hb->n_acc; ++k)
            acc += udp_hb_pair<Config>(h, m->m_coords.coords[donor], hb->acc[k]);
    }

    // Receptor polar hydrogens against ligand acceptors.
    for (int i = tile.thread_rank(); i < natoms; i += tile.num_threads()) {
        const int ad = m->atoms[i].types[1];
        if (ad != 9 && ad != 10 && ad != 11) continue;   // NA, OA, SA
        const float *a = m->m_coords.coords[i];
        for (int k = 0; k < hb->n_don; ++k)
            acc += udp_hb_pair<Config>(hb->don_h[k], hb->don_d[k], a);
    }

    acc = cg::reduce(tile, acc, cg::plus<float>());
    return -acc;   // favourable interactions lower the energy
}

template <typename Config = DefaultConfig, unsigned TileSize = 32>
__global__ __launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_BLOCKS_PER_MP) void kernel(
    m_cuda_t_<Config> *m_cuda_global, ig_cuda_t_<Config> *ig_cuda_gpu, p_cuda_t_<Config> *p_cuda_gpu,
    float *rand_molec_struc_gpu, int bfgs_max_steps, float mutation_amplitude,
    curandStatePhilox4_32_10_t *states, unsigned long long seed, float epsilon_fl,
    float *hunt_cap_gpu, float *authentic_v_gpu, output_type_cuda_t_<Config> *results,
    output_type_cuda_t_<Config> *output_aux, change_cuda_t_<Config> *change_aux, pot_cuda_t_<Config> *pot_aux,
    matrix_d_<Config> *h_cuda_gpu, m_cuda_t_<Config> *m_cuda_gpu, int search_depth, int num_of_ligands,
    int threads_per_ligand, const hb_cuda_t_<Config> *hb_gpu, float hb_weight) {
    int bid = blockIdx.x, tid = threadIdx.x;
    int pose_id = (bid * blockDim.x + tid) / TileSize;
    if (m_cuda_global[pose_id / threads_per_ligand].m_num_movable_atoms == -1) {
        return;
    }

    auto tb = cg::this_thread_block();
    cg::thread_block_tile<TileSize> tile = cg::tiled_partition<TileSize>(tb);

    float best_e = INFINITY;
    output_type_cuda_t_<Config> &tmp = output_aux[pose_id * 5];
    output_type_cuda_t_<Config> &best_out = output_aux[pose_id * 5 + 1];
    output_type_cuda_t_<Config> &candidate = output_aux[pose_id * 5 + 2];
    output_type_cuda_t_<Config> &x_new = output_aux[pose_id * 5 + 3];
    output_type_cuda_t_<Config> &x_orig = output_aux[pose_id * 5 + 4];

    change_cuda_t_<Config> &g = change_aux[pose_id * 6];
    change_cuda_t_<Config> &tmp1 = change_aux[pose_id * 6 + 1];
    change_cuda_t_<Config> &tmp2 = change_aux[pose_id * 6 + 2];
    change_cuda_t_<Config> &tmp3 = change_aux[pose_id * 6 + 3];
    change_cuda_t_<Config> &tmp4 = change_aux[pose_id * 6 + 4];
    change_cuda_t_<Config> &tmp5 = change_aux[pose_id * 6 + 5];

    if (pose_id < num_of_ligands * threads_per_ligand) {
        output_type_cuda_init_warp<TileSize, Config>(
            tile, &tmp, rand_molec_struc_gpu + pose_id * (Config::SIZE_OF_MOLEC_STRUC_ / sizeof(float)));

        m_cuda_init_with_m_cuda_warp<TileSize, Config>(tile, &m_cuda_global[pose_id / threads_per_ligand],
                                     &m_cuda_gpu[pose_id]);

        if (tile.thread_rank() == 0) {
            curand_init(seed, pose_id, 0, &states[pose_id]);
            g.lig_torsion_size = tmp.lig_torsion_size;
        }
        tile.sync();

        if (false) {
            ig_cuda_gpu += pose_id / threads_per_ligand;
        }

        pot_aux += pose_id;
        p_cuda_gpu += pose_id / threads_per_ligand;

        // BFGS
        for (int step = 0; step < search_depth; step++) {
            output_type_cuda_init_with_output_warp<TileSize,Config>(tile, &candidate, &tmp);

            if (tile.thread_rank() == 0)
                mutate_conf_cuda<Config>(bfgs_max_steps, &candidate, &states[pose_id],
                                 m_cuda_gpu[pose_id].ligand.begin, m_cuda_gpu[pose_id].ligand.end,
                                 m_cuda_gpu[pose_id].atoms, &m_cuda_gpu[pose_id].m_coords,
                                 m_cuda_gpu[pose_id].ligand.rigid.origin[0], epsilon_fl,
                                 mutation_amplitude);
            tile.sync();

            bfgs_warp<TileSize,Config>(tile, &candidate, &x_new, &x_orig, &g, &tmp1, &tmp2, &tmp3, &tmp4, &tmp5,
                      &h_cuda_gpu[pose_id], &m_cuda_gpu[pose_id], p_cuda_gpu, ig_cuda_gpu, pot_aux,
                      hunt_cap_gpu, epsilon_fl, bfgs_max_steps);

            // The directional H-bond term enters the acceptance and the best-pose choice but
            // not the BFGS gradient. Over 101 targets that turns out to change nothing:
            // BEDROC 0.218 at weight 0.25 against 0.220 unsteered, better on 50 targets and
            // worse on 51. Rescoring the finished poses with the same term is worth +0.015,
            // and rescoring the steered poses is worth no more than rescoring the unsteered
            // ones (0.233 against 0.235).
            //
            // The reason looks structural rather than a matter of weight. Whatever the
            // Metropolis step accepts, BFGS re-minimises to the same local optima, so the set
            // of poses generated is essentially unchanged and acceptance only reshuffles the
            // path between minima the gradient already fixes. Changing which poses are found
            // needs the term in the gradient; until then this switch is for experiments.
            float cand_hb = 0.0f, tmp_hb = 0.0f;
            if (hb_weight != 0.0f) {
                set<Config>(&candidate, &m_cuda_gpu[pose_id].ligand.rigid,
                            &m_cuda_gpu[pose_id].m_coords, m_cuda_gpu[pose_id].atoms,
                            m_cuda_gpu[pose_id].m_num_movable_atoms, epsilon_fl);
                tile.sync();
                cand_hb = hb_weight
                          * hbond_dir_energy_warp<TileSize, Config>(tile, &m_cuda_gpu[pose_id], hb_gpu);
                set<Config>(&tmp, &m_cuda_gpu[pose_id].ligand.rigid,
                            &m_cuda_gpu[pose_id].m_coords, m_cuda_gpu[pose_id].atoms,
                            m_cuda_gpu[pose_id].m_num_movable_atoms, epsilon_fl);
                tile.sync();
                tmp_hb = hb_weight
                         * hbond_dir_energy_warp<TileSize, Config>(tile, &m_cuda_gpu[pose_id], hb_gpu);
            }

            bool accepted;
            if (tile.thread_rank() == 0) {
                // n ~ U[0,1]
                float n = curand_uniform(&states[pose_id]);
                accepted = metropolis_accept(tmp.e + tmp_hb, candidate.e + cand_hb, 1.2, n);
            }
            accepted = tile.shfl(accepted, 0);

            if (step == 0 || accepted) {
                output_type_cuda_init_with_output_warp<TileSize,Config>(tile, &tmp, &candidate);

                if (tile.thread_rank() == 0) {
                    set<Config>(&tmp, &m_cuda_gpu[pose_id].ligand.rigid, &m_cuda_gpu[pose_id].m_coords,
                        m_cuda_gpu[pose_id].atoms, m_cuda_gpu[pose_id].m_num_movable_atoms,
                        epsilon_fl);
                }
                tile.sync();

                if (tmp.e + cand_hb < best_e) {
                    bfgs_warp<TileSize,Config>(tile, &tmp, &x_new, &x_orig, &g, &tmp1, &tmp2, &tmp3, &tmp4, &tmp5,
                              &h_cuda_gpu[pose_id], &m_cuda_gpu[pose_id], p_cuda_gpu, ig_cuda_gpu,
                              pot_aux, authentic_v_gpu, epsilon_fl, bfgs_max_steps);

                    // set
                    if (tmp.e + cand_hb < best_e) {
                        if (tile.thread_rank() == 0)
                            set<Config>(&tmp, &m_cuda_gpu[pose_id].ligand.rigid,
                                &m_cuda_gpu[pose_id].m_coords, m_cuda_gpu[pose_id].atoms,
                                m_cuda_gpu[pose_id].m_num_movable_atoms, epsilon_fl);
                        tile.sync();

                        output_type_cuda_init_with_output_warp<TileSize,Config>(tile, &best_out, &tmp);

                        if (tile.thread_rank() == 0) {
                            get_heavy_atom_movable_coords<Config>(&best_out,
                                                          &m_cuda_gpu[pose_id]);  // get coords
                        }
                        tile.sync();

                        best_e = tmp.e + cand_hb;
                    }
                }
            }
        }
        // write the best conformation back to CPU // FIX?? should add more
        write_back_warp<TileSize,Config>(tile, results + pose_id, &best_out);
    }
}
/* Above based on kernel.cl */

__host__ void monte_carlo::mc_stream(
    std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
    monte_carlo_template helper;
    helper.max_evals = max_evals;
    helper.global_steps = global_steps;
    helper.temperature = temperature;
    helper.hunt_cap = hunt_cap;
    helper.min_rmsd = min_rmsd;
    helper.num_saved_mins = num_saved_mins;
    helper.mutation_amplitude = mutation_amplitude;
    helper.local_steps = local_steps;
    helper.threads_per_ligand = threads_per_ligand;
    helper.num_of_ligands = num_of_ligands;
    helper.local_only = local_only;
    helper.thread = thread;
    helper.glue_weight = glue_weight;
    helper.run_search<DefaultConfig>(m_gpu, out_gpu, p_gpu, m_data_list_gpu,
                                     ig, corner1, corner2, generator, verbosity, seed);
}

/* Below based on monte-carlo.cpp */

// #ifdef ENABLE_CUDA

template <typename Config>
std::vector<output_type> cuda_to_vina(output_type_cuda_t_<Config> results_ptr[],
                                      int thread) {
    std::vector<output_type> results_vina;
    for (int i = 0; i < thread; ++i) {
        output_type_cuda_t_<Config> results = results_ptr[i];
        conf tmp_c;
        tmp_c.ligands.resize(1);
        for (int j = 0; j < 3; j++) tmp_c.ligands[0].rigid.position[j] = results.position[j];
        qt q(results.orientation[0], results.orientation[1], results.orientation[2],
             results.orientation[3]);
        tmp_c.ligands[0].rigid.orientation = q;
        output_type tmp_vina(tmp_c, results.e);
        for (int j = 0; j < results.lig_torsion_size; j++)
            tmp_vina.c.ligands[0].torsions.push_back(results.lig_torsion[j]);
        for (int j = 0; j < Config::MAX_NUM_OF_ATOMS_; j++) {
            vec v_tmp(results.coords[j][0], results.coords[j][1], results.coords[j][2]);
            if (v_tmp[0] * v_tmp[1] * v_tmp[2] != 0) tmp_vina.coords.push_back(v_tmp);
        }
        results_vina.push_back(tmp_vina);
    }
    return results_vina;
}
__host__ void monte_carlo::operator()(
    std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
    monte_carlo_template helper;
    helper.max_evals = max_evals;
    helper.global_steps = global_steps;
    helper.temperature = temperature;
    helper.hunt_cap = hunt_cap;
    helper.min_rmsd = min_rmsd;
    helper.num_saved_mins = num_saved_mins;
    helper.mutation_amplitude = mutation_amplitude;
    helper.local_steps = local_steps;
    helper.threads_per_ligand = threads_per_ligand;
    helper.num_of_ligands = num_of_ligands;
    helper.local_only = local_only;
    helper.thread = thread;
    helper.glue_weight = glue_weight;
    helper.run_search<DefaultConfig>(m_gpu, out_gpu, p_gpu, m_data_list_gpu,
                                     ig, corner1, corner2, generator, verbosity, seed);
}

bool metropolis_accept(fl old_f, fl new_f, fl temperature, rng &generator) {
    if (new_f < old_f) return true;
    const fl acceptance_probability = std::exp((old_f - new_f) / temperature);
    return random_fl(0, 1, generator) < acceptance_probability;
}

__host__ void monte_carlo::operator()(model &m, output_container &out, const precalculate_byatom &p,
                                      const igrid &ig, const vec &corner1, const vec &corner2,
                                      rng &generator) const {
    int evalcount = 0;
    vec authentic_v(1000, 1000,
                    1000);  // FIXME? this is here to avoid max_fl/max_fl
    conf_size s = m.get_size();
    change g(s);
    output_type tmp(s, 0);
    tmp.c.randomize(corner1, corner2, generator);
    fl best_e = max_fl;
    quasi_newton quasi_newton_par;
    quasi_newton_par.max_steps = local_steps;
    VINA_U_FOR(step, global_steps) {
        // if(increment_me)
        // 	++(*increment_me);
        if ((max_evals > 0) & (evalcount > max_evals)) break;
        output_type candidate = tmp;
        mutate_conf(candidate.c, m, mutation_amplitude, generator);
        quasi_newton_par(m, p, ig, candidate, g, hunt_cap, evalcount);
        if (step == 0 || metropolis_accept(tmp.e, candidate.e, temperature, generator)) {
            tmp = candidate;

            m.set(tmp.c);  // FIXME? useless?

            // FIXME only for very promising ones
            if (tmp.e < best_e || out.size() < num_saved_mins) {
                quasi_newton_par(m, p, ig, tmp, g, authentic_v, evalcount);
                m.set(tmp.c);  // FIXME? useless?
                tmp.coords = m.get_heavy_atom_movable_coords();
                add_to_output_container(out, tmp, min_rmsd,
                                        num_saved_mins);  // 20 - max size
                if (tmp.e < best_e) best_e = tmp.e;
            }
        }
    }
    VINA_CHECK(!out.empty());
    VINA_CHECK(out.front().e <= out.back().e);  // make sure the sorting worked in the correct order
                                      }
__host__ void monte_carlo_template::operator()(model &m, output_container &out, const precalculate_byatom &p,
                                      const igrid &ig, const vec &corner1, const vec &corner2,
                                      rng &generator) const {
    int evalcount = 0;
    vec authentic_v(1000, 1000,
                    1000);  // FIXME? this is here to avoid max_fl/max_fl
    conf_size s = m.get_size();
    change g(s);
    output_type tmp(s, 0);
    tmp.c.randomize(corner1, corner2, generator);
    fl best_e = max_fl;
    quasi_newton quasi_newton_par;
    quasi_newton_par.max_steps = local_steps;
    VINA_U_FOR(step, global_steps) {
        // if(increment_me)
        // 	++(*increment_me);
        if ((max_evals > 0) & (evalcount > max_evals)) break;
        output_type candidate = tmp;
        mutate_conf(candidate.c, m, mutation_amplitude, generator);
        quasi_newton_par(m, p, ig, candidate, g, hunt_cap, evalcount);
        if (step == 0 || metropolis_accept(tmp.e, candidate.e, temperature, generator)) {
            tmp = candidate;

            m.set(tmp.c);  // FIXME? useless?

            // FIXME only for very promising ones
            if (tmp.e < best_e || out.size() < num_saved_mins) {
                quasi_newton_par(m, p, ig, tmp, g, authentic_v, evalcount);
                m.set(tmp.c);  // FIXME? useless?
                tmp.coords = m.get_heavy_atom_movable_coords();
                add_to_output_container(out, tmp, min_rmsd,
                                        num_saved_mins);  // 20 - max size
                if (tmp.e < best_e) best_e = tmp.e;
            }
        }
    }
    VINA_CHECK(!out.empty());
    VINA_CHECK(out.front().e <= out.back().e);  // make sure the sorting worked in the correct order
                                      }
template <typename Config>
__host__ void monte_carlo_template::run_search<Config>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
    /* Definitions from vina1.2 */
    DEBUG_PRINTF("entering CUDA monte_carlo search\n");  // debug
    // DEBUG_PRINTF("out[0].coords.size:%d",out_gpu[0][0].coords.size());
    vec authentic_v(1000, 1000,
                    1000);  // FIXME? this is here to avoid max_fl/max_fl

    quasi_newton quasi_newton_par;
    const int quasi_newton_par_max_steps = local_steps;  // no need to decrease step

    /* Allocate CPU memory and define new data structure */
    DEBUG_PRINTF("Allocating CPU memory\n");  // debug
    m_cuda_t_<Config> *m_cuda;
    checkCUDA(cudaMallocHost(&m_cuda, sizeof(m_cuda_t_<Config>)));

    output_type_cuda_t_<Config> *rand_molec_struc_tmp;
    checkCUDA(cudaMallocHost(&rand_molec_struc_tmp, sizeof(output_type_cuda_t_<Config>)));

    // Every pose's starting structure for the whole batch, staged here and sent in one transfer.
    // The device array is contiguous over (ligand, pose), so a single copy covers it. Zeroed
    // because a ligand skipped for exceeding its size group leaves its slots unfilled, and the
    // kernel should not meet uninitialised floats there even though it discards those results.
    float *rand_molec_struc_staging;
    checkCUDA(cudaMallocHost(&rand_molec_struc_staging,
                             (size_t)thread * Config::SIZE_OF_MOLEC_STRUC_));
    memset(rand_molec_struc_staging, 0, (size_t)thread * Config::SIZE_OF_MOLEC_STRUC_);

    ig_cuda_t_<Config> *ig_cuda_ptr;
    checkCUDA(cudaMallocHost(&ig_cuda_ptr, sizeof(ig_cuda_t_<Config>)));

    p_cuda_t_cpu_<Config> *p_cuda;
    checkCUDA(cudaMallocHost(&p_cuda, sizeof(p_cuda_t_cpu_<Config>)));

    /* End CPU allocation */

    /* Allocate GPU memory */
    DEBUG_PRINTF("Allocating GPU memory\n");
    size_t m_cuda_size = sizeof(m_cuda_t_<Config>);
    DEBUG_PRINTF("m_cuda_size=%lu\n", m_cuda_size);
    size_t ig_cuda_size = sizeof(ig_cuda_t_<Config>);
    DEBUG_PRINTF("ig_cuda_size=%lu\n", ig_cuda_size);
    DEBUG_PRINTF("p_cuda_size_cpu=%lu\n", sizeof(p_cuda_t_cpu));

    size_t p_cuda_size_gpu = sizeof(p_cuda_t_<Config>);
    DEBUG_PRINTF("p_cuda_size_gpu=%lu\n", p_cuda_size_gpu);

    static_assert(Config::SIZE_OF_MOLEC_STRUC_ % sizeof(float) == 0,
                  "SIZE_OF_MOLEC_STRUC_ must be expressed in bytes");
    // rand_molec_struc_gpu
    CudaMemory<float> rand_molec_struc_gpu(
        thread * Config::SIZE_OF_MOLEC_STRUC_ / sizeof(float));
    float epsilon_fl_float = static_cast<float>(epsilon_fl);

    // use cuRand to generate random values on GPU
    CudaMemory<curandStatePhilox4_32_10_t> states(thread);
    DEBUG_PRINTF("random states size=%lu\n",
                 sizeof(curandStatePhilox4_32_10_t) * thread);

    // hunt_cap_gpu
    CudaMemory<float> hunt_cap_gpu(3);
    float hunt_cap_float[3] = {static_cast<float>(hunt_cap[0]), static_cast<float>(hunt_cap[1]),
                               static_cast<float>(hunt_cap[2])};

    // Preparing m related data
    CudaMemory<m_cuda_t_<Config>> m_cuda_gpu(num_of_ligands);
    DEBUG_PRINTF("m_cuda_size=%lu", m_cuda_size);
    // Preparing p related data

    CudaMemory<p_cuda_t_<Config>> p_cuda_gpu(num_of_ligands);
    DEBUG_PRINTF("p_cuda_gpu=%p\n", p_cuda_gpu.get());
    // Preparing ig related data (cache related data)
    float authentic_v_float[3]
        = {static_cast<float>(authentic_v[0]), static_cast<float>(authentic_v[1]),
           static_cast<float>(authentic_v[2])};

    CudaMemory<float> authentic_v_gpu(sizeof(authentic_v_float) / sizeof(float));
    // Preparing result data
    CudaMemory<output_type_cuda_t_<Config>> results_gpu(thread);

    CudaMemory<m_cuda_t_<Config>> m_cuda_global(thread);

    CudaMemory<matrix_d_<Config>> h_cuda_global(thread);

    /* End Allocating GPU Memory */

    assert(num_of_ligands <= DefaultConfig::MAX_LIGAND_NUM);
    assert(thread <= DefaultConfig::MAX_THREAD);

    struct tmp_struct {
        int start_index = 0;
        int parent_index = 0;
        bool overflow = false;  // too many rigid bodies for this size group; the caller skips it
        void store_node(tree<segment> &child_ptr, rigid_cuda_t_<Config> &rigid) {
            if (overflow) return;  // warn once, then unwind the whole recursion
            start_index++;  // start with index 1, index 0 is root node
            if (UDP_LIMIT_EXCEEDED(start_index, (int)Config::MAX_NUM_OF_RIGID_ - 1,
                                   "number of rigid bodies")) {
                overflow = true;
                return;
            }
            rigid.parent[start_index] = parent_index;
            rigid.atom_range[start_index][0] = child_ptr.node.begin;
            rigid.atom_range[start_index][1] = child_ptr.node.end;
            for (int i = 0; i < 9; i++)
                rigid.orientation_m[start_index][i] = child_ptr.node.get_orientation_m().data[i];
            rigid.orientation_q[start_index][0] = child_ptr.node.orientation().R_component_1();
            rigid.orientation_q[start_index][1] = child_ptr.node.orientation().R_component_2();
            rigid.orientation_q[start_index][2] = child_ptr.node.orientation().R_component_3();
            rigid.orientation_q[start_index][3] = child_ptr.node.orientation().R_component_4();
            for (int i = 0; i < 3; i++) {
                rigid.origin[start_index][i] = child_ptr.node.get_origin()[i];
                rigid.axis[start_index][i] = child_ptr.node.get_axis()[i];
                rigid.relative_axis[start_index][i] = child_ptr.node.relative_axis[i];
                rigid.relative_origin[start_index][i] = child_ptr.node.relative_origin[i];
            }
            if (child_ptr.children.size() == 0)
                return;
            else {
                int parent_index_tmp = start_index;
                for (int i = 0; i < child_ptr.children.size(); i++) {
                    this->parent_index = parent_index_tmp;  // Update parent index
                    this->store_node(child_ptr.children[i], rigid);
                }
            }
        }
    };
    

    // Ligands dropped because they do not fit their size group. They are marked for the kernel the
    // same way a parsing failure is, and their poses are left out of the output containers below.
    std::vector<char> ligand_skipped(num_of_ligands, 0);
#define UDP_SKIP_LIGAND()                                                                      \
    do {                                                                                       \
        ligand_skipped[l] = 1;                                                                 \
        m_cuda->m_num_movable_atoms = -1;                                                      \
        checkCUDA(cudaMemcpy(m_cuda_gpu + l, m_cuda, sizeof(m_cuda_t_<Config>),                \
                             cudaMemcpyHostToDevice));                                         \
        continue;                                                                              \
    } while (0)

    for (int l = 0; l < num_of_ligands; ++l) {
        DEBUG_PRINTF("total num_of_ligands:%d\n",num_of_ligands);
        DEBUG_PRINTF("num_of_ligands:%d\n",l);
        model &m = m_gpu[l];
        const precalculate_byatom &p = p_gpu[l];

        /* Prepare m related data */
        conf_size s = m.get_size();
        change g(s);
        output_type tmp(s, 0);
        tmp.c = m.get_initial_conf();

        // atoms[] is filled at 0..size-1, so size may reach the array length
        if (UDP_LIMIT_EXCEEDED(m.atoms.size(), Config::MAX_NUM_OF_ATOMS_, "number of atoms"))
            UDP_SKIP_LIGAND();

        // Preparing ligand data
        DEBUG_PRINTF("prepare ligand data\n");
        assert(m.num_other_pairs() == 0);  // m.other_pairs is not supported!
        assert(m.ligands.size() <= 1);     // Only one ligand supported!

        if (m.ligands.size() == 0) {  // ligand parsing error
            m_cuda->m_num_movable_atoms = -1;
            DEBUG_PRINTF("copy m_cuda to gpu, size=%lu\n", sizeof(m_cuda_t_<Config>));
            checkCUDA(cudaMemcpy(m_cuda_gpu + l, m_cuda, sizeof(m_cuda_t_<Config>), cudaMemcpyHostToDevice));
        } else {
            for (int i = 0; i < m.atoms.size(); i++) {
                m_cuda->atoms[i].types[0]
                    = m.atoms[i].el;  // To store 4 atoms types (el, ad, xs, sy)
                m_cuda->atoms[i].types[1] = m.atoms[i].ad;
                m_cuda->atoms[i].types[2] = m.atoms[i].xs;
                m_cuda->atoms[i].types[3] = m.atoms[i].sy;
                for (int j = 0; j < 3; j++) {
                    m_cuda->atoms[i].coords[j] = m.atoms[i].coords[j];  // To store atom coords
                }
            }

            // To store atoms coords
            for (int i = 0; i < m.coords.size(); i++) {
                for (int j = 0; j < 3; j++) {
                    m_cuda->m_coords.coords[i][j] = m.coords[i].data[j];
                }
            }

            // To store minus forces
            for (int i = 0; i < m.coords.size(); i++) {
                for (int j = 0; j < 3; j++) {
                    m_cuda->minus_forces.coords[i][j] = m.minus_forces[i].data[j];
                }
            }

            // Intramolecular pairs, followed by the macrocycle closure pairs (G0-CG0 etc.) that
            // keep flexible rings closed during the search. The GPU looks up pair energies by
            // atom pair, so type_pair_index is free to mark closure pairs (-1); their linear
            // attraction is computed directly, since the lookup table ends at the 8 A cutoff.
            interacting_pairs gpu_pairs = m.ligands[0].pairs;
            const interacting_pairs &glue_pairs = m.get_glue_pairs();
            gpu_pairs.insert(gpu_pairs.end(), glue_pairs.begin(), glue_pairs.end());
            if (UDP_LIMIT_EXCEEDED(gpu_pairs.size(), Config::MAX_NUM_OF_LIG_PAIRS_,
                                   "number of intramolecular pairs"))
                UDP_SKIP_LIGAND();
            m_cuda->ligand.pairs.num_pairs = gpu_pairs.size();
            for (int i = 0; i < m_cuda->ligand.pairs.num_pairs; i++) {
                bool glue = i >= (int)m.ligands[0].pairs.size();
                m_cuda->ligand.pairs.type_pair_index[i] = glue ? -1 : gpu_pairs[i].type_pair_index;
                m_cuda->ligand.pairs.a[i] = gpu_pairs[i].a;
                m_cuda->ligand.pairs.b[i] = gpu_pairs[i].b;
            }
            m_cuda->ligand.begin = m.ligands[0].begin;  // 0
            m_cuda->ligand.end = m.ligands[0].end;      // 29
            ligand &m_ligand = m.ligands[0];            // Only support one ligand
            DEBUG_PRINTF("m_ligand.end=%lu, DefaultConfig::MAX_NUM_OF_ATOMS=%d\n", m_ligand.end, Config::MAX_NUM_OF_ATOMS_);
            // end is one past the last atom, so it may reach the array length
            if (UDP_LIMIT_EXCEEDED(m_ligand.end, Config::MAX_NUM_OF_ATOMS_,
                                   "end of the atom range"))
                UDP_SKIP_LIGAND();

            // Store root node
            m_cuda->ligand.rigid.atom_range[0][0] = m_ligand.node.begin;
            m_cuda->ligand.rigid.atom_range[0][1] = m_ligand.node.end;
            for (int i = 0; i < 3; i++)
                m_cuda->ligand.rigid.origin[0][i] = m_ligand.node.get_origin()[i];
            for (int i = 0; i < 9; i++)
                m_cuda->ligand.rigid.orientation_m[0][i]
                    = m_ligand.node.get_orientation_m().data[i];
            m_cuda->ligand.rigid.orientation_q[0][0] = m_ligand.node.orientation().R_component_1();
            m_cuda->ligand.rigid.orientation_q[0][1] = m_ligand.node.orientation().R_component_2();
            m_cuda->ligand.rigid.orientation_q[0][2] = m_ligand.node.orientation().R_component_3();
            m_cuda->ligand.rigid.orientation_q[0][3] = m_ligand.node.orientation().R_component_4();
            for (int i = 0; i < 3; i++) {
                m_cuda->ligand.rigid.axis[0][i] = 0;
                m_cuda->ligand.rigid.relative_axis[0][i] = 0;
                m_cuda->ligand.rigid.relative_origin[0][i] = 0;
            }

            // Store children nodes (in depth-first order)
            DEBUG_PRINTF("store children nodes\n");

            tmp_struct ts;
            
            for (int i = 0; i < m_ligand.children.size(); i++) {
                ts.parent_index = 0;  // Start a new branch, whose parent is 0
                ts.store_node(m_ligand.children[i], m_cuda->ligand.rigid);
            }
            if (ts.overflow) UDP_SKIP_LIGAND();
            m_cuda->ligand.rigid.num_children = ts.start_index;
            // set children map
            DEBUG_PRINTF("set children map\n");
            for (int i=0;i< Config::MAX_NUM_OF_RIGID_;i++){
                DEBUG_PRINTF("m_cuda->ligand.rigid.parent[%d]=%d\n",i,m_cuda->ligand.rigid.parent[i]);
            }
            for (int i = 0; i < Config::MAX_NUM_OF_RIGID_; i++)
                for (int j = 0; j < Config::MAX_NUM_OF_RIGID_; j++) {
                    m_cuda->ligand.rigid.children_map[i][j] = false;
                    m_cuda->ligand.rigid.descendant_map[i][j] = false;
                }

            for (int i = Config::MAX_NUM_OF_RIGID_ - 1; i >= 0; i--) {
                if (i > 0) {
                    m_cuda->ligand.rigid.children_map[m_cuda->ligand.rigid.parent[i]][i] = true;
                    m_cuda->ligand.rigid.descendant_map[m_cuda->ligand.rigid.parent[i]][i] = true;
                }
                for (int j = i + 1; j < Config::MAX_NUM_OF_RIGID_; j++) {
                    if (m_cuda->ligand.rigid.descendant_map[i][j])
                        m_cuda->ligand.rigid.descendant_map[m_cuda->ligand.rigid.parent[i]][j]
                            = true;
                }
            }
            m_cuda->m_num_movable_atoms = m.num_movable_atoms();

            DEBUG_PRINTF("copy m_cuda to gpu, size=%lu\n", sizeof(m_cuda_t_<Config>));
            checkCUDA(cudaMemcpy(m_cuda_gpu + l, m_cuda, sizeof(m_cuda_t_<Config>), cudaMemcpyHostToDevice));

            /* Prepare rand_molec_struc data */
            int lig_torsion_size = tmp.c.ligands[0].torsions.size();
            DEBUG_PRINTF("lig_torsion_size=%d\n", lig_torsion_size);
            int flex_torsion_size;
            if (tmp.c.flex.size() != 0)
                flex_torsion_size = tmp.c.flex[0].torsions.size();
            else
                flex_torsion_size = 0;
            // Both are the same for every thread of this ligand, so check them once here
            if (UDP_LIMIT_EXCEEDED(lig_torsion_size, Config::MAX_NUM_OF_LIG_TORSION_,
                                   "number of ligand torsions"))
                UDP_SKIP_LIGAND();
            if (UDP_LIMIT_EXCEEDED(flex_torsion_size, Config::MAX_NUM_OF_FLEX_TORSION_,
                                   "number of flexible side chain torsions"))
                UDP_SKIP_LIGAND();
            // std::vector<vec> uniform_data;
            // uniform_data.resize(thread);

            for (int i = 0; i < threads_per_ligand; ++i) {
                if (!local_only) {
                    tmp.c.randomize(corner1, corner2,
                                    generator);  // generate a random structure,
                                                 // can move to GPU if necessary
                }
                for (int j = 0; j < 3; j++)
                    rand_molec_struc_tmp->position[j] = tmp.c.ligands[0].rigid.position[j];
                for (int j = 0; j < lig_torsion_size; j++)
                    rand_molec_struc_tmp->lig_torsion[j]
                        = tmp.c.ligands[0].torsions[j];  // Only support one ligand
                for (int j = 0; j < flex_torsion_size; j++)
                    rand_molec_struc_tmp->flex_torsion[j]
                        = tmp.c.flex[0].torsions[j];  // Only support one flex

                rand_molec_struc_tmp->orientation[0]
                    = (float)tmp.c.ligands[0].rigid.orientation.R_component_1();
                rand_molec_struc_tmp->orientation[1]
                    = (float)tmp.c.ligands[0].rigid.orientation.R_component_2();
                rand_molec_struc_tmp->orientation[2]
                    = (float)tmp.c.ligands[0].rigid.orientation.R_component_3();
                rand_molec_struc_tmp->orientation[3]
                    = (float)tmp.c.ligands[0].rigid.orientation.R_component_4();

                rand_molec_struc_tmp->lig_torsion_size = lig_torsion_size;

                // Stage into pinned host memory; the whole batch goes across in one transfer
                // after the ligand loop. This used to be a synchronous cudaMemcpy per pose:
                // for one 2,964-ligand target at exhaustiveness 128 that was 391,284 copies of
                // about 1.3 KB, which moved 482 MB and occupied the GPU for 0.17 s but cost
                // 2.5 s of host-side issue overhead with the GPU idle throughout.
                memcpy(rand_molec_struc_staging
                           + (l * threads_per_ligand + i) * Config::SIZE_OF_MOLEC_STRUC_
                                 / sizeof(float),
                       rand_molec_struc_tmp, Config::SIZE_OF_MOLEC_STRUC_);
            }

            /* Preparing p related data */
            DEBUG_PRINTF("Preaparing p related data\n");  // debug

            // copy pointer instead of data
            p_cuda->m_cutoff_sqr = p.m_cutoff_sqr;
            p_cuda->factor = p.m_factor;
            p_cuda->n = p.m_n;
            p_cuda->m_data_size = p.m_data.m_data.size();
            p_cuda->glue_weight = glue_weight;
            checkCUDA(cudaMemcpy(p_cuda_gpu + l, p_cuda, sizeof(p_cuda_t_<Config>), cudaMemcpyHostToDevice));
            checkCUDA(cudaMemcpy(&(p_cuda_gpu[l].m_data), &(m_data_list_gpu[l].p_data),
                                 sizeof(p_m_data_cuda_t_<Config> *),
                                 cudaMemcpyHostToDevice));  // check if fl == float
        }
    }
#undef UDP_SKIP_LIGAND

    // One transfer for every starting structure in the batch, replacing one per pose.
    checkCUDA(cudaMemcpy(rand_molec_struc_gpu, rand_molec_struc_staging,
                         (size_t)thread * Config::SIZE_OF_MOLEC_STRUC_,
                         cudaMemcpyHostToDevice));

    /* Prepare data only concerns rigid receptor */

    // Preparing igrid related data
    DEBUG_PRINTF("Preparing ig related data\n");  // debug

    ig_cuda_ptr->atu = ig.get_atu();  // atu
    DEBUG_PRINTF("ig_cuda_ptr->atu=%d\n", ig_cuda_ptr->atu);
    ig_cuda_ptr->slope = ig.get_slope();  // slope
    std::vector<grid> tmp_grids = ig.get_grids();
    int grid_size = tmp_grids.size();
    DEBUG_PRINTF("ig.size()=%d, DefaultConfig::GRIDS_SIZE=%d, should be 33\n", grid_size, SmallConfig::GRIDS_SIZE_);

    for (int i = 0; i < grid_size; i++) {
        // DEBUG_PRINTF("i=%d\n",i); //debug
        for (int j = 0; j < 3; j++) {
            ig_cuda_ptr->grids[i].m_init[j] = tmp_grids[i].m_init[j];
            ig_cuda_ptr->grids[i].m_factor[j] = tmp_grids[i].m_factor[j];
            ig_cuda_ptr->grids[i].m_dim_fl_minus_1[j] = tmp_grids[i].m_dim_fl_minus_1[j];
            ig_cuda_ptr->grids[i].m_factor_inv[j] = tmp_grids[i].m_factor_inv[j];
        }
        if (tmp_grids[i].m_data.dim0() != 0) {
            ig_cuda_ptr->grids[i].m_i = tmp_grids[i].m_data.dim0();
            ig_cuda_ptr->grids[i].m_j = tmp_grids[i].m_data.dim1();
            ig_cuda_ptr->grids[i].m_k = tmp_grids[i].m_data.dim2();

            // m_data is a fixed-size array inside a heap allocation, so a map larger than it
            // would overwrite the heap. These were assert()s, i.e. absent from a release build.
            // The point count is the binding limit: it is reached at a box of about 34 Angstrom,
            // well before any one dimension reaches MAX_NUM_OF_GRID_M{I,J,K}.
            const size_t points = tmp_grids[i].m_data.m_data.size();
            if (ig_cuda_ptr->grids[i].m_i > (int)Config::MAX_NUM_OF_GRID_MI_
                || ig_cuda_ptr->grids[i].m_j > (int)Config::MAX_NUM_OF_GRID_MJ_
                || ig_cuda_ptr->grids[i].m_k > (int)Config::MAX_NUM_OF_GRID_MK_
                || points > Config::MAX_NUM_OF_GRID_POINT_) {
                std::cerr << "ERROR: the grid box needs " << ig_cuda_ptr->grids[i].m_i << " x "
                          << ig_cuda_ptr->grids[i].m_j << " x " << ig_cuda_ptr->grids[i].m_k
                          << " = " << points << " map points, more than this build supports ("
                          << Config::MAX_NUM_OF_GRID_MI_ << " x " << Config::MAX_NUM_OF_GRID_MJ_
                          << " x " << Config::MAX_NUM_OF_GRID_MK_ << ", at most "
                          << Config::MAX_NUM_OF_GRID_POINT_
                          << " points). Please use a smaller --size_x/y/z.\n";
                std::exit(EXIT_FAILURE);
            }
            assert(points == (size_t)ig_cuda_ptr->grids[i].m_i * ig_cuda_ptr->grids[i].m_j
                                 * ig_cuda_ptr->grids[i].m_k);
            memcpy(ig_cuda_ptr->grids[i].m_data, tmp_grids[i].m_data.m_data.data(),
                   points * sizeof(fl));
        } else {
            ig_cuda_ptr->grids[i].m_i = 0;
            ig_cuda_ptr->grids[i].m_j = 0;
            ig_cuda_ptr->grids[i].m_k = 0;
    }
    }
    DEBUG_PRINTF("memcpy ig_cuda, ig_cuda_size=%lu\n", ig_cuda_size);
    CudaMemory<ig_cuda_t_<Config>> ig_cuda_gpu(1);
    checkCUDA(cudaMemcpy(ig_cuda_gpu.get(), ig_cuda_ptr, ig_cuda_size,
                         cudaMemcpyHostToDevice));

    float mutation_amplitude_float = static_cast<float>(mutation_amplitude);

    checkCUDA(cudaMemcpy(hunt_cap_gpu, hunt_cap_float, 3 * sizeof(float), cudaMemcpyHostToDevice));
    float hunt_test[3];
    checkCUDA(cudaMemcpy(hunt_test, hunt_cap_gpu, 3 * sizeof(float), cudaMemcpyDeviceToHost));
    DEBUG_PRINTF("hunt_test[1]=%f, hunt_cap_float[1]=%f\n", hunt_test[1], hunt_cap_float[1]);
    checkCUDA(cudaMemcpy(authentic_v_gpu, authentic_v_float, sizeof(authentic_v_float),
                         cudaMemcpyHostToDevice));

    /* Add timing */
    cudaEvent_t start, stop;
    checkCUDA(cudaEventCreate(&start));
    checkCUDA(cudaEventCreate(&stop));
    checkCUDA(cudaEventRecord(start, NULL));

    /* Launch kernel */
    DEBUG_PRINTF("launch kernel, global_steps=%d, thread=%d, num_of_ligands=%d\n", global_steps,
                 thread, num_of_ligands);

    // Receptor polar atoms for the directional H-bond term, built once from the rigid
    // receptor. parse_pdbqt_rigid keeps every ATOM record, so the polar hydrogens are present
    // as AD_TYPE_HD; a donor hydrogen is paired with the nearest heavy N/O/S, which is what
    // gives the term its direction.
    float hb_weight = 0.0f;
    if (const char *env = std::getenv("UDP_HB_WEIGHT")) hb_weight = (float)atof(env);

    hb_cuda_t_<Config> *hb_host;
    checkCUDA(cudaMallocHost(&hb_host, sizeof(hb_cuda_t_<Config>)));
    hb_host->n_acc = 0;
    hb_host->n_don = 0;
    if (hb_weight != 0.0f && !m_gpu.empty()) {
        const atomv &ra = m_gpu[0].grid_atoms;
        for (sz i = 0; i < ra.size(); ++i) {
            const sz ad = ra[i].ad;
            if (ad == AD_TYPE_NA || ad == AD_TYPE_OA || ad == AD_TYPE_SA) {
                if (hb_host->n_acc < hb_cuda_t_<Config>::MAX_HB_REC_) {
                    for (int k = 0; k < 3; ++k)
                        hb_host->acc[hb_host->n_acc][k] = (float)ra[i].coords[k];
                    ++hb_host->n_acc;
                }
            } else if (ad == AD_TYPE_HD) {
                int donor = -1;
                double best = 1.3 * 1.3;
                for (sz j = 0; j < ra.size(); ++j) {
                    const sz adj = ra[j].ad;
                    if (adj != AD_TYPE_N && adj != AD_TYPE_O && adj != AD_TYPE_S
                        && adj != AD_TYPE_NA && adj != AD_TYPE_OA && adj != AD_TYPE_SA)
                        continue;
                    const double d2 = vec_distance_sqr(ra[i].coords, ra[j].coords);
                    if (d2 < best) { best = d2; donor = (int)j; }
                }
                if (donor >= 0 && hb_host->n_don < hb_cuda_t_<Config>::MAX_HB_REC_) {
                    for (int k = 0; k < 3; ++k) {
                        hb_host->don_h[hb_host->n_don][k] = (float)ra[i].coords[k];
                        hb_host->don_d[hb_host->n_don][k] = (float)ra[donor].coords[k];
                    }
                    ++hb_host->n_don;
                }
            }
        }
        if (verbosity > 0)
            printf("Directional H-bond term on (weight %.3f): %d receptor acceptors, "
                   "%d donor hydrogens\n", hb_weight, hb_host->n_acc, hb_host->n_don);
    }
    CudaMemory<hb_cuda_t_<Config>> hb_gpu(1);
    checkCUDA(cudaMemcpy(hb_gpu, hb_host, sizeof(hb_cuda_t_<Config>), cudaMemcpyHostToDevice));

    CudaMemory<output_type_cuda_t_<Config>> results_aux(5 * thread);
    CudaMemory<change_cuda_t_<Config>> change_aux(6 * thread);
    CudaMemory<pot_cuda_t_<Config>> pot_aux(thread);

    // These are cudaMalloc'd and were never cleared, and the kernel reads at least one field
    // of them before writing it, so a run's results depended on whatever the previous kernel
    // had left in that memory. Two runs of the same library with the same --seed could score
    // the same ligand differently, which also means a screen's top-N hits were not
    // reproducible.
    //
    // It looked reproducible only by accident: for a given binary the leftover bytes happened
    // to repeat. Adding two more kernel instantiations below moved the allocations and the
    // accident stopped holding -- the same binary and seed then agreed on 46 of 2,964 scores,
    // mean difference 0.30 kcal/mol. Zeroed, three consecutive runs agree on all 2,964.
    //
    // The cost is nil: 27.44 s against a 27.09-27.70 s baseline on ampc, inside run-to-run
    // scatter. Narrowing this to the exact field the kernel reads early, and initialising just
    // that, would be the tidier fix; clearing the buffers is the correct one.
    checkCUDA(cudaMemset(results_aux, 0, 5 * (size_t)thread * sizeof(output_type_cuda_t_<Config>)));
    checkCUDA(cudaMemset(change_aux, 0, 6 * (size_t)thread * sizeof(change_cuda_t_<Config>)));
    checkCUDA(cudaMemset(pot_aux, 0, (size_t)thread * sizeof(pot_cuda_t_<Config>)));
    // h_cuda_global holds one BFGS Hessian per pose and m_cuda_global one model per pose;
    // both are cudaMalloc'd and the kernel indexes into them before every field is written.
    checkCUDA(cudaMemset(h_cuda_global, 0, (size_t)thread * sizeof(matrix_d_<Config>)));

    // One cooperative-groups tile works on one pose, and the tile's lanes divide that pose's
    // per-atom and per-pair loops. A 32-lane tile is wider than most ligands need: with 40
    // atoms, two thirds of the lanes sit idle in the coordinate loops, and the whole tile has
    // to be resident for one pose. A narrower tile packs more poses into the same warps.
    //
    // The kernel is already parametric in the tile width -- every helper strides by
    // tile.num_threads() and every reduction goes through cg::reduce(tile, ...) -- so the only
    // thing that has to change with it is the launch geometry: 128 threads per block hold
    // 128 / TileSize poses.
    //
    // Measured on ampc (2,964 ligands, exhaustiveness 128): 27.4 s at 32 lanes, 26.5 s at 16,
    // 27.1 s at 8. So a narrower tile is worth about 3.5% at best, and it changes scores --
    // the reduction order moves, energies move with it, and accept/reject decisions diverge
    // (964 of 2,964 scores identical at 16 lanes, mean difference 0.195 kcal/mol). Not a
    // trade worth making by default, so 32 stays and UDP_TILE exists only for measurement.
    // The lesson is that the kernel is not starved by an oversized tile; the GPU's idle time
    // is host-side work between batches, which is where the remaining gains are.
#define UDP_LAUNCH_KERNEL(TS)                                                                   \
    kernel<Config, TS><<<(thread + (128 / (TS)) - 1) / (128 / (TS)), 128>>>(                     \
        m_cuda_gpu, ig_cuda_gpu, p_cuda_gpu, rand_molec_struc_gpu, quasi_newton_par_max_steps,   \
        mutation_amplitude_float, states, seed, epsilon_fl_float, hunt_cap_gpu, authentic_v_gpu, \
        results_gpu, results_aux, change_aux, pot_aux, h_cuda_global, m_cuda_global,             \
        global_steps, num_of_ligands, threads_per_ligand, hb_gpu, hb_weight)

    unsigned tile_width = 32;
    if (const char *env = std::getenv("UDP_TILE")) {
        unsigned requested = (unsigned)atoi(env);
        if (requested == 8 || requested == 16 || requested == 32) tile_width = requested;
    }
    DEBUG_PRINTF("tile width=%u, atoms<=%zu\n", tile_width, Config::MAX_NUM_OF_ATOMS_);
    switch (tile_width) {
        case 8: UDP_LAUNCH_KERNEL(8); break;
        case 16: UDP_LAUNCH_KERNEL(16); break;
        default: UDP_LAUNCH_KERNEL(32); break;
    }
#undef UDP_LAUNCH_KERNEL
    checkCUDA(cudaDeviceSynchronize());
    // Device to Host memcpy of precalculated_byatom, copy back data to p_gpu
    p_m_data_cuda_t_<Config> *p_data;
    checkCUDA(cudaMallocHost(&p_data, sizeof(p_m_data_cuda_t_<Config>) * Config::MAX_P_DATA_M_DATA_SIZE_));
    output_type_cuda_t_<Config> *results;
    checkCUDA(cudaMallocHost(&results, thread * sizeof(output_type_cuda_t_<Config>)));

    // The pair tables come back from the device one ligand at a time and are then unpacked
    // into the host-side precalculate_byatom, whose fast/smooth are std::vectors rather than
    // the device's fixed arrays, so the unpack cannot be a single bulk copy. Both halves are
    // large: nsys measured 18.4 GB of device-to-host for a 2,964-ligand target, 2.65 s of
    // transfer, and the unpack moves the same volume again through host memory.
    //
    // They are independent per ligand, so they are overlapped here: ligand l+1's table
    // transfers on its own stream while ligand l's is being unpacked. Two pinned buffers
    // alternate, and an event per buffer makes the unpack wait for its own transfer and
    // nothing else. A ligand's device memory is freed only after its transfer has completed.
    //
    // Which ligands are too large to copy is decided first, in one pass, so that the
    // prefetch never has to reason about a ligand it is about to skip.
    std::vector<int> pnum_of(num_of_ligands, 0);
    std::vector<int> order;
    order.reserve(num_of_ligands);
    for (int l = 0; l < num_of_ligands; ++l) {
        int pnum = p_gpu[l].m_data.m_data.size();
        // p_data holds MAX_P_DATA_M_DATA_SIZE_ elements, so a larger pnum would copy past its end
        if (UDP_LIMIT_EXCEEDED(pnum, (int)Config::MAX_P_DATA_M_DATA_SIZE_,
                               "precalculated pair table size")) {
            ligand_skipped[l] = 1;
            checkCUDA(cudaFree(m_data_list_gpu[l].p_data));
            continue;
        }
        pnum_of[l] = pnum;
        order.push_back(l);
    }

    p_m_data_cuda_t_<Config> *p_data_buf[2] = {p_data, nullptr};
    checkCUDA(cudaMallocHost(&p_data_buf[1],
                             sizeof(p_m_data_cuda_t_<Config>) * Config::MAX_P_DATA_M_DATA_SIZE_));
    cudaStream_t copy_stream[2];
    cudaEvent_t copy_done[2];
    for (int b = 0; b < 2; ++b) {
        checkCUDA(cudaStreamCreate(&copy_stream[b]));
        checkCUDA(cudaEventCreateWithFlags(&copy_done[b], cudaEventDisableTiming));
    }

    auto issue_copy = [&](size_t k, int buf) {
        const int l = order[k];
        checkCUDA(cudaMemcpyAsync(p_data_buf[buf], m_data_list_gpu[l].p_data,
                                  sizeof(p_m_data_cuda_t_<Config>) * pnum_of[l],
                                  cudaMemcpyDeviceToHost, copy_stream[buf]));
        checkCUDA(cudaEventRecord(copy_done[buf], copy_stream[buf]));
    };

    if (!order.empty()) issue_copy(0, 0);
    for (size_t k = 0; k < order.size(); ++k) {
        const int buf = (int)(k & 1);
        checkCUDA(cudaEventSynchronize(copy_done[buf]));
        if (k + 1 < order.size()) issue_copy(k + 1, buf ^ 1);

        const int l = order[k];
        const p_m_data_cuda_t_<Config> *src = p_data_buf[buf];
        // The frees are deferred to after the loop: cudaFree synchronises the whole device,
        // which would serialise the very overlap this loop exists to create.
        for (int i = 0; i < pnum_of[l]; ++i) {
            memcpy(&p_gpu[l].m_data.m_data[i].fast[0], src[i].fast, sizeof(src[i].fast));
            memcpy(&p_gpu[l].m_data.m_data[i].smooth[0], src[i].smooth, sizeof(src[i].smooth));
        }
    }

    for (int l : order) checkCUDA(cudaFree(m_data_list_gpu[l].p_data));

    for (int b = 0; b < 2; ++b) {
        checkCUDA(cudaEventDestroy(copy_done[b]));
        checkCUDA(cudaStreamDestroy(copy_stream[b]));
    }
    checkCUDA(cudaFreeHost(p_data_buf[1]));

    checkCUDA(cudaDeviceSynchronize());
    /* Timing output */

    checkCUDA(cudaEventRecord(stop, NULL));
    cudaEventSynchronize(stop);
    float msecTotal = 0.0f;
    cudaEventElapsedTime(&msecTotal, start, stop);
    if (verbosity > 0) printf("Time spend on GPU is %f ms\n", msecTotal);

    /* Convert result data. Can be improved by mapping memory
     */
    DEBUG_PRINTF("cuda to vina\n");

    checkCUDA(cudaMemcpy(results, results_gpu, thread * sizeof(output_type_cuda_t_<Config>),
                         cudaMemcpyDeviceToHost));

    std::vector<output_type> result_vina = cuda_to_vina<Config>(results, thread);

    DEBUG_PRINTF("result size=%lu\n", result_vina.size());

    for (int i = 0; i < thread; ++i) {
    // A skipped ligand never entered the kernel, so its results slot holds no pose
    if (ligand_skipped[i / threads_per_ligand]) continue;
    add_to_output_container(out_gpu[i / threads_per_ligand], result_vina[i], min_rmsd,
                                num_saved_mins);
    }
    for (int i = 0; i < num_of_ligands; ++i) {
    DEBUG_PRINTF("output poses size = %lu\n", out_gpu[i].size());
    if (out_gpu[i].size() == 0) continue;
    DEBUG_PRINTF("output poses energy from gpu =");
    for (int j = 0; j < out_gpu[i].size(); ++j) DEBUG_PRINTF("%f ", out_gpu[i][j].e);
    DEBUG_PRINTF("\n");
    }

    /* Free pinned host memory */
    checkCUDA(cudaFreeHost(m_cuda));
    checkCUDA(cudaFreeHost(rand_molec_struc_tmp));
    checkCUDA(cudaFreeHost(rand_molec_struc_staging));
    checkCUDA(cudaFreeHost(hb_host));
    checkCUDA(cudaFreeHost(ig_cuda_ptr));
    checkCUDA(cudaFreeHost(p_cuda));
    checkCUDA(cudaFreeHost(p_data));
    checkCUDA(cudaFreeHost(results));

    DEBUG_PRINTF("exit monte_carlo\n");
    }
template <>
__host__ void monte_carlo_template::do_docking<SmallConfig>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
        monte_carlo_template::run_search<SmallConfig>(m_gpu, out_gpu,p_gpu, m_data_list_gpu,ig, corner1, corner2, generator, verbosity,seed);
}
template <>
__host__ void monte_carlo_template::do_docking<MediumConfig>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
        monte_carlo_template::run_search<MediumConfig>(m_gpu, out_gpu,p_gpu, m_data_list_gpu,ig, corner1, corner2, generator, verbosity,seed);
}
template <>
__host__ void monte_carlo_template::do_docking<LargeConfig>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
        monte_carlo_template::run_search<LargeConfig>(m_gpu, out_gpu,p_gpu, m_data_list_gpu,ig, corner1, corner2, generator, verbosity,seed);
}
template <>
__host__ void monte_carlo_template::do_docking<ExtraLargeConfig>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
        monte_carlo_template::run_search<ExtraLargeConfig>(m_gpu, out_gpu,p_gpu, m_data_list_gpu,ig, corner1, corner2, generator, verbosity,seed);
}
template <>
__host__ void monte_carlo_template::do_docking<MaxConfig>(std::vector<model> &m_gpu, std::vector<output_container> &out_gpu,
    std::vector<precalculate_byatom> &p_gpu, triangular_matrix_cuda_t *m_data_list_gpu,
    const igrid &ig, const vec &corner1, const vec &corner2, rng &generator, int verbosity,
    unsigned long long seed) const {
        monte_carlo_template::run_search<MaxConfig>(m_gpu, out_gpu,p_gpu, m_data_list_gpu,ig, corner1, corner2, generator, verbosity,seed);
}
/* Above based on monte-carlo.cpp */

// #endif
