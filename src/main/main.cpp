#include <cstddef>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>  // ligand paths
#include <queue>
#include <unordered_set>
#include <boost/program_options.hpp>
#include "vina.h"
#include "utils.h"
#include "scoring_function.h"

#include <cstring>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "types.cuh"
#include <boost/filesystem.hpp>
#ifdef UDP_WITH_LIBARCHIVE
#include "ligand_archive.h"
#endif

struct usage_error : public std::runtime_error {
    usage_error(const std::string& message) : std::runtime_error(message) {}
};

// Print a backtrace to stderr when a fatal signal arrives, so that a crash in a long run names
// the code it happened in even when no (complete) core dump is available. Only async-signal-safe
// calls are used, and the handler runs on its own stack so that it also works after a stack
// overflow. The default action is restored and the signal re-raised, so a core is still written.
namespace {
void sig_write(const char* s) {
    ssize_t written = write(STDERR_FILENO, s, strlen(s));
    (void)written;
}

void sig_write_hex(unsigned long long v) {
    char digits[16];
    int n = 0;
    if (v == 0) digits[n++] = '0';
    while (v) {
        digits[n++] = "0123456789abcdef"[v & 0xf];
        v >>= 4;
    }
    char buf[sizeof(digits) + 3] = {'0', 'x'};
    for (int i = 0; i < n; ++i) buf[2 + i] = digits[n - 1 - i];
    buf[2 + n] = '\0';
    sig_write(buf);
}

void fatal_signal_handler(int sig, siginfo_t* info, void*) {
    sig_write("\n*** udp caught ");
    sig_write(sig == SIGSEGV   ? "SIGSEGV"
              : sig == SIGBUS  ? "SIGBUS"
              : sig == SIGFPE  ? "SIGFPE"
              : sig == SIGILL  ? "SIGILL"
                               : "SIGABRT");
    if (sig == SIGSEGV || sig == SIGBUS) {
        sig_write(" at address ");
        sig_write_hex((unsigned long long)info->si_addr);
    }
    sig_write("\n*** Backtrace (addresses resolve with: addr2line -Cfpe <path to udp> <addr>):\n");
    void* frames[64];
    int num_frames = backtrace(frames, sizeof(frames) / sizeof(frames[0]));
    backtrace_symbols_fd(frames, num_frames, STDERR_FILENO);
    sig_write("*** End of backtrace\n");
    raise(sig);  // SA_RESETHAND restored the default action: dump core as usual
}

void install_fatal_signal_handlers() {
    static char handler_stack[256 * 1024];  // SIGSTKSZ is not a constant in newer glibc
    stack_t ss;
    ss.ss_sp = handler_stack;
    ss.ss_size = sizeof(handler_stack);
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = fatal_signal_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    const int signals[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT};
    for (int sig : signals) sigaction(sig, &sa, nullptr);
}
}  // namespace

struct options_occurrence {
    bool some;
    bool all;
    options_occurrence() : some(false), all(true) {}  // convenience
    options_occurrence& operator+=(const options_occurrence& x) {
        some = some || x.some;
        all = all && x.all;
        return *this;
    }
};

options_occurrence get_occurrence(boost::program_options::variables_map& vm,
                                  boost::program_options::options_description& d) {
    options_occurrence tmp;
    VINA_FOR_IN(i, d.options())
    if (vm.count((*d.options()[i]).long_name()))
        tmp.some = true;
    else
        tmp.all = false;
    return tmp;
}

void check_occurrence(boost::program_options::variables_map& vm,
                      boost::program_options::options_description& d) {
    VINA_FOR_IN(i, d.options()) {
        const std::string& str = (*d.options()[i]).long_name();
        if (!vm.count(str)) std::cerr << "Required parameter --" << str << " is missing!\n";
    }
}
struct Ligand {
    int num_atoms;
    int num_torsions;
    int num_rigids;
    int num_lig_pairs;
    int index; 
    float score; 
};

const float WEIGHT_ATOMS = 128.0/300.0;
const float WEIGHT_TORSIONS = 128.0/48;
const float WEIGHT_RIGIDS = 1.0;
const float WEIGHT_LIG_PAIRS = 1.0/32;


float calculateScore(const Ligand &ligand) {
    return ligand.num_atoms * WEIGHT_ATOMS + 
           ligand.num_torsions * WEIGHT_TORSIONS +
           ligand.num_rigids * WEIGHT_RIGIDS +
           ligand.num_lig_pairs * WEIGHT_LIG_PAIRS;
}
bool compareLigands(const Ligand &a, const Ligand &b) {
    return a.score < b.score;
}
void classifyLigands(const std::vector<Ligand>& ligands,std::vector<Ligand> &smallGroup, std::vector<Ligand> &mediumGroup,std::vector<Ligand> & largeGroup, std::vector<Ligand> &extraLargeGroup, std::vector<Ligand> &overflowGroup) {
    const int atomThresholds[5] = {40, 80, 120, 160, 300};
    const int torsionThresholds[5] = {8, 16, 24, 36, 48};
    const int rigidThresholds[5] = {12, 24, 36, 64, 128};
    const int pairThresholds[5] = {300, 600, 1024, 2048, 4096};

    for (const auto& lig : ligands) {
        if (lig.num_atoms <= atomThresholds[0] && lig.num_torsions <= torsionThresholds[0] &&
            lig.num_rigids <= rigidThresholds[0] && lig.num_lig_pairs <= pairThresholds[0]) {
            smallGroup.push_back(lig);
        } else if (lig.num_atoms <= atomThresholds[1] && lig.num_torsions <= torsionThresholds[1] &&
                   lig.num_rigids <= rigidThresholds[1] && lig.num_lig_pairs <= pairThresholds[1]) {
            mediumGroup.push_back(lig);
        } else if (lig.num_atoms <= atomThresholds[2] && lig.num_torsions <= torsionThresholds[2] &&
                   lig.num_rigids <= rigidThresholds[2] && lig.num_lig_pairs <= pairThresholds[2]) {
            largeGroup.push_back(lig);
        } else if (lig.num_atoms <= atomThresholds[3] && lig.num_torsions <= torsionThresholds[3] &&
                   lig.num_rigids <= rigidThresholds[3] && lig.num_lig_pairs <= pairThresholds[3]) {
            extraLargeGroup.push_back(lig);
        } else {
            overflowGroup.push_back(lig);
        }
    }
}
void printMaxValues(const std::vector<Ligand>& group) {
    int max_atoms = std::numeric_limits<int>::min();
    int max_torsions = std::numeric_limits<int>::min();
    int max_rigids = std::numeric_limits<int>::min();
    int max_lig_pairs = std::numeric_limits<int>::min();

    for (const auto& ligand : group) {
        max_atoms = std::max(max_atoms, ligand.num_atoms);
        max_torsions = std::max(max_torsions, ligand.num_torsions);
        max_rigids = std::max(max_rigids, ligand.num_rigids);
        max_lig_pairs = std::max(max_lig_pairs, ligand.num_lig_pairs);
    }

    std::cout << "Max num_atoms: " << max_atoms <<" Max num_torsions: " << max_torsions;
    std::cout << " Max num_rigids: " << max_rigids;
    std::cout << " Max num_lig_pairs: " << max_lig_pairs << std::endl;
    std::cout << "Group size: "<< group.size()<<std::endl;
}

template<typename Config>
int predict_peak_memory(int batch_size, int exhaustiveness, int all_atom2_numbers) {
    int64_t gpu_memory = 0;
    // precalculate
    gpu_memory += (int64_t)(1) * all_atom2_numbers * sizeof(precalculate_element_cuda_t_<Config>);

    // m_cuda_gpu
    gpu_memory += (int64_t)(1) * batch_size * sizeof(m_cuda_t_<Config>);
    // ig_cuda_gpu
    gpu_memory += sizeof(ig_cuda_t_<Config>);
    // p_cuda_gpu
    gpu_memory += (int64_t)(1) * batch_size * sizeof(p_cuda_t_<Config>);
    // rand_molec_struc_gpu
    gpu_memory += (int64_t)(1) * batch_size * exhaustiveness * Config::SIZE_OF_MOLEC_STRUC_;
    // results_gpu
    gpu_memory += (int64_t)(1) * batch_size * exhaustiveness * sizeof(output_type_cuda_t_<Config>);
    // m_cuda_global
    gpu_memory += (int64_t)(1) * batch_size * exhaustiveness * sizeof(m_cuda_t_<Config>);
    // h_cuda_global
    gpu_memory += (int64_t)(1) * batch_size * exhaustiveness * sizeof(matrix_d_<Config>);
    // change_aux
    gpu_memory += (int64_t)(6) * batch_size * exhaustiveness * sizeof(change_cuda_t_<Config>);
    // results_aux
    gpu_memory += (int64_t)(5) * batch_size * exhaustiveness * sizeof(output_type_cuda_t_<Config>);
    // pot_aux
    gpu_memory += (int64_t)(1) * batch_size * exhaustiveness * sizeof(pot_cuda_t_<Config>);
    // states
    gpu_memory
        += (int64_t)(1) * batch_size * exhaustiveness * 64;  // sizeof(curandStatePhilox4_32_10_t)

    return gpu_memory / (1024 * 1024);
}

int predict_peak_memory(int batch_size, int exhaustiveness, int all_atom2_numbers) {
    return predict_peak_memory<DefaultConfig>(batch_size, exhaustiveness, all_atom2_numbers);
}


typedef std::pair<std::string, model> named_model;
std::vector<std::string> gpu_out_name;

// --rank_by: mode-1 score used by --cutoff_score and --top_n: "total" (REMARK VINA RESULT),
// "inter" (REMARK INTER), "inter_per_heavy_atom" (REMARK INTER PER HEAVY ATOM) or "affinity"
// (REMARK TOTAL - W*AFF, which needs --affinity_model).
//
// --top_n and --cutoff_score both read this, so ranking by affinity makes the kept set the N
// best by the combined score. Ranking by total and rescoring afterwards would instead discard
// the molecules the rescoring exists to promote.
std::string rank_by = "total";

double ranking_score(const Vina &v, int ligand_id) {
    const output_type &pose = v.m_poses_gpu[ligand_id][0];
    if (rank_by == "inter") return pose.inter;
    if (rank_by == "inter_per_heavy_atom") {
        sz heavy_atoms = v.m_model_gpu[ligand_id].num_movable_heavy_atoms();
        return heavy_atoms > 0 ? pose.inter / heavy_atoms : 0;
    }
    if (rank_by == "affinity") {
        if (!v.has_affinity_model()) return pose.total;
        const double a = v.affinity_for_pose(v.m_model_gpu[ligand_id], pose.total);
        return pose.total - v.get_affinity_weight() * a;
    }
    return pose.total;
}

// --cutoff_score: write output files only for ligands whose mode-1 score (see --rank_by), as
// printed in the REMARK lines (3 decimals), is below the cutoff
bool use_cutoff_score = false;
double cutoff_score = 0;
size_t num_cutoff_scored = 0;  // docked ligands checked against the cutoff
size_t num_cutoff_passed = 0;
bool passes_cutoff_score(double score) {
    return std::round(score * 1000) / 1000 < cutoff_score;
}

// --top_n: keeps only the N best-scoring ligands' output files on disk. Each ligand's file is
// written when it enters the top N and deleted when a better ligand pushes it out, so disk
// usage stays at N files. Ranked by the mode-1 score selected with --rank_by.
class TopNHits {
public:
    explicit TopNHits(size_t n) : m_n(n) {}

    void write_summary(const std::string &out_dir) {
        std::vector<Hit> hits;
        while (!m_hits.empty()) {
            hits.push_back(m_hits.top());
            m_hits.pop();
        }
        std::reverse(hits.begin(), hits.end());  // best first
        std::string summary = out_dir + "/top_n_hits.tsv";
        ofile f(make_path(summary));
        f << "rank\t" << (rank_by == "total" ? "score" : rank_by) << "\tfile\n";
        VINA_RANGE(i, 0, hits.size())
        f << i + 1 << '\t' << std::fixed << std::setprecision(3) << hits[i].score << '\t'
          << get_filename(hits[i].path) << '\n';
        std::cout << "Top-N: kept " << hits.size() << " of " << m_offered
                  << (use_cutoff_score ? " ligands below the score cutoff" : " docked ligands")
                  << " (requested " << m_n << ", ranked by " << rank_by << " score)";
        if (!hits.empty())
            std::cout << ", scores " << std::fixed << std::setprecision(3) << hits.front().score
                      << " to " << hits.back().score;
        std::cout << "; ranking written to " << summary << std::endl;
    }

    // Write ligand_id's poses to path if its score ranks among the best N so far
    void offer(Vina &v, int ligand_id, double score, const std::string &path, int num_modes,
               double energy_range) {
        ++m_offered;
        bool full = m_hits.size() >= m_n;
        if (full && score >= m_hits.top().score) return;
        if (m_paths.count(path)) {
            std::cerr << "WARNING: --top_n: output name " << path
                      << " already used by another ligand; skipping this one.\n";
            return;
        }
        ofile f(make_path(path));
        f << v.get_poses_gpu(ligand_id, num_modes, energy_range);
        if (full) {
            boost::system::error_code ec;
            boost::filesystem::remove(m_hits.top().path, ec);
            m_paths.erase(m_hits.top().path);
            m_hits.pop();
        }
        m_hits.push(Hit{score, path});
        m_paths.insert(path);
    }

private:
    struct Hit {
        double score;
        std::string path;
        // Max-heap on score: the worst kept hit is on top; ties keep the earlier hit
        bool operator<(const Hit &o) const { return score < o.score; }
    };

    size_t m_n;
    size_t m_offered = 0;
    std::priority_queue<Hit> m_hits;
    std::unordered_set<std::string> m_paths;
};
TopNHits *top_n_hits = nullptr;  // set in main when --top_n is given

// --pick_highest_score: write only mode 1; the search still keeps --num_modes poses
bool pick_highest_score = false;

// Write a docked GPU batch, applying --cutoff_score and --top_n
void write_batch_results(Vina &v, const std::vector<std::string> &out_names, int num_modes,
                         double energy_range) {
    if (pick_highest_score) num_modes = 1;
    if (!use_cutoff_score && !top_n_hits) {
        v.write_poses_gpu(out_names, num_modes, energy_range);
        return;
    }
    VINA_RANGE(i, 0, out_names.size()) {
        const output_container &poses = v.m_poses_gpu[i];
        if (poses.empty() || !not_max(poses[0].e)) {
            std::cerr << "WARNING: Could not find any poses. No poses were written.\n";
            continue;
        }
        double score = ranking_score(v, i);
        if (use_cutoff_score) {
            ++num_cutoff_scored;
            if (!passes_cutoff_score(score)) continue;
            ++num_cutoff_passed;
        }
        if (top_n_hits) {
            top_n_hits->offer(v, i, score, out_names[i], num_modes, energy_range);
        } else {
            ofile f(make_path(out_names[i]));
            f << v.get_poses_gpu(i, num_modes, energy_range);
        }
    }
}

// --progress_line: progress line every `interval` docked ligands (0 = off). Within a set, ligands
// are docked by size group rather than in input order, so the report names the input range of the
// current set.
struct DockingProgress {
    size_t interval = 0;
    size_t total_docked = 0;
    size_t next_report = 0;
    int set_id = 0;
    size_t set_first = 0;  // 1-based input numbers of the set's first and last ligand
    size_t set_last = 0;
    size_t set_size = 0;   // ligands to dock in the set (failed parses excluded)
    size_t set_docked = 0;
    std::chrono::steady_clock::time_point run_start = std::chrono::steady_clock::now();

    void start_set(size_t first, size_t num_inputs, size_t size) {
        ++set_id;
        set_first = first;
        set_last = first + num_inputs - 1;
        set_size = size;
        set_docked = 0;
    }
    void add_batch(size_t n) {
        total_docked += n;
        set_docked += n;
        if (interval == 0 || (total_docked < next_report && set_docked < set_size)) return;
        while (next_report <= total_docked) next_report += interval;
        // counters padded to the width of the set size; elapsed time since the start of the run
        int width = std::to_string(set_size).size();
        long long seconds = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::steady_clock::now() - run_start)
                                .count();
        std::ostringstream elapsed;
        elapsed << std::setw(6) << seconds / 60 << "m" << std::setw(2) << std::setfill('0')
                << seconds % 60 << "s";
        std::cout << "Progress: " << std::setw(width) << total_docked << " ligands docked; set "
                  << set_id << " (input ligands " << set_first << "-" << set_last
                  << "): " << std::setw(width) << set_docked << " of " << set_size
                  << " docked in " << elapsed.str() << std::endl;
    }
} docking_progress;

template<typename Config>
void template_batch_docking(Vina &v,std::vector<named_model> &all_ligands,std::vector<Ligand> &sized_group,
                        std::string batch_type,int exhaustiveness,float max_memory,
                        float receptor_atom_numbers,std::string out_dir,int num_modes,
                        double min_rmsd,int max_evals,int max_step,int seed, int refine_step,bool local_only,
                        double energy_range){
    int processed_ligands = 0;
    int batch_id = 0 ;
    while (processed_ligands < sized_group.size()) {
        std::cout << batch_type<< std::endl;
        printMaxValues(sized_group);
        ++batch_id;
        auto start = std::chrono::system_clock::now();
        Vina v1(v);  // reuse init'ed maps
        int batch_size = 0;
        int all_atom2_numbers = 0;         // total number of atom^2 in current batch
        std::vector<model> batch_ligands;  // ligands in current batch
        while (predict_peak_memory<Config>(batch_size, exhaustiveness, all_atom2_numbers)
                    < max_memory
                && processed_ligands + batch_size < sized_group.size()) {
            batch_ligands.emplace_back(
                all_ligands[sized_group[processed_ligands + batch_size].index].second);
            int next_atom_numbers
                = batch_ligands.back().get_atoms().size() + receptor_atom_numbers;
            int next_atom2_numbers
                = next_atom_numbers * next_atom_numbers;  // Memory ~ atom numbers^2
            all_atom2_numbers += next_atom2_numbers;
            batch_size++;
        }
        DEBUG_PRINTF("batch size=%d, all_atom2_numbers=%d\n", batch_size,
                        all_atom2_numbers);

        std::cout <<batch_type<< " Batch " << batch_id << " size: " << batch_size << std::endl;
        std::vector<std::string> batch_ligand_names;
        for (int i = processed_ligands; i < processed_ligands + batch_size; i++) {
            batch_ligand_names.push_back(all_ligands[sized_group[i].index].first);
        }
        processed_ligands += batch_size;
        gpu_out_name = {};
        VINA_RANGE(i, 0, batch_ligand_names.size()) {
            gpu_out_name.push_back(
                default_output(get_filename(batch_ligand_names[i]), out_dir));
        }
        v1.set_ligand_from_object_gpu(batch_ligands);
        
        v1.global_search_gpu<Config>(exhaustiveness, num_modes, min_rmsd, max_evals, max_step,
                                batch_ligand_names.size(), (unsigned long long)seed,
                                refine_step, local_only);
                                
        
        
        write_batch_results(v1, gpu_out_name, num_modes, energy_range);
        auto end = std::chrono::system_clock::now();
        std::cout << "Batch " << batch_id << " running time: "
                    << std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                            .count()
                    << "ms" << std::endl;
        docking_progress.add_batch(batch_size);
    }
    }
// Dock each reference ligand against the map built from the reference ligand(s) ("self-docking",
// a self 3D similarity search in similarity mode) and report it on stdout: the file name followed
// by the mode-1 REMARK lines from VINA RESULT to SMILES. No pose files are written.
void self_dock_reference_ligands(Vina &v, const std::vector<std::string> &reference_ligand_names,
                                 bool keep_H, int exhaustiveness, int num_modes, double min_rmsd,
                                 int max_evals, int max_step, int seed, int refine_step,
                                 double energy_range) {
    std::cout << "\nSelf-docking of the reference ligand(s):" << std::endl;
    for (const auto &name : reference_ligand_names) {
        std::vector<model> ligands;
        ligands.emplace_back(parse_ligand_from_file_no_failure(
            name, v.m_scoring_function->get_atom_typing(), keep_H));
        std::cout << "\n" << name << std::endl;
        if (ligands[0].ligands.empty()) {
            std::cout << "WARNING: could not be parsed; not self-docked." << std::endl;
            continue;
        }
        Vina v1(v);  // keeps the maps; the poses stay in this copy
        v1.m_verbosity = 0;  // only the lines below, no per-pose table
        v1.enable_gpu();
        v1.set_ligand_from_object_gpu(ligands);
        v1.global_search_gpu(exhaustiveness, num_modes, min_rmsd, max_evals, max_step, 1,
                             (unsigned long long)seed, refine_step, false, true);
        // The REMARK lines of mode 1, up to and including the plain "REMARK SMILES" line
        std::istringstream poses(v1.get_poses_gpu(0, 1, energy_range));
        std::string line;
        while (std::getline(poses, line)) {
            if (!starts_with(line, "REMARK")) continue;
            std::cout << line << "\n";
            if (starts_with(line, "REMARK SMILES ") && !starts_with(line, "REMARK SMILES IDX"))
                break;
        }
        std::cout << std::flush;
    }
    std::cout << std::endl;
}

// Classify a set of parsed ligands by size and dock each size group in GPU batches
// first_input: 1-based input number of all_ligands[0], for progress reports
void dock_ligand_set(Vina &v, std::vector<named_model> &all_ligands, size_t first_input,
                     int exhaustiveness, float max_memory, int receptor_atom_numbers, const std::string &out_dir,
                     int num_modes, double min_rmsd, int max_evals, int max_step, int seed,
                     int refine_step, bool local_only, double energy_range) {
    // Ligands that failed to parse are empty models (the parser already reported them);
    // drop them, since the size classification below needs ligands[0]
    size_t num_parsed = all_ligands.size();
    all_ligands.erase(std::remove_if(all_ligands.begin(), all_ligands.end(),
                                     [](const named_model &l) { return l.second.ligands.empty(); }),
                      all_ligands.end());
    if (all_ligands.size() < num_parsed)
        std::cout << "Skipped " << num_parsed - all_ligands.size()
                  << " ligand(s) that failed to parse" << std::endl;
    if (all_ligands.empty()) return;
    docking_progress.start_set(first_input, num_parsed, all_ligands.size());
    int processed_ligands = 0;
    int batch_id = 0;
    std::vector<size_t>num_atoms_vector(all_ligands.size());
    std::vector<size_t>num_torsions_vector(all_ligands.size());
    std::vector<size_t>num_rigids_vector(all_ligands.size());
    std::vector<size_t>num_lig_pairs_vector(all_ligands.size());
    size_t max_num_atoms = 0;
    size_t max_num_ligands = 0;
    size_t max_num_torsions = 0;
    size_t max_num_rigids = 0;
    size_t max_num_lig_pairs = 0;
    printf("all_ligands.size():%ld\n",all_ligands.size());
    for (int i = 0; i <  all_ligands.size(); ++i) {
        // printf("i=:%d\n",i);
        num_atoms_vector.at(i) = all_ligands[i].second.num_atoms();
        num_torsions_vector.at(i)=sum(all_ligands[i].second.ligands.count_torsions());
        num_rigids_vector.at(i)=all_ligands[i].second.ligands[0].children.size();
        num_lig_pairs_vector.at(i)=all_ligands[i].second.num_internal_pairs();
        max_num_atoms = std::max(max_num_atoms, num_atoms_vector.at(i));
        max_num_torsions = std::max(max_num_torsions, num_torsions_vector.at(i));
        max_num_rigids = std::max(max_num_rigids,num_rigids_vector.at(i));
        max_num_lig_pairs = std::max(max_num_lig_pairs,num_lig_pairs_vector.at(i));
    }
    
    printf("max_num_atoms:%ld\n",max_num_atoms);
    printf("max_num_torsions:%ld\n",max_num_torsions);
    printf("max_num_rigids:%ld\n",max_num_rigids);
    printf("max_num_lig_pairs:%ld\n",max_num_lig_pairs);
    std::vector<Ligand> ligands;
    for (int i = 0; i < all_ligands.size(); i++) {
        Ligand lig;
        lig.num_atoms = num_atoms_vector.at(i);
        lig.num_torsions = num_torsions_vector.at(i);
        lig.num_rigids = num_rigids_vector.at(i);
        lig.num_lig_pairs = num_lig_pairs_vector.at(i);
        lig.index = i;
        lig.score = calculateScore(lig);
        ligands.push_back(lig);
    }

    std::vector<Ligand> smallGroup;
    std::vector<Ligand> mediumGroup;
    std::vector<Ligand> largeGroup;
    std::vector<Ligand> extraLargeGroup;
    std::vector<Ligand> maxGroup;
    classifyLigands(ligands,smallGroup,mediumGroup,largeGroup,extraLargeGroup,maxGroup);
    std::cout << "Small Group:" << std::endl;
    printMaxValues(smallGroup);
    
    std::cout << "Medium Group:" << std::endl;
    if (!mediumGroup.empty()) printMaxValues(mediumGroup);
    
    std::cout << "Large Group:" << std::endl;
    if (!largeGroup.empty()) printMaxValues(largeGroup);
    
    std::cout << "Extra Large Group:" << std::endl;
    if (!extraLargeGroup.empty()) printMaxValues(extraLargeGroup);
    int processed_ligands_smile = 0;
    int smile_batch_id = 0;
    int processed_ligands_medium = 0;
    int medium_batch_id = 0;
    int processed_ligands_large = 0;
    int large_batch_id = 0;
    int processed_ligands_extra_large = 0;
    int extra_larg_batch_id = 0;
    template_batch_docking<SmallConfig>(v,all_ligands,smallGroup,"Small",exhaustiveness, max_memory,
            receptor_atom_numbers, out_dir, num_modes,
            min_rmsd,max_evals,max_step,seed, refine_step, local_only, energy_range);
    template_batch_docking<MediumConfig>(v,all_ligands,mediumGroup,"Medium",exhaustiveness, max_memory,
            receptor_atom_numbers, out_dir, num_modes,
            min_rmsd,max_evals,max_step,seed, refine_step, local_only, energy_range);
    template_batch_docking<LargeConfig>(v,all_ligands,largeGroup,"Large",exhaustiveness, max_memory,
            receptor_atom_numbers, out_dir, num_modes,
            min_rmsd,max_evals,max_step,seed, refine_step, local_only, energy_range);
    template_batch_docking<ExtraLargeConfig>(v,all_ligands,extraLargeGroup,"Extra Large",exhaustiveness, max_memory,
            receptor_atom_numbers, out_dir, num_modes,
            min_rmsd,max_evals,max_step,seed, refine_step, local_only, energy_range);
    template_batch_docking<MaxConfig>(v,all_ligands,maxGroup,"Max",exhaustiveness, max_memory,
            receptor_atom_numbers, out_dir, num_modes,
            min_rmsd,max_evals,max_step,seed, refine_step, local_only, energy_range);
}

int main(int argc, char* argv[]) {
    install_fatal_signal_handlers();
    using namespace boost::program_options;
    const std::string git_version = VERSION;
    const std::string version_string = "UniDock-Pro+ " + git_version;

    const char* udp_logo = R"UDP(
 _   _     ____     _____      
| | | |   |  _ \   |  __ \     |
| | | |   | | | |  | |__) | +++++++
| |_| |   | |_| |  |  ___/     |
|_____|   |____/   |_|   

    U        D        P        +
)UDP";
    const std::string error_message
        = "\n\n\
Please report bugs through the Issue Tracker on GitHub \n\
(https://github.com/incicadd/UniDock-Pro-Plus/issues), so\n\
that this problem can be resolved. The reproducibility of the\n\
error may be vital, so please remember to include the following in\n\
your problem report:\n\
* the EXACT error message,\n\
* your version of the program,\n\
* the type of computer system you are running it on,\n\
* all command line options,\n\
* configuration file (if used),\n\
* ligand file as PDBQT,\n\
* receptor file as PDBQT,\n\
* flexible side chains file as PDBQT (if used),\n\
* output file as PDBQT (if any),\n\
* input (if possible),\n\
* random seed the program used (this is printed when the program starts).\n\
\n\
Thank you!\n";

    const std::string cite_message
        = "\n\
UniDock-Pro+ is a modified version of UniDock-Pro. If you used it in your \n\
work, please cite the original program and the methods it builds on:      \n \
\n\
Yu, Y., Cai, C., Wang, J., Bo, Z., Zhu, Z., & Zheng, H. (2023). \n\
UniDock-Pro: GPU-Accelerated Docking Enables Ultralarge Virtual Screening. \n\
Journal of Chemical Theory and Computation.                    \n\
https://doi.org/10.1021/acs.jctc.2c01145                       \n\
\n\
Tang, S., Chen, R., Lin, M., Lin, Q., Zhu, Y., Ding, J., ... & Wu, J. (2022). \n\
Accelerating autodock vina with gpus. Molecules, 27(9), 3041. \n\
DOI 10.3390/molecules27093041                                 \n\
\n\
J. Eberhardt, D. Santos-Martins, A. F. Tillack, and S. Forli  \n\
AutoDock Vina 1.2.0: New Docking Methods, Expanded Force      \n\
Field, and Python Bindings, J. Chem. Inf. Model. (2021)       \n\
DOI 10.1021/acs.jcim.1c00203                                  \n\
\n\
O. Trott, A. J. Olson,                                        \n\
AutoDock Vina: improving the speed and accuracy of docking    \n\
with a new scoring function, efficient optimization and        \n\
multithreading, J. Comp. Chem. (2010)                         \n\
DOI 10.1002/jcc.21334                                         \n\
\n\
Please refer to https://github.com/incicadd/UniDock-Pro-Plus/ for \n\
bug reporting, license agreements, and more information.      \n";

    try {
        std::string rigid_name;
        std::string flex_name;
        std::string config_name;
        std::string out_name;
        std::vector<std::string> gpu_out_name;
        std::string out_dir;
        std::string out_maps;
        std::vector<std::string> ligand_names;
        std::string ligand_index;  // path to a text file, containing paths to ligands files
        std::string ligand_dir;    // directory containing pdbqt ligand files
        std::vector<std::string> ligand_archives;  // archives (.tar.gz, .zip, ...) of pdbqt files
        std::vector<std::string> batch_ligand_names;
        std::vector<std::string> gpu_batch_ligand_names;
        // SDF support removed
        std::string maps;
        std::string sf_name = "vina";
        std::string search_mode;
        double center_x;
        double center_y;
        double center_z;
        double size_x;
        double size_y;
        double size_z;
        int seed = 0;
        int exhaustiveness = 8;
        int max_evals = 0;
        int verbosity = 1;
        int num_modes = 9;
        double min_rmsd = 1.0;
        double energy_range = 3.0;
        double grid_spacing = 0.375;
        double buffer_size = 4;
        int max_step = 0;
        int max_gpu_memory = 0;
        int refine_step = 5;
        int top_n = 0;
        std::string affinity_model_path;
        double affinity_weight = 1.0;
        long long progress_line = 0;
        long long skip_ligands = 0;

        // vina weights
        double weight_gauss1 = -0.035579;
        double weight_gauss2 = -0.005156;
        double weight_repulsion = 0.840245;
        double weight_hydrophobic = -0.035069;
        double weight_hydrogen = -0.587439;
        double weight_rot = 0.05846;
        // post-docking electrostatic rescoring, off unless asked for
        double elec_weight = 0.0;

        // vinardo weights
        double weight_vinardo_gauss1 = -0.045;
        double weight_vinardo_repulsion = 0.8;
        double weight_vinardo_hydrophobic = -0.035;
        double weight_vinardo_hydrogen = -0.600;

        // macrocycle closure
        double weight_glue = 50.000000;  // linear attraction

        bool score_only = false;
        bool local_only = false;
        bool no_refine = false;
        bool force_even_voxels = false;
        bool randomize_only = false;
        bool help = false;
        bool help_advanced = false;
        bool version = false;  // FIXME
        bool autobox = false;
        bool no_zero_guard = false;  // disable zero-guard in hybrid mode
        variables_map vm;

        bool keep_H = true;

        // score only in batch
        std::string score_file("scores.txt");

        positional_options_description positional;  // remains empty
        // GPU Device id to use
        int device_id = 0;

        std::vector<std::string> reference_ligand_names;  // multiple reference ligands

        options_description inputs("Input");
        inputs.add_options()("receptor", value<std::string>(&rigid_name),
                             "rigid part of the receptor (PDBQT or PDB)")(
            "flex", value<std::string>(&flex_name), "flexible side chains, if any (PDBQT or PDB)")(
            "ligand", value<std::vector<std::string> >(&ligand_names)->multitoken(),
            "ligand (PDBQT)")("ligand_index", value<std::string>(&ligand_index),
                              "file containing paths to ligands (PDBQT)")(
            "ligand_dir", value<std::string>(&ligand_dir),
            "directory containing ligands (PDBQT files)")(
            "ligand_archive", value<std::vector<std::string> >(&ligand_archives)->multitoken(),
            "archive(s) of ligand PDBQT files (.tar, .tar.gz, .tgz, .tar.xz, .tar.zst, .zip); "
            "read directly without extracting, '-' reads from stdin")(
            "reference_ligand", value<std::vector<std::string> >(&reference_ligand_names)->multitoken(),
            "reference ligand(s) for similarity-guided docking (PDBQT), supports multiple files")(
            "batch", value<std::vector<std::string> >(&batch_ligand_names)->multitoken(),
            "batch ligand (PDBQT)")(
            "gpu_batch", value<std::vector<std::string> >(&gpu_batch_ligand_names)->multitoken(),
            "gpu batch ligand (PDBQT)")

            ("scoring", value<std::string>(&sf_name)->default_value(sf_name),
             "scoring function (vina or vinardo)");
        // options_description search_area("Search area (required, except with --score_only)");
        options_description search_area("Search space (required)");
        search_area.add_options()(
            "maps", value<std::string>(&maps),
            "affinity maps for the vina scoring function")(
            "center_x", value<double>(&center_x), "X coordinate of the center (Angstrom)")(
            "center_y", value<double>(&center_y), "Y coordinate of the center (Angstrom)")(
            "center_z", value<double>(&center_z), "Z coordinate of the center (Angstrom)")(
            "size_x", value<double>(&size_x), "size in the X dimension (Angstrom)")(
            "size_y", value<double>(&size_y), "size in the Y dimension (Angstrom)")(
            "size_z", value<double>(&size_z), "size in the Z dimension (Angstrom)")(
            "autobox", bool_switch(&autobox),
            "set maps dimensions based on input ligand(s) (for --score_only and --local_only)");
        // options_description outputs("Output prefixes (optional - by default, input names are
        // stripped of .pdbqt\nare used as prefixes. _001.pdbqt, _002.pdbqt, etc. are appended to
        // the prefixes to produce the output names");
        options_description outputs("Output (optional)");
        outputs.add_options()(
            "out", value<std::string>(&out_name),
            "output models (PDBQT), the default is chosen based on the ligand file name")(
            "dir", value<std::string>(&out_dir), "output directory for batch mode")(
            "write_maps", value<std::string>(&out_maps),
            "output filename (directory + prefix name) for maps. Option --force_even_voxels may be "
            "needed to comply with .map format");
        options_description advanced("Advanced options (see the manual)");
        advanced.add_options()("device_id", value<int>(&device_id)->default_value(0),
                               "GPU device id to use (default 0)")(
            "score_only", bool_switch(&score_only), "score only - search space can be omitted")(
            "score_file", value<std::string>(&score_file)->default_value(score_file),
            "score only output file in batch mode, with 'score_only' option")(
            "local_only", bool_switch(&local_only), "do local search only")(
            "no_refine", bool_switch(&no_refine),
            "when --receptor is provided, do not use explicit receptor atoms (instead of "
            "precalculated grids) for: (1) local optimization and scoring after docking, (2) "
            "--local_only jobs, and (3) --score_only jobs")(
            "force_even_voxels", bool_switch(&force_even_voxels),
            "calculated grid maps will have an even number of voxels (intervals) in each dimension "
            "(odd number of grid points)")("randomize_only", bool_switch(&randomize_only),
                                           "randomize input, attempting to avoid clashes")(
            "reference_ligand_scale", value<double>()->default_value(1.0),
            "scaling factor for reference ligand LJ parameters")(
            "no_zero_guard", bool_switch(&no_zero_guard),
            "disable zero-guard in hybrid mode (by default, attractive ligand potential is zeroed "
            "where receptor potential is zero)")(

            "weight_gauss1", value<double>(&weight_gauss1)->default_value(weight_gauss1),
            "gauss_1 weight")(
                "weight_gauss2", value<double>(&weight_gauss2)->default_value(weight_gauss2),
                "gauss_2 weight")("weight_repulsion",
                                  value<double>(&weight_repulsion)->default_value(weight_repulsion),
                                  "repulsion weight")(
                "weight_hydrophobic",
                value<double>(&weight_hydrophobic)->default_value(weight_hydrophobic),
                "hydrophobic weight")(
                "weight_hydrogen", value<double>(&weight_hydrogen)->default_value(weight_hydrogen),
                "Hydrogen bond weight")(
                "weight_rot", value<double>(&weight_rot)->default_value(weight_rot), "N_rot weight")(
                "elec_weight", value<double>(&elec_weight)->default_value(0.0),
                "weight for post-docking electrostatic rescoring (0 = off). Writes REMARK ELEC "
                "and REMARK TOTAL + ELEC into each pose, from the partial charges carried by the "
                "input pdbqt files. Those charges must actually be present: OpenBabel writes "
                "zeros unless partial charges are requested, and the term is then silently zero.")

                ("weight_vinardo_gauss1",
                 value<double>(&weight_vinardo_gauss1)->default_value(weight_vinardo_gauss1),
                 "Vinardo gauss_1 weight")("weight_vinardo_repulsion",
                                           value<double>(&weight_vinardo_repulsion)
                                               ->default_value(weight_vinardo_repulsion),
                                           "Vinardo repulsion weight")(
                    "weight_vinardo_hydrophobic",
                    value<double>(&weight_vinardo_hydrophobic)
                        ->default_value(weight_vinardo_hydrophobic),
                    "Vinardo hydrophobic weight")(
                    "weight_vinardo_hydrogen",
                    value<double>(&weight_vinardo_hydrogen)->default_value(weight_vinardo_hydrogen),
                    "Vinardo Hydrogen bond weight")(
                    "weight_vinardo_rot", value<double>(&weight_rot)->default_value(weight_rot),
                    "Vinardo N_rot weight")


                        ("weight_glue", value<double>(&weight_glue)->default_value(weight_glue),
                         "macrocycle glue weight")("keep_nonpolar_H",
                                             bool_switch(&keep_H)->default_value(keep_H),
                                             "keep non polar H in input")

            ;
        options_description misc("Misc (optional)");
        misc.add_options()(
            "seed", value<int>(&seed)->default_value(0), "explicit random seed")(
            "exhaustiveness", value<int>(&exhaustiveness)->default_value(8),
            "exhaustiveness of the global search (roughly proportional to time): 1+")(
            "max_evals", value<int>(&max_evals)->default_value(0),
            "number of evaluations in each MC run (if zero, which is the default, the number of MC "
            "steps is based on heuristics)")("num_modes", value<int>(&num_modes)->default_value(9),
                                             "maximum number of binding modes to generate")(
            "min_rmsd", value<double>(&min_rmsd)->default_value(1.0),
            "minimum RMSD between output poses")(
            "energy_range", value<double>(&energy_range)->default_value(3.0),
            "maximum energy difference between the best binding mode and the worst one displayed "
            "(kcal/mol)")("spacing", value<double>(&grid_spacing)->default_value(0.375),
                          "grid spacing (Angstrom)")(
            "verbosity", value<int>(&verbosity)->default_value(1),
            "verbosity (0=no output, 1=normal, 2=verbose)")(
            "max_step", value<int>(&max_step)->default_value(0),
            "maximum number of steps in each MC run (if zero, which is the default, the number of "
            "MC steps is based on heuristics)")("refine_step",
                                                value<int>(&refine_step)->default_value(3),
                                                "number of steps in refinement, default=5")(
            "progress_line", value<long long>(&progress_line)->default_value(0),
            "batch mode: print a progress line every N docked ligands (default=0, off)")(
            "skip_ligands", value<long long>(&skip_ligands)->default_value(0),
            "batch mode: skip the first N input ligands, e.g. to resume an interrupted run; "
            "inputs are counted in order --ligand_index, --ligand_dir, --ligand_archive "
            "(default=0)")(
            "top_n", value<int>(&top_n)->default_value(0),
            "batch mode: keep output files only for the N best-scoring ligands (mode-1 score, "
            "see --rank_by); "
            "files are deleted when better ligands replace them, and a ranking is written to "
            "<dir>/top_n_hits.tsv (default=0, write all)")(
            "cutoff_score", value<double>(&cutoff_score),
            "batch mode: write output files only for ligands whose mode-1 score (REMARK VINA "
            "RESULT, or see --rank_by) is below this value, e.g. -9.0; can be combined with "
            "--top_n")(
            "affinity_model", value<std::string>(&affinity_model_path),
            "rescoring model trained on measured binding constants (see "
            "models/affinity_v1_native.txt); adds REMARK AFFINITY and REMARK TOTAL - W*AFF, "
            "and makes --rank_by affinity available, which must be passed to rank by it. "
            "Needs a receptor, so it is unavailable in "
            "similarity search")(
            "affinity_weight", value<double>(&affinity_weight)->default_value(1.0),
            "weight on the predicted affinity, used by --rank_by affinity (default=1.0)")(
            "rank_by", value<std::string>(&rank_by)->default_value("total"),
            "score used by --cutoff_score and --top_n: total (REMARK VINA RESULT), inter "
            "(REMARK INTER) or inter_per_heavy_atom (REMARK INTER PER HEAVY ATOM)")(
            "pick_highest_score", bool_switch(&pick_highest_score),
            "write only the best binding mode (mode 1) of each ligand; unlike --num_modes 1, "
            "this does not change the search")(
            "max_gpu_memory", value<int>(&max_gpu_memory)->default_value(0),
            "maximum gpu memory to use (default=0, use all available GPU memory to optain maximum "
            "batch size)")(
            "search_mode", value<std::string>(&search_mode),
            "search mode of vina (fast, balance, detail), using recommended settings of "
            "exhaustiveness and search steps; the higher the computational complexity, the higher "
            "the accuracy, but the larger the computational cost")

            ;
        options_description config("Configuration file (optional)");
        config.add_options()("config", value<std::string>(&config_name),
                             "the above options can be put here");
        options_description info("Information (optional)");
        info.add_options()("help", bool_switch(&help), "display usage summary")(
            "help_advanced", bool_switch(&help_advanced),
            "display usage summary with advanced options")("version", bool_switch(&version),
                                                           "display program version");
        options_description desc, desc_config, desc_simple;
        desc.add(inputs)
            .add(search_area)
            .add(outputs)
            .add(advanced)
            .add(misc)
            .add(config)
            .add(info);
        desc_config.add(inputs).add(search_area).add(outputs).add(advanced).add(misc);
        desc_simple.add(inputs).add(search_area).add(outputs).add(misc).add(config).add(info);

        std::cout << udp_logo << '\n';
        std::cout << version_string << '\n';
        try {
            // store(parse_command_line(argc, argv, desc, command_line_style::default_style ^
            // command_line_style::allow_guessing), vm);
            store(command_line_parser(argc, argv)
                      .options(desc)
                      .style(command_line_style::default_style ^ command_line_style::allow_guessing)
                      .positional(positional)
                      .run(),
                  vm);
            notify(vm);
        } catch (boost::program_options::error& e) {
            std::cerr << "Command line parse error: " << e.what() << '\n'
                      << "\nCorrect usage:\n"
                      << desc_simple << '\n';
            return 1;
        }

        if (vm.count("config")) {
            try {
                path name = make_path(config_name);
                ifile config_stream(name);
                store(parse_config_file(config_stream, desc_config), vm);
                notify(vm);
            } catch (boost::program_options::error& e) {
                std::cerr << "Configuration file parse error: " << e.what() << '\n'
                          << "\nCorrect usage:\n"
                          << desc_simple << '\n';
                return 1;
            }
        }

        if (help) {
            std::cout << desc_simple << '\n';
            return 0;
        }

        if (help_advanced) {
            std::cout << desc << '\n';
            return 0;
        }

        if (version) {
            return 0;
        }

        if (verbosity > 0) {
            std::cout << cite_message << '\n';
        }

        if (vm.count("receptor") && vm.count("maps")) {
            std::cerr << "ERROR: Cannot specify both receptor and affinity maps at the same time, "
                         "--flex argument is allowed with receptor or maps.\n";
            exit(EXIT_FAILURE);
        }

        if (vm.count("search_mode")) {
            if (search_mode.compare("balance") == 0 || search_mode.compare("balanced") == 0) {
                exhaustiveness = 384;
                max_step = 40;
            }
            if (search_mode.compare("fast") == 0) {
                exhaustiveness = 128;
                max_step = 20;
            }
            if (search_mode.compare("detail") == 0 || search_mode.compare("detailed") == 0) {
                exhaustiveness = 512;
                max_step = 40;
            }
        } else if ((vm.count("gpu_batch") || vm.count("ligand_index") || vm.count("ligand_dir")
                    || vm.count("ligand_archive"))
                   && vm["exhaustiveness"].defaulted()) {
            exhaustiveness = 384;
            max_step = 40;
        }


        // 在程序逻辑部分添加模式判断
        double reference_ligand_scale = 1.0;
        bool pure_docking = false;
        bool similarity_searching = false;
        bool hybrid_mode = false;

        // 获取权重参数
        if (vm.count("reference_ligand_scale")) {
            reference_ligand_scale = vm["reference_ligand_scale"].as<double>();
        }

        // 根据参数存在情况判断模式 (reference_ligand_names is already populated)
        bool has_reference_ligands = !reference_ligand_names.empty();
        if (vm.count("receptor") && !has_reference_ligands) {
            pure_docking = true;
        } else if (!vm.count("receptor") && !vm.count("maps") && has_reference_ligands) {
            similarity_searching = true;
            // no_refine = true;
        } else if (vm.count("receptor") && has_reference_ligands) {
            hybrid_mode = true;
        }

        // 修改原始验证逻辑，考虑reference_ligand的情况
        if (sf_name.compare("vina") == 0 || sf_name.compare("vinardo") == 0) {
            if (!vm.count("receptor") && !vm.count("maps") && !has_reference_ligands) {
                std::cerr << desc_simple
                          << "ERROR: Either the receptor, affinity maps, or a reference ligand must be specified.\n";
                exit(EXIT_FAILURE);
            }
        } else {
            std::cerr << desc_simple << "Scoring function " << sf_name << " unknown.\n";
            exit(EXIT_FAILURE);
        }

        // 输出选择的模式
        if (verbosity > 0) {
            if (pure_docking) {
                std::cout << "Mode: Pure docking\n";
            } else if (similarity_searching) {
                std::cout << "Mode: Similarity searching\n";
                std::cout << "Reference ligands (" << reference_ligand_names.size() << "): ";
                for (size_t i = 0; i < reference_ligand_names.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << reference_ligand_names[i];
                }
                std::cout << "\n";
                std::cout << "Reference ligand scale: " << reference_ligand_scale << "\n";
            } else if (hybrid_mode) {
                std::cout << "Mode: Hybrid (docking + similarity)\n";
                std::cout << "Reference ligands (" << reference_ligand_names.size() << "): ";
                for (size_t i = 0; i < reference_ligand_names.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << reference_ligand_names[i];
                }
                std::cout << "\n";
                std::cout << "Reference ligand scale: " << reference_ligand_scale << "\n";
            }
        }

        if (!vm.count("ligand") && !vm.count("batch") && !vm.count("gpu_batch")
            && !vm.count("ligand_index") && !vm.count("ligand_dir") && !vm.count("ligand_archive")) {
            std::cerr << desc_simple << "\n\nERROR: Missing ligand(s).\n";
            exit(EXIT_FAILURE);
        } else if (vm.count("ligand")
                   && (vm.count("batch") || vm.count("gpu_batch") || vm.count("ligand_index")
                       || vm.count("ligand_dir") || vm.count("ligand_archive"))) {
            std::cerr << desc_simple
                      << "\n\nERROR: Can't use --ligand together with batch inputs (--batch, "
                         "--gpu_batch, --ligand_index, --ligand_dir, --ligand_archive).\n";
            exit(EXIT_FAILURE);
        } else if ((vm.count("batch") || vm.count("gpu_batch") || vm.count("ligand_index")
                    || vm.count("ligand_dir") || vm.count("ligand_archive"))
                   && !vm.count("dir")) {
            std::cerr << desc_simple
                      << "\n\nERROR: Need to specify an output directory for batch mode.\n";
            exit(EXIT_FAILURE);
        } else if (vm.count("dir")) {
            if (!is_directory(out_dir)) {
                // Create the output directory if it does not exist
                boost::filesystem::create_directories(out_dir);
            }
        } else if (vm.count("ligand") && vm.count("dir")) {
            std::cerr << "WARNING: In ligand mode, --dir argument is ignored.\n";
        }

        if (top_n < 0) {
            std::cerr << "ERROR: --top_n must be 0 (write all) or a positive number.\n";
            exit(EXIT_FAILURE);
        } else if (top_n > 0 && (vm.count("ligand") || score_only)) {
            std::cerr << "WARNING: --top_n only applies to batch docking; it is ignored with "
                         "--ligand and --score_only.\n";
        }
        if (progress_line < 0 || skip_ligands < 0) {
            std::cerr << "ERROR: --progress_line and --skip_ligands must be 0 or positive.\n";
            exit(EXIT_FAILURE);
        }
        docking_progress.interval = progress_line;
        docking_progress.next_report = progress_line;
        use_cutoff_score = vm.count("cutoff_score") > 0;
        if (rank_by != "total" && rank_by != "inter" && rank_by != "inter_per_heavy_atom"
            && rank_by != "affinity") {
            std::cerr << "ERROR: --rank_by must be total, inter, inter_per_heavy_atom or "
                         "affinity.\n";
            exit(EXIT_FAILURE);
        }
        if (use_cutoff_score && (vm.count("ligand") || score_only)) {
            std::cerr << "WARNING: --cutoff_score only applies to batch docking; it is ignored "
                         "with --ligand and --score_only.\n";
        }

        if (!score_only) {
            if (!vm.count("out") && ligand_names.size() == 1) {
                out_name = default_output(ligand_names[0]);
                std::cout << "Output will be " << out_name << '\n';
            } else if (!vm.count("out") && ligand_names.size() >= 1) {
                std::cerr << desc_simple
                          << "\n\nERROR: Output name must be defined when docking simultaneously "
                             "multiple ligands.\n";
                exit(EXIT_FAILURE);
            }
        }

#ifndef UDP_WITH_LIBARCHIVE
        if (vm.count("ligand_archive")) {
            std::cerr << "ERROR: --ligand_archive is not available: udp was built without "
                         "libarchive (UDP_WITH_LIBARCHIVE=OFF).\n";
            exit(EXIT_FAILURE);
        }
#endif

        // read ligands from index file
        // will append to `batch` if used together
        if (vm.count("ligand_index")) {
            std::ifstream index_file(ligand_index);
            if (!index_file.is_open()) {
                throw file_error(ligand_index, true);
            }
            std::string ligand_name;
            while (index_file >> ligand_name) {
                gpu_batch_ligand_names.push_back(ligand_name);
            }
            index_file.close();
        }

        // read ligands from directory
        if (vm.count("ligand_dir")) {
            boost::filesystem::path dir_path(ligand_dir);
            if (!boost::filesystem::exists(dir_path)) {
                std::cerr << "ERROR: ligand_dir does not exist: " << ligand_dir << "\n";
                exit(EXIT_FAILURE);
            }
            if (!boost::filesystem::is_directory(dir_path)) {
                std::cerr << "ERROR: ligand_dir is not a directory: " << ligand_dir << "\n";
                exit(EXIT_FAILURE);
            }

            std::vector<std::string> pdbqt_files;
            for (boost::filesystem::directory_iterator it(dir_path);
                 it != boost::filesystem::directory_iterator(); ++it) {
                if (boost::filesystem::is_regular_file(*it)) {
                    std::string ext = it->path().extension().string();
                    if (ext == ".pdbqt") {
                        pdbqt_files.push_back(it->path().string());
                    }
                }
            }

            // Sort files for reproducibility
            std::sort(pdbqt_files.begin(), pdbqt_files.end());

            if (pdbqt_files.empty()) {
                std::cerr << "ERROR: No .pdbqt files found in ligand_dir: " << ligand_dir << "\n";
                exit(EXIT_FAILURE);
            }

            for (const auto& f : pdbqt_files) {
                gpu_batch_ligand_names.push_back(f);
            }

            if (verbosity > 0) {
                std::cout << "Found " << pdbqt_files.size() << " ligands in " << ligand_dir << "\n";
            }
        }

        if (verbosity > 0) {
            std::cout << "Scoring function : " << sf_name << "\n";
            if (vm.count("receptor")) std::cout << "Rigid receptor: " << rigid_name << "\n";
            if (vm.count("flex")) std::cout << "Flex receptor: " << flex_name << "\n";
            if (ligand_names.size() == 1) {
                std::cout << "Ligand: " << ligand_names[0] << "\n";
            } else if (ligand_names.size() > 1) {
                std::cout << "Ligands:\n";
                VINA_RANGE(i, 0, ligand_names.size()) {
                    std::cout << "  - " << ligand_names[i] << "\n";
                }
            } else if (batch_ligand_names.size() > 1) {
                std::cout << "Ligands (batch mode): " << batch_ligand_names.size()
                          << " molecules\n";
            }
            if (!vm.count("maps") && !autobox) {
                std::cout << "Grid center: X " << center_x << " Y " << center_y << " Z " << center_z
                          << "\n";
                std::cout << "Grid size  : X " << size_x << " Y " << size_y << " Z " << size_z
                          << "\n";
                std::cout << "Grid space : " << grid_spacing << "\n";
            } else if (autobox) {
                std::cout << "Grid center: ligand center (autobox)\n";
                std::cout << "Grid size  : ligand size + " << buffer_size
                          << " A in each dimension (autobox)\n";
                std::cout << "Grid space : " << grid_spacing << "\n";
            }
            std::cout << "Exhaustiveness: " << exhaustiveness << "\n";
            if (!vm.count("seed")) std::cout << "Seed: " << seed << "\n";
            std::cout << "Verbosity: " << verbosity << "\n";
            std::cout << "\n";
        }

        Vina v(sf_name, seed, verbosity, no_refine);

        v.reference_ligand_scale = reference_ligand_scale;
        v.pure_docking = pure_docking;
        v.similarity_searching = similarity_searching;
        v.hybrid_mode = hybrid_mode;
        v.m_zero_guard = !no_zero_guard;  // disable zero-guard if --no_zero_guard is set

        if (similarity_searching || hybrid_mode) {
            v.set_reference_ligands(reference_ligand_names);
        }

        if (vm.count("receptor") || vm.count("flex")) v.set_receptor(rigid_name, flex_name);


        // Technically we don't have to initialize weights,
        // because they are initialized during the Vina object creation with the default weights
        // but we still do it in case the user decided to change them
        if (sf_name.compare("vina") == 0) {
            v.set_elec_weight(elec_weight);

            v.set_vina_weights(weight_gauss1, weight_gauss2, weight_repulsion, weight_hydrophobic,
                               weight_hydrogen, weight_glue, weight_rot);
        } else if (sf_name.compare("vinardo") == 0) {
            v.set_vinardo_weights(weight_vinardo_gauss1, weight_vinardo_repulsion,
                                  weight_vinardo_hydrophobic, weight_vinardo_hydrogen, weight_glue,
                                  weight_rot);
        }

        // Affinity rescoring needs receptor-ligand contacts, so similarity search cannot use
        // it. In hybrid mode it works, but the total it is subtracted from already carries a
        // shape-similarity contribution, so the combination mixes three quantities and the
        // user is told rather than left to infer it.
        if (vm.count("affinity_model")) {
            if (similarity_searching) {
                std::cerr << "ERROR: --affinity_model needs a receptor; it is unavailable in "
                             "similarity search (no reference-ligand-only mode).\n";
                exit(EXIT_FAILURE);
            }
            std::string aff_err;
            if (!v.load_affinity_model(affinity_model_path, aff_err)) {
                std::cerr << "ERROR: " << aff_err << "\n";
                exit(EXIT_FAILURE);
            }
            v.set_affinity_weight(affinity_weight);
            if (hybrid_mode)
                std::cerr << "WARNING: --affinity_model in hybrid mode: the score it is "
                             "subtracted from already includes a reference-ligand term, so "
                             "the ranking mixes docking, shape similarity and affinity.\n";
        } else if (rank_by == "affinity") {
            std::cerr << "ERROR: --rank_by affinity needs --affinity_model.\n";
            exit(EXIT_FAILURE);
        }

        if (vm.count("ligand")) {
            std::vector<model> ligands;
            VINA_FOR_IN(i, ligand_names) {
                ligands.emplace_back(parse_ligand_from_file_no_failure(
                    ligand_names[i], v.m_scoring_function->get_atom_typing(), keep_H));
            }
            v.set_ligand_from_object(ligands);

            if (sf_name.compare("vina") == 0 || sf_name.compare("vinardo") == 0) {
                if (vm.count("maps")) {
                    v.load_maps(maps);
                } else {
                    // Will compute maps only for Vina atom types in the ligand(s)
                    // In the case users ask for score and local only with the autobox arg, we
                    // compute the optimal box size for it/them.
                    if ((score_only || local_only) && autobox) {
                        std::vector<double> dim = v.grid_dimensions_from_ligand(buffer_size);
                        v.compute_vina_maps(dim[0], dim[1], dim[2], dim[3], dim[4], dim[5],
                                            grid_spacing, force_even_voxels);
                    } else {
                        v.compute_vina_maps(center_x, center_y, center_z, size_x, size_y, size_z,
                                            grid_spacing, force_even_voxels);
                    }

                    if (vm.count("write_maps")) v.write_maps(out_maps);
                }
            }

            if (randomize_only) {
                v.randomize();
                v.write_pose(out_name);
            } else if (score_only) {
                std::vector<double> energies;
                energies = v.score();
                v.show_score(energies);
                v.write_score(energies, ligand_names[0]);
            } else if (local_only) {
                std::vector<double> energies;
                energies = v.optimize();
                v.write_pose(out_name);
                v.show_score(energies);
            } else {
                // search one ligand on GPU; global_search_gpu works on m_model_gpu, which
                // set_ligand_from_object (used above for maps/score/local_only) does not fill
                v.enable_gpu();
                v.set_ligand_from_object_gpu(ligands);
                v.global_search_gpu(exhaustiveness, num_modes, min_rmsd, max_evals,
                                    max_step, 1, (unsigned long long)seed,
                                    refine_step, local_only, true);
                v.write_poses_gpu({out_name}, pick_highest_score ? 1 : num_modes, energy_range);
            }
        } else if (vm.count("gpu_batch") || vm.count("ligand_index") || vm.count("ligand_dir")
                   || vm.count("ligand_archive")) {
            if (randomize_only) {
                printf("Not available under gpu_batch mode.\n");
                return 0;
            }
            v.enable_gpu();
            if (sf_name.compare("vina") == 0 || sf_name.compare("vinardo") == 0) {
                if (vm.count("maps")) {
                    v.load_maps(maps);
                } else {
                    // Will compute maps for all Vina atom types
                    v.compute_vina_maps(center_x, center_y, center_z, size_x, size_y, size_z,
                                        grid_spacing, force_even_voxels);

                    if (vm.count("write_maps")) v.write_maps(out_maps);
                }
            }

            // bool index = 0; // indicate which worker occupies GPU
            std::vector<std::string> ligand_names{std::move(gpu_batch_ligand_names)};
            if (!ligand_names.empty())
                std::cout << "Total ligands: " << ligand_names.size() << std::endl;
            // --skip_ligands: input numbers count file inputs first, then archive members
            const size_t num_file_inputs = ligand_names.size();
            const size_t skip_files = std::min((size_t)skip_ligands, num_file_inputs);
            size_t skip_archive = (size_t)skip_ligands - skip_files;
            if (skip_files > 0) {
                ligand_names.erase(ligand_names.begin(), ligand_names.begin() + skip_files);
                std::cout << "Skipped the first " << skip_files << " ligand file(s)" << std::endl;
            }

#ifdef UDP_WITH_LIBARCHIVE
            // Ligand name used for messages and output files: the flattened member path,
            // prefixed with the archive name when several archives are given
            auto archive_ligand_name = [&](const std::string& archive_path,
                                           const std::string& member) {
                std::string name = flatten_member_name(member);
                if (ligand_archives.size() > 1)
                    name = boost::filesystem::path(archive_path).filename().string() + "__" + name;
                return name;
            };
#endif

            if (score_only) {
                VINA_FOR_IN(i, ligand_names) {
                    std::vector<model> ligands;
                    ligands.emplace_back(parse_ligand_from_file_no_failure(
                        ligand_names[i], v.m_scoring_function->get_atom_typing(), keep_H));
                    Vina v1(v);
                    v1.set_ligand_from_object(ligands);
                    std::vector<double> energies;
                    energies = v1.score();
                    v1.show_score(energies);
                    v1.write_score_to_file(energies, out_dir, score_file, ligand_names[i]);
                }
#ifdef UDP_WITH_LIBARCHIVE
                for (const auto& archive_path : ligand_archives) {
                    LigandArchiveReader reader(archive_path);
                    std::string member, content;
                    while (reader.next(member, content)) {
                        std::string name = archive_ligand_name(archive_path, member);
                        std::vector<model> ligands;
                        ligands.emplace_back(parse_ligand_pdbqt_from_string_no_failure(
                            content, v.m_scoring_function->get_atom_typing(), keep_H, name));
                        Vina v1(v);
                        v1.set_ligand_from_object(ligands);
                        std::vector<double> energies;
                        energies = v1.score();
                        v1.show_score(energies);
                        v1.write_score_to_file(energies, out_dir, score_file, name);
                    }
                }
#endif
                return 0;
            }

            TopNHits top_n_tracker(top_n);
            if (top_n > 0) top_n_hits = &top_n_tracker;

            int receptor_atom_numbers = v.m_receptor.get_atoms().size();
            int deviceCount = 0;
            size_t avail;
            size_t total;
            // get total memory in MB and leave 5%
            float max_memory
                = sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE) / 1024 / 1024 * 0.95;
            bool use_v100 = true;
            cudaGetDeviceCount(&deviceCount);
            if (deviceCount > 0) {
                checkCUDA(cudaSetDevice(device_id));

                printf("Set GPU device id to %d\n", device_id);
                cudaMemGetInfo(&avail, &total);
                printf("Available Memory = %dMiB   Total Memory = %dMiB\n",
                       int(avail / 1024 / 1024), int(total / 1024 / 1024));
                int usable_gpu_memory = avail / 1024 / 1024 * 0.95;  // leave 5%
                if (max_gpu_memory > usable_gpu_memory) {
                    std::cerr << "WARNING: --max_gpu_memory " << max_gpu_memory
                              << " MiB exceeds the usable GPU memory; using "
                              << usable_gpu_memory << " MiB.\n";
                }
                // --max_gpu_memory (MiB) caps the batch size, e.g. to share the GPU between
                // several udp processes; 0 means use all available memory
                if (max_gpu_memory <= 0 || max_gpu_memory > usable_gpu_memory)
                    max_gpu_memory = usable_gpu_memory;
                printf("Using up to %d MiB of GPU memory for docking batches\n", max_gpu_memory);
            }

            if (max_gpu_memory > 0 && max_gpu_memory < max_memory) {
                max_memory = (float)max_gpu_memory;
            }

            // Reference ligand(s) against their own map, before the library ligands
            if (!reference_ligand_names.empty())
                self_dock_reference_ligands(v, reference_ligand_names, keep_H, exhaustiveness,
                                            num_modes, min_rmsd, max_evals, max_step, seed,
                                            refine_step, energy_range);

            typedef std::pair<std::string, model> named_model;
            std::vector<named_model> all_ligands;
            const int ligand_batch_limit = 1e6;  // ~20GB for 100,000 lig obj
            int batch_index = 0;
            while (batch_index < ligand_names.size()) {
                all_ligands.clear();
                int next_batch_index
                    = std::min(int(batch_index + ligand_batch_limit), int(ligand_names.size()));
#pragma omp parallel for
                for (int ligand_count = batch_index; ligand_count < next_batch_index;
                     ++ligand_count) {
                    auto& ligand = ligand_names[ligand_count];
                    auto l = parse_ligand_from_file_no_failure(
                        ligand, v.m_scoring_function->get_atom_typing(), keep_H);
#pragma omp critical
                    all_ligands.emplace_back(std::make_pair(ligand, l));
                }
                /*
                std::sort(all_ligands.begin(), all_ligands.end(),
                          [](named_model a, named_model b)
                          { return a.second.get_atoms().size() < b.second.get_atoms().size(); });
                */
                DEBUG_PRINTF("%d\n", next_batch_index);
                dock_ligand_set(v, all_ligands, skip_files + batch_index + 1, exhaustiveness,
                                max_memory,
                                receptor_atom_numbers, out_dir, num_modes, min_rmsd, max_evals,
                                max_step, seed, refine_step, local_only, energy_range);
                batch_index = next_batch_index;
            }

#ifdef UDP_WITH_LIBARCHIVE
            // Stream ligands out of the archive(s): read up to ligand_parse_chunk members
            // sequentially, parse them in parallel, and dock whenever ligand_batch_limit
            // ligands have accumulated (same per-set limit as for files)
            const size_t ligand_parse_chunk = 100000;
            std::vector<std::pair<std::string, std::string> > raw_ligands;  // (name, pdbqt text)
            size_t archive_ligand_count = 0;  // archive members read (skipped ones excluded)
            size_t archive_skipped = 0;
            all_ligands.clear();
            for (const auto& archive_path : ligand_archives) {
                LigandArchiveReader reader(archive_path);
                if (skip_archive > 0) {
                    std::cout << "Skipping ligands in archive " << archive_path << std::endl;
                    size_t n = reader.skip(skip_archive);
                    skip_archive -= n;
                    archive_skipped += n;
                    std::cout << "Skipped " << archive_skipped << " archive ligand(s)"
                              << std::endl;
                }
                std::cout << "Reading ligands from archive " << archive_path << std::endl;
                std::string member, content;
                bool more = skip_archive == 0;  // false: archive used up by --skip_ligands
                while (more) {
                    raw_ligands.clear();
                    while (raw_ligands.size() < ligand_parse_chunk
                           && all_ligands.size() + raw_ligands.size() < (size_t)ligand_batch_limit
                           && (more = reader.next(member, content))) {
                        raw_ligands.emplace_back(archive_ligand_name(archive_path, member),
                                                 std::move(content));
                    }
                    std::vector<named_model> parsed(raw_ligands.size());
#pragma omp parallel for
                    for (int i = 0; i < (int)raw_ligands.size(); ++i) {
                        parsed[i].first = raw_ligands[i].first;
                        parsed[i].second = parse_ligand_pdbqt_from_string_no_failure(
                            raw_ligands[i].second, v.m_scoring_function->get_atom_typing(),
                            keep_H, raw_ligands[i].first);
                    }
                    all_ligands.insert(all_ligands.end(), std::make_move_iterator(parsed.begin()),
                                       std::make_move_iterator(parsed.end()));
                    archive_ligand_count += parsed.size();
                    if (all_ligands.size() >= (size_t)ligand_batch_limit) {
                        std::cout << "Ligands read from archive(s) so far: "
                                  << archive_ligand_count << std::endl;
                        dock_ligand_set(v, all_ligands,
                                        num_file_inputs + archive_skipped
                                            + archive_ligand_count - all_ligands.size() + 1,
                                        exhaustiveness, max_memory, receptor_atom_numbers,
                                        out_dir, num_modes, min_rmsd, max_evals, max_step, seed,
                                        refine_step, local_only, energy_range);
                        all_ligands.clear();
                    }
                }
            }
            if (!ligand_archives.empty()) {
                std::cout << "Total ligands read from archive(s): " << archive_ligand_count
                          << std::endl;
                if (!all_ligands.empty())
                    dock_ligand_set(v, all_ligands,
                                    num_file_inputs + archive_skipped + archive_ligand_count
                                        - all_ligands.size() + 1,
                                    exhaustiveness, max_memory, receptor_atom_numbers, out_dir,
                                    num_modes, min_rmsd, max_evals, max_step, seed, refine_step,
                                    local_only, energy_range);
            }
#endif
            if (skip_archive > 0)
                std::cerr << "WARNING: --skip_ligands " << skip_ligands
                          << " is larger than the number of input ligands; nothing was docked.\n";
            if (use_cutoff_score)
                std::cout << "Score cutoff: " << num_cutoff_passed << " of " << num_cutoff_scored
                          << " docked ligands scored below " << cutoff_score << " ("
                          << rank_by << " score)" << std::endl;
            if (top_n_hits) top_n_hits->write_summary(out_dir);
        }
    }

    catch (file_error& e) {
        std::cerr << "\n\nError: could not open \"" << e.name.string() << "\" for "
                  << (e.in ? "reading" : "writing") << ".\n";
        return 1;
    } catch (boost::filesystem::filesystem_error& e) {
        std::cerr << "\n\nFile system error: " << e.what() << '\n';
        return 1;
    } catch (usage_error& e) {
        std::cerr << "\n\nUsage error: " << e.what() << ".\n";
        return 1;
    }
#ifdef UDP_WITH_LIBARCHIVE
    catch (archive_error& e) {
        std::cerr << "\n\nArchive error: " << e.what() << "\n";
        return 1;
    }
#endif
#ifdef NDEBUG  // don't catch in debug mode
    catch (std::bad_alloc&) {
        std::cerr << "\n\nError: insufficient memory!\n";
        return 1;
    }

    // Errors that shouldn't happen:
    catch (std::exception& e) {
        std::cerr << "\n\nAn error occurred: " << e.what() << ". " << error_message;
        return 1;
    } catch (internal_error& e) {
        std::cerr << "\n\nAn internal error occurred in " << e.file << "(" << e.line << "). "
                  << error_message;
        return 1;
    } catch (...) {
        std::cerr << "\n\nAn unknown error occurred. " << error_message;
        return 1;
    }
#endif  // NDEBUG
}
