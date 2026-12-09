/*
   Affinity rescoring, computed inside the program.

   Reranks docked ligands by

       total - w * predicted_affinity

   where the prediction comes from a small fully connected network over the docking total, the
   receptor-ligand contact count, and a 120-bin contact histogram. The network was trained on
   9665 crystallographic complexes labelled with binding constants measured for that ligand
   against that protein; no decoy of any kind appears in its training data.

   The weights live in a plain text file rather than in a tensor library's format, so this adds
   no dependency: three matrix multiplies and a neighbour search over atoms the program already
   holds in memory.

   This needs a receptor, so it applies to docking and to hybrid mode. In similarity search
   there is no receptor and no contacts to histogram, and the term is unavailable.
*/

#ifndef VINA_AFFINITY_H
#define VINA_AFFINITY_H

#include <string>
#include <vector>

#include "common.h"

// The feature layout the model was trained on, which this must reproduce exactly:
// ligand element classes, receptor element classes, and the distance shells in angstroms.
// A ligand atom of any other element falls in the last class, as it did in training.
const int AFFINITY_N_LIG_TYPES = 6;  // C N O S P other
const int AFFINITY_N_REC_TYPES = 4;  // C N O S
const int AFFINITY_N_SHELLS = 5;     // [0,3) [3,4) [4,5) [5,6) [6,8)
const int AFFINITY_N_CONTACT_BINS
    = AFFINITY_N_LIG_TYPES * AFFINITY_N_REC_TYPES * AFFINITY_N_SHELLS;  // 120

class affinity_model {
public:
    affinity_model() : m_loaded(false) {}

    // Reads the text format written by the export script. Returns false and leaves the model
    // unloaded if the file is missing or malformed, so a bad path is a clear error at startup
    // rather than a silent zero at every prediction.
    bool load(const std::string &path, std::string &error);

    bool loaded() const { return m_loaded; }
    sz num_features() const { return m_n_features; }

    // Standardises the features as training did and runs the network. The input must hold
    // num_features() values in the trained order: total, contact count, then the histogram.
    fl predict(const std::vector<fl> &features) const;

private:
    bool m_loaded;
    sz m_n_features;
    std::vector<fl> m_mean, m_sd;
    // one entry per layer: weights row-major (out x in), then biases
    std::vector<std::vector<fl> > m_w;
    std::vector<std::vector<fl> > m_b;
    std::vector<sz> m_in, m_out;
};

// The contact histogram between one ligand pose and the receptor, in the trained bin order.
// Atoms are keyed by element type (EL_TYPE_C and friends), which ad_type_to_el_type derives
// from an atom's AD type -- the right route, since AD_TYPE_NA is an acceptor nitrogen and not
// sodium, and keying on the type name instead is how the Python featuriser first went wrong.
// Hydrogens are expected to have been dropped by the caller; EL_TYPE_H contributes to no bin.
void affinity_contact_histogram(const std::vector<vec> &lig_xyz,
                                const std::vector<sz> &lig_el_types,
                                const std::vector<vec> &rec_xyz,
                                const std::vector<sz> &rec_el_types,
                                std::vector<fl> &out);

#endif
