#include "affinity.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "atom_constants.h"

namespace {

// The shell edges, in angstroms. A contact at or beyond the last edge is not counted, which is
// what the training featurisation did.
const fl SHELL_EDGES[AFFINITY_N_SHELLS + 1] = {0.0, 3.0, 4.0, 5.0, 6.0, 8.0};

// Ligand classes are C, N, O, S, P and everything else, as the training featuriser had them.
// Hydrogen is excluded rather than lumped in: training ran on heavy atoms only.
int lig_class(sz el) {
    switch (el) {
        case EL_TYPE_C: return 0;
        case EL_TYPE_N: return 1;
        case EL_TYPE_O: return 2;
        case EL_TYPE_S: return 3;
        case EL_TYPE_P: return 4;
        case EL_TYPE_H: return -1;
        default: return 5;  // halogens, metals, boron, silicon
    }
}

// Receptor classes are C, N, O, S only; a receptor atom of any other element, hydrogen
// included, contributes to no bin, which is what bucket() against REC_TYPES did.
int rec_class(sz el) {
    switch (el) {
        case EL_TYPE_C: return 0;
        case EL_TYPE_N: return 1;
        case EL_TYPE_O: return 2;
        case EL_TYPE_S: return 3;
        default: return -1;
    }
}

int shell_of(fl d2) {
    for (int s = 0; s < AFFINITY_N_SHELLS; ++s) {
        const fl hi = SHELL_EDGES[s + 1];
        if (d2 < hi * hi) return s;
    }
    return -1;
}

}  // namespace

bool affinity_model::load(const std::string &path, std::string &error) {
    m_loaded = false;
    std::ifstream in(path.c_str());
    if (!in) {
        error = "cannot open affinity model file: " + path;
        return false;
    }
    m_mean.clear();
    m_sd.clear();
    m_w.clear();
    m_b.clear();
    m_in.clear();
    m_out.clear();
    m_n_features = 0;
    sz n_layers = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "n_features") {
            ls >> m_n_features;
        } else if (key == "n_layers") {
            ls >> n_layers;
        } else if (key == "dims") {
            continue;  // implied by each layer's own header
        } else if (key == "mean" || key == "sd") {
            std::vector<fl> v;
            fl x;
            while (ls >> x) v.push_back(x);
            if (key == "mean")
                m_mean = v;
            else
                m_sd = v;
        } else if (key == "layer") {
            sz idx = 0, rows = 0, cols = 0;
            ls >> idx >> rows >> cols;
            std::vector<fl> w;
            w.reserve(rows * cols);
            for (sz r = 0; r < rows; ++r) {
                if (!std::getline(in, line)) {
                    error = "affinity model truncated inside layer weights";
                    return false;
                }
                std::istringstream rs(line);
                fl x;
                sz got = 0;
                while (rs >> x) {
                    w.push_back(x);
                    ++got;
                }
                if (got != cols) {
                    error = "affinity model: wrong number of weights in a row";
                    return false;
                }
            }
            if (!std::getline(in, line)) {
                error = "affinity model truncated before biases";
                return false;
            }
            std::istringstream bs(line);
            std::string bkey;
            bs >> bkey;
            if (bkey != "bias") {
                error = "affinity model: expected a bias line after layer weights";
                return false;
            }
            std::vector<fl> b;
            fl x;
            while (bs >> x) b.push_back(x);
            if (b.size() != rows) {
                error = "affinity model: bias length does not match the layer";
                return false;
            }
            m_w.push_back(w);
            m_b.push_back(b);
            m_in.push_back(cols);
            m_out.push_back(rows);
        }
    }
    if (m_n_features == 0 || m_w.empty()) {
        error = "affinity model: no features or no layers found";
        return false;
    }
    if (n_layers != 0 && m_w.size() != n_layers) {
        error = "affinity model: layer count does not match the header";
        return false;
    }
    if (m_mean.size() != m_n_features || m_sd.size() != m_n_features) {
        error = "affinity model: standardisation length does not match the feature count";
        return false;
    }
    if (m_in.front() != m_n_features) {
        error = "affinity model: first layer does not accept the feature count";
        return false;
    }
    for (sz i = 1; i < m_w.size(); ++i) {
        if (m_in[i] != m_out[i - 1]) {
            error = "affinity model: layer dimensions do not chain";
            return false;
        }
    }
    if (m_out.back() != 1) {
        error = "affinity model: the output layer must have one unit";
        return false;
    }
    m_loaded = true;
    return true;
}

fl affinity_model::predict(const std::vector<fl> &features) const {
    if (!m_loaded || features.size() != m_n_features) return 0;
    std::vector<fl> a(m_n_features);
    for (sz i = 0; i < m_n_features; ++i) {
        const fl s = (m_sd[i] > epsilon_fl) ? m_sd[i] : 1;
        a[i] = (features[i] - m_mean[i]) / s;
    }
    // dropout is identity at evaluation time, so the layers apply directly
    for (sz l = 0; l < m_w.size(); ++l) {
        std::vector<fl> z(m_out[l], 0);
        const std::vector<fl> &w = m_w[l];
        for (sz o = 0; o < m_out[l]; ++o) {
            fl acc = m_b[l][o];
            const fl *row = &w[o * m_in[l]];
            for (sz i = 0; i < m_in[l]; ++i) acc += row[i] * a[i];
            // ReLU between layers, nothing on the output
            z[o] = (l + 1 < m_w.size()) ? std::max<fl>(0, acc) : acc;
        }
        a.swap(z);
    }
    return a[0];
}

void affinity_contact_histogram(const std::vector<vec> &lig_xyz,
                                const std::vector<sz> &lig_el_types,
                                const std::vector<vec> &rec_xyz,
                                const std::vector<sz> &rec_el_types,
                                std::vector<fl> &out) {
    out.assign(AFFINITY_N_CONTACT_BINS, 0);
    const fl cut = SHELL_EDGES[AFFINITY_N_SHELLS];
    const fl cut2 = cut * cut;
    const sz n_lig = std::min(lig_xyz.size(), lig_el_types.size());
    const sz n_rec = std::min(rec_xyz.size(), rec_el_types.size());
    for (sz i = 0; i < n_lig; ++i) {
        const int lc = lig_class(lig_el_types[i]);
        if (lc < 0) continue;
        for (sz j = 0; j < n_rec; ++j) {
            const int rc = rec_class(rec_el_types[j]);
            if (rc < 0) continue;
            const vec d = lig_xyz[i] - rec_xyz[j];
            const fl d2 = sqr(d[0]) + sqr(d[1]) + sqr(d[2]);
            if (d2 >= cut2) continue;
            const int s = shell_of(d2);
            if (s < 0) continue;
            // the bin order training used: ligand class outermost, then receptor, then shell
            out[(lc * AFFINITY_N_REC_TYPES + rc) * AFFINITY_N_SHELLS + s] += 1;
        }
    }
}
