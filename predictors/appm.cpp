// APPM (Parate et al., UbiComp 2013), re-implemented from the paper.
// Every user has a tree of app contexts of length 0 ... max_context. Each context predicts the next app from the
// decayed counts seen after it; the predictions are averaged with the past accuracy of the contexts as weights.
//
// usage: appm DATA OUT max_context top_k accuracy_level half_life smoothing escape
//   top_k           an opening counts as a hit of a context if it is among the top_k apps of that context
//   accuracy_level  0: accuracy kept per user and context; 1: per user and context length
//   half_life       of the counts, in openings of the user; 0 = no decay
#include "common.hpp"

struct Config {
    int max_context, top_k, accuracy_level;
    double half_life, smoothing, escape;
};

struct Count {
    int app;
    double count;
    int last;       // row at which it was opened last, breaks ties
};

struct Node {
    std::vector<Count> next;
    double hits = 0, trials = 0;
};

// Was `next` among the top_k apps of this context, the current app left out?
static bool top_k_hit(const Node& node, int current, int next, int top_k) {
    const Count* own = nullptr;
    for (const Count& c : node.next)
        if (c.app == next) own = &c;
    if (!own) return false;
    int above = 0;
    for (const Count& c : node.next) {
        if (c.app == current) continue;
        const bool more = c.count > own->count * (1 + 1e-12);
        const bool same = std::fabs(c.count - own->count) <= 1e-12 * own->count;
        above += more || (same && c.last > own->last);
    }
    return above < top_k;
}

static void run_user(const Data& d, const Config& cfg, int begin, int end, std::vector<Result>& out) {
    std::unordered_map<std::string, Node> tree;
    std::vector<double> length_hits(cfg.max_context + 1, 1), length_trials(cfg.max_context + 1, 2);
    std::vector<double> score(d.K, 0);
    std::unordered_set<int> seen;
    const double growth = cfg.half_life > 0 ? std::pow(2.0, 1 / cfg.half_life) : 1;
    double scale = 1;       // new events count `scale`, which is the same as decaying the old ones

    for (int i = begin; i < end; i++) {
        const Row& r = d.row[i];
        const int current = r.current();
        if (i > begin) {
            scale *= growth;
            for (int m = 0; m <= cfg.max_context; m++) length_hits[m] /= growth, length_trials[m] /= growth;
        }
        std::vector<Node*> path;
        std::string key;
        for (int m = 0; m <= cfg.max_context; m++) {
            if (m) {
                if (r.app[m - 1] < 0) break;
                key += "," + std::to_string(r.app[m - 1]);
            }
            path.push_back(&tree[key]);
        }

        if (r.stage > 0) {
            double total = 0;
            std::fill(score.begin(), score.end(), 0);
            for (size_t m = 0; m < path.size(); m++) {
                const Node& node = *path[m];
                double sum = 0;
                for (const Count& c : node.next)
                    if (c.app != current) sum += c.count;
                if (sum <= 0) continue;
                const double by_length = (length_hits[m] + 1) / (length_trials[m] + 2);
                const double weight = cfg.accuracy_level ? by_length
                    : (node.hits / scale + cfg.smoothing * by_length) / (node.trials / scale + cfg.smoothing);
                for (const Count& c : node.next)
                    if (c.app != current) score[c.app] += weight * c.count / sum, total += weight * c.count / sum;
            }
            out[i] = evaluate(d, score, total, escape_share(cfg.escape, seen.size(), i - begin), current, r.next);
        }

        for (size_t m = 0; m < path.size(); m++) {
            Node& node = *path[m];
            const bool can_predict = node.next.size() > 1 || (node.next.size() == 1 && node.next[0].app != current);
            if (can_predict) {
                const bool hit = top_k_hit(node, current, r.next, cfg.top_k);
                node.trials += scale, node.hits += hit * scale;
                length_trials[m] += 1, length_hits[m] += hit;
            }
            auto it = std::find_if(node.next.begin(), node.next.end(), [&](const Count& c) { return c.app == r.next; });
            if (it == node.next.end())
                node.next.push_back({r.next, scale, i});
            else
                it->count += scale, it->last = i;
        }
        seen.insert(r.next);
    }
}

int main(int argc, char** v) {
    if (argc != 9) return fprintf(stderr, "see the top of appm.cpp for the arguments\n"), 1;
    const Data d(v[1]);
    const Config cfg{atoi(v[3]), atoi(v[4]), atoi(v[5]), atof(v[6]), atof(v[7]), atof(v[8])};
    if (cfg.max_context > 5) return fprintf(stderr, "max_context is at most 5\n"), 1;
    std::vector<Result> out(d.n);
#pragma omp parallel for schedule(dynamic)
    for (size_t u = 0; u < d.user.size(); u++) run_user(d, cfg, d.user[u].first, d.user[u].second, out);
    write_results(v[2], out);
}
