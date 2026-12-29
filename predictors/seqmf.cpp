// SeqMF (Sayapin et al., arXiv 2303.04744), re-implemented from the paper, without the federated transport and
// the privacy noise. App vectors Q are trained with Adam on the histories of all users before the test part;
// the user vector p is solved exactly before every prediction from the user's own past.
//
// usage: seqmf DATA OUT train_until seed dim regularization unused_weight count_exponent lr iterations
//              history recent temperature escape
//   train_until  histories up to the start of this stage train Q; the stages from there on are scored
//                (stage C is scored alone, as it is used to choose the settings)
//   history      latest openings used for a user vector, 0 = all
//   recent       latest openings whose vectors are added to the user vector for the prediction
#include "common.hpp"

#include <random>

struct Config {
    int dim;
    double regularization, unused_weight, count_exponent, lr;
    int iterations, history, recent;
    double temperature, escape;
};

using Matrix = std::vector<double>;

struct Transition {
    int from, to;
    double share;       // of the openings of `from` that have a successor
};

struct History {
    std::vector<int> app;               // apps of the history, in the order of first use
    std::vector<double> count;
    std::vector<Transition> transition;
};

static History make_history(const std::vector<int>& sequence, int length, int history) {
    History h;
    std::unordered_map<int, int> place;
    std::vector<double> followed;
    std::map<std::pair<int, int>, double> pairs;
    const int start = history > 0 ? std::max(0, length - history) : 0;
    int before = -1;
    for (int t = start; t < length; t++) {
        auto [it, is_new] = place.try_emplace(sequence[t], h.app.size());
        if (is_new) h.app.push_back(sequence[t]), h.count.push_back(0), followed.push_back(0);
        const int a = it->second;
        h.count[a]++;
        if (t + 1 < length) followed[a]++;
        if (before >= 0) pairs[{before, a}]++;
        before = a;
    }
    for (const auto& [p, n] : pairs) h.transition.push_back({p.first, p.second, n / followed[p.first]});
    return h;
}

class SeqMF {
public:
    SeqMF(int K, const Config& cfg, int seed) : K(K), dim(cfg.dim), cfg(cfg), Q(static_cast<size_t>(K) * cfg.dim) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0, 1 / std::sqrt(static_cast<float>(dim)));
        for (float& q : Q) q = normal(rng);
    }

    void train(const std::vector<History>& histories) {
        Matrix m1(Q.size(), 0), m2(Q.size(), 0);
        for (int t = 1; t <= cfg.iterations; t++) {
            const Matrix g = gradient(histories);
            const double step = cfg.lr * std::sqrt(1 - std::pow(.999, t)) / (1 - std::pow(.9, t));
            for (size_t k = 0; k < Q.size(); k++) {
                m1[k] = .9 * m1[k] + .1 * g[k];
                m2[k] = .999 * m2[k] + .001 * g[k] * g[k];
                Q[k] -= step * m1[k] / (std::sqrt(m2[k]) + 1e-12);
            }
        }
        gram = gram_matrix();
    }

    // Scores of the given apps after the first `length` openings of the sequence.
    std::vector<double> scores(const std::vector<int>& sequence, int length, const std::vector<int>& apps) const {
        const Solution s = solve(make_history(sequence, length, cfg.history), gram);
        std::vector<float> v(s.p.begin(), s.p.end());
        for (int k = 0; k < std::min(cfg.recent, length); k++) {
            const float* q = vector_of(sequence[length - 1 - k]);
            for (int a = 0; a < dim; a++) v[a] += q[a];
        }
        std::vector<double> out;
        for (int x : apps) out.push_back(dot(vector_of(x), v.data()));
        return out;
    }

private:
    struct Solution {
        std::vector<double> p, weight, sequence_score;
        double unused;      // weight of the apps that are not in the history
    };

    const float* vector_of(int app) const { return &Q[static_cast<size_t>(app) * dim]; }

    float dot(const float* a, const float* b) const {
        float s = 0;
#pragma omp simd reduction(+ : s)
        for (int k = 0; k < dim; k++) s += a[k] * b[k];
        return s;
    }

    Matrix gram_matrix() const {
        Matrix G(dim * dim, 0);
        for (int i = 0; i < K; i++) {
            const float* q = vector_of(i);
            for (int a = 0; a < dim; a++)
                for (int b = 0; b <= a; b++) G[a * dim + b] += static_cast<double>(q[a]) * q[b];
        }
        for (int a = 0; a < dim; a++)
            for (int b = 0; b < a; b++) G[b * dim + a] = G[a * dim + b];
        return G;
    }

    // Weighted least squares for the user vector.
    Solution solve(const History& h, const Matrix& QQ) const {
        const int L = h.app.size();
        Solution s;
        double Z = cfg.unused_weight * K;
        for (double c : h.count) s.weight.push_back(std::pow(c, cfg.count_exponent)), Z += s.weight.back();
        s.unused = cfg.unused_weight / Z;
        for (double& w : s.weight) w = (w + cfg.unused_weight) / Z;
        s.sequence_score.assign(L, 0);
        for (const Transition& t : h.transition)
            s.sequence_score[t.from] += t.share * dot(vector_of(h.app[t.from]), vector_of(h.app[t.to]));

        Matrix A(dim * dim);
        for (int k = 0; k < dim * dim; k++) A[k] = s.unused * QQ[k];
        s.p.assign(dim, 0);
        for (int i = 0; i < L; i++) {
            const float* q = vector_of(h.app[i]);
            const double w = s.weight[i] - s.unused, target = s.weight[i] * (1 - s.sequence_score[i]);
            for (int a = 0; a < dim; a++) {
                const double wa = w * q[a];
                for (int b = 0; b <= a; b++) A[a * dim + b] += wa * q[b];
                s.p[a] += target * q[a];
            }
        }
        for (int k = 0; k < dim; k++) A[k * dim + k] += cfg.regularization;
        solve_cholesky(A, s.p);
        return s;
    }

    void solve_cholesky(Matrix& A, std::vector<double>& b) const {
        for (int j = 0; j < dim; j++) {
            double s = A[j * dim + j];
            for (int k = 0; k < j; k++) s -= A[j * dim + k] * A[j * dim + k];
            if (s <= 0) return;
            const double r = A[j * dim + j] = std::sqrt(s);
            for (int i = j + 1; i < dim; i++) {
                double t = A[i * dim + j];
                for (int k = 0; k < j; k++) t -= A[i * dim + k] * A[j * dim + k];
                A[i * dim + j] = t / r;
            }
        }
        for (int i = 0; i < dim; i++) {
            for (int k = 0; k < i; k++) b[i] -= A[i * dim + k] * b[k];
            b[i] /= A[i * dim + i];
        }
        for (int i = dim - 1; i >= 0; i--) {
            for (int k = i + 1; k < dim; k++) b[i] -= A[k * dim + i] * b[k];
            b[i] /= A[i * dim + i];
        }
    }

    // Gradient of the loss with respect to Q; the user vectors are solved exactly, so they add no term.
    Matrix gradient(const std::vector<History>& histories) const {
        const Matrix QQ = gram_matrix();
        Matrix G(Q.size(), 0), PP(dim * dim, 0);
        for (const History& h : histories) {
            const Solution s = solve(h, QQ);
            const std::vector<double>& p = s.p;
            for (int a = 0; a < dim; a++)
                for (int b = 0; b < dim; b++) PP[a * dim + b] += s.unused * p[a] * p[b];
            std::vector<double> error(h.app.size());
            for (size_t i = 0; i < h.app.size(); i++) {
                const float* q = vector_of(h.app[i]);
                double qp = 0;
                for (int k = 0; k < dim; k++) qp += q[k] * p[k];
                error[i] = s.weight[i] * (qp + s.sequence_score[i] - 1);
                double* g = &G[static_cast<size_t>(h.app[i]) * dim];
                for (int k = 0; k < dim; k++) g[k] += (error[i] - s.unused * qp) * p[k];
            }
            for (const Transition& t : h.transition) {
                const double w = error[t.from] * t.share;
                const float *qi = vector_of(h.app[t.from]), *qj = vector_of(h.app[t.to]);
                double *gi = &G[static_cast<size_t>(h.app[t.from]) * dim], *gj = &G[static_cast<size_t>(h.app[t.to]) * dim];
                for (int k = 0; k < dim; k++) gi[k] += w * qj[k], gj[k] += w * qi[k];
            }
        }
        for (int i = 0; i < K; i++) {
            const float* q = vector_of(i);
            for (int a = 0; a < dim; a++) {
                double t = cfg.regularization * q[a];
                for (int b = 0; b < dim; b++) t += q[b] * PP[b * dim + a];
                G[static_cast<size_t>(i) * dim + a] += t;
            }
        }
        return G;
    }

    int K, dim;
    Config cfg;
    std::vector<float> Q;
    Matrix gram;
};

int main(int argc, char** v) {
    if (argc != 15) return fprintf(stderr, "see the top of seqmf.cpp for the arguments\n"), 1;
    const Data d(v[1]);
    const int train_until = atoi(v[3]), seed = atoi(v[4]);
    const Config cfg{atoi(v[5]),  atof(v[6]),  atof(v[7]),  atof(v[8]),  atof(v[9]),
                     atoi(v[10]), atoi(v[11]), atoi(v[12]), atof(v[13]), atof(v[14])};

    // The openings of a user as one sequence, and how many of them are known at each row.
    std::vector<std::vector<int>> sequence(d.user.size());
    std::vector<int> known(d.n);
    std::vector<History> histories;
    for (size_t u = 0; u < d.user.size(); u++) {
        int before = -1, length = 0;
        for (int i = d.user[u].first; i < d.user[u].second; i++) {
            const Row& r = d.row[i];
            if (r.current() != before) sequence[u].push_back(r.current());
            known[i] = sequence[u].size();
            sequence[u].push_back(r.next);
            before = r.next;
            if (r.stage < train_until) length = sequence[u].size();
        }
        if (length) histories.push_back(make_history(sequence[u], length, cfg.history));
    }
    SeqMF model(d.K, cfg, seed);
    model.train(histories);

    std::vector<Result> out(d.n);
#pragma omp parallel for schedule(dynamic)
    for (size_t u = 0; u < d.user.size(); u++) {
        std::vector<int> apps, seen(d.K, 0);
        std::vector<double> own(d.K);
        int done = 0;
        for (int i = d.user[u].first; i < d.user[u].second; i++) {
            const Row& r = d.row[i];
            for (; done < known[i]; done++)
                if (!seen[sequence[u][done]]) seen[sequence[u][done]] = 1, apps.push_back(sequence[u][done]);
            if (r.stage < train_until || (train_until < 4 && r.stage != train_until)) continue;
            const std::vector<double> s = model.scores(sequence[u], known[i], apps);
            double best = -INFINITY, total = 0;
            for (size_t a = 0; a < apps.size(); a++)
                if (apps[a] != r.current()) best = std::max(best, s[a]);
            std::fill(own.begin(), own.end(), 0);
            for (size_t a = 0; a < apps.size(); a++)
                if (apps[a] != r.current()) total += own[apps[a]] = std::exp((s[a] - best) / cfg.temperature);
            out[i] = evaluate(d, own, total, escape_share(cfg.escape, apps.size(), known[i]), r.current(), r.next);
        }
    }
    write_results(v[2], out);
}
