// Shared parts of the app predictors: input, popularity of the apps, and metrics of one prediction.
//
// Input file (written by run_predictors.py): int32 n, K; then n rows of ten int32
//   user, next app, stage (0-5 = P,A,B,C,D,E), day, hour slot (0-47: hour + 24 at weekends), c0 ... c4
// with c0 the current app and c1 ... c4 the apps before it (-1 = none), user by user in time order.
// Output file: n x 4 doubles: rank of the next app, highest probability, log loss, Brier score (0 = not scored).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Row {
    int32_t user, next, stage, day, slot, app[5];
    int current() const { return app[0]; }
};

struct Result {
    double rank = 0, top = 0, loss = 0, brier = 0;
};

struct Data {
    int32_t n = 0, K = 0;
    std::vector<Row> row;
    std::vector<std::pair<int, int>> user;      // first and last + 1 row of every user
    std::vector<double> popularity;             // shares of the apps among all next apps of stage P

    explicit Data(const char* path) {
        std::ifstream f(path, std::ios::binary);
        f.read(reinterpret_cast<char*>(&n), 4);
        f.read(reinterpret_cast<char*>(&K), 4);
        row.resize(n);
        f.read(reinterpret_cast<char*>(row.data()), sizeof(Row) * static_cast<size_t>(n));
        if (!f) {
            fprintf(stderr, "cannot read %s\n", path);
            exit(1);
        }
        popularity.assign(K, 1);
        double total = K;
        for (const Row& r : row)
            if (r.stage == 0) popularity[r.next]++, total++;
        for (double& p : popularity) p /= total;
        for (int i = 0, j; i < n; i = j) {
            for (j = i; j < n && row[j].user == row[i].user;) j++;
            user.push_back({i, j});
        }
    }
};

inline void write_results(const char* path, const std::vector<Result>& r) {
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(r.data()), sizeof(Result) * r.size());
}

// Share of the overall popularity in the prediction. A negative setting e gives the escape probability
// |e| d / (n + |e| d) for a user with n past openings of d different apps; a positive one is used as it is.
inline double escape_share(double e, double different, double past) {
    if (e >= 0) return e;
    const double z = -e * std::max(different, 1.0);
    return z / (past + z);
}

// Final probability of app x: (1 - share) * own[x] / total + share * popularity without the current app.
// own is a dense vector that is zero for apps without a personal score.
inline Result evaluate(const Data& d, const std::vector<double>& own, double total, double share, int current, int next) {
    if (total <= 0) share = 1;
    const double left = 1 - d.popularity[current];
    auto prob = [&](int x) { return (total > 0 ? (1 - share) * own[x] / total : 0) + share * d.popularity[x] / left; };
    const double p = prob(next);
    Result r;
    r.rank = 1;
    double square = 0;
    for (int x = 0; x < d.K; x++) {
        if (x == current) continue;
        const double q = prob(x);
        if (x != next && q > p) r.rank++;
        r.top = std::max(r.top, q);
        square += q * q;
    }
    r.loss = -std::log(std::max(p, 1e-30));
    r.brier = square - 2 * p + 1;
    return r;
}
