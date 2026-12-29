// HiNextApp (Liu et al., 2019), re-implemented from the paper.
// Personal Bayes model: P(app | hour slot) * P(app | last app), both smoothed by the user's app frequencies;
// older training days count less. The model is updated after every opening, once a day, or by the elastic rule.
//
// usage: hinextapp DATA OUT mode train_days day_decay smoothing exponent escape
//   mode        0 updated after every opening; 1 rebuilt every day; m > 1 elastic, with a fixed period of m - 1 days
//   train_days  days used for (re)building, 0 = all
//   day_decay   a day that is x days old counts (x + 1)^-day_decay
//   exponent    of the product of the two probabilities
// The elastic rule watches the Hit@5 of the day with smoothing 1, as in our experiments.
#include "common.hpp"

struct Config {
    int mode, train_days;
    double day_decay, smoothing, exponent, escape;
};

class Model {
public:
    Model(const Data& d, const Config& cfg, int begin, int end) : d(d), cfg(cfg), begin(begin), place(d.K, -1) {
        for (int i = begin; i < end; i++)
            for (int x : {d.row[i].next, d.row[i].current()})
                if (place[x] < 0) place[x] = app.size(), app.push_back(x);
        L = app.size();
        clear();
    }

    void rebuild(int before, int day) {
        clear();
        for (int j = before - 1; j >= begin; j--) {
            const int age = day - d.row[j].day;
            if (cfg.train_days > 0 && age > cfg.train_days) break;
            add(d.row[j], std::pow(age + 1.0, -cfg.day_decay));
        }
    }

    void add(const Row& r, double weight) {
        const size_t y = place[r.next], c = place[r.current()];
        after_app[c * L + y] += weight, app_sum[c] += weight;
        in_slot[r.slot * L + y] += weight, slot_sum[r.slot] += weight;
        frequency[y] += weight, total += weight;
    }

    // log P(app | slot) + log P(app | last app) for the user's apps; -infinity = not possible
    std::vector<double> scores(const Row& r, double smoothing) const {
        const size_t c = place[r.current()];
        std::vector<double> s(L, -INFINITY);
        for (size_t a = 0; a < L; a++) {
            const double f = total > 0 ? frequency[a] / total : 0;
            if (a == c || f <= 0) continue;
            s[a] = std::log((after_app[c * L + a] + smoothing * f) / (app_sum[c] + smoothing))
                 + std::log((in_slot[r.slot * L + a] + smoothing * f) / (slot_sum[r.slot] + smoothing));
        }
        return s;
    }

    std::vector<int> app;       // the user's apps

    int place_of(int x) const { return place[x]; }

private:
    void clear() {
        after_app.assign(L * L, 0), in_slot.assign(48 * L, 0), frequency.assign(L, 0);
        app_sum.assign(L, 0), slot_sum.assign(48, 0), total = 0;
    }

    const Data& d;
    const Config& cfg;
    int begin;
    size_t L = 0;
    std::vector<int> place;
    std::vector<double> after_app, in_slot, frequency, app_sum, slot_sum;
    double total = 0;
};

// Decides at the start of a new day whether the elastic model is trained again.
class ElasticSchedule {
public:
    explicit ElasticSchedule(int period) : period(period), slack(period) {}

    void restart(int day) { trained = day, slack = period, ratio = 1, accuracy.clear(), windows.clear(); }

    void observe(int day, bool hit) { accuracy[day].first += hit, accuracy[day].second += 1; }

    bool retrain(int last_day, int day) {
        for (int x = last_day; x < day; x++) {
            const int age = x - trained + 1;
            if (age == period) push(mean(trained, x));
            if (age > period) {
                push(mean(x - period + 1, x));
                const double average = mean(trained, x);
                if (!windows.empty() && average >= 0) {
                    const double best = *std::max_element(windows.begin(), windows.end());
                    ratio = best > 0 ? average / best : 1;
                }
                if (ratio < .95) slack -= (1 - 10 * std::log(std::max(ratio, 1e-6) / .95)) * period / 7.0;
            }
            if (age >= period && age - period >= slack) {
                if (age > period && ratio > .95)
                    slack += period;
                else
                    return true;
            }
        }
        return false;
    }

private:
    void push(double x) {
        if (x >= 0) windows.push_back(x);
    }
    double mean(int from, int to) const {
        double hits = 0, n = 0;
        for (auto it = accuracy.lower_bound(from); it != accuracy.end() && it->first <= to; ++it)
            hits += it->second.first, n += it->second.second;
        return n > 0 ? hits / n : -1;
    }
    int period, trained = 0;
    double slack, ratio = 1;
    std::map<int, std::pair<double, double>> accuracy;
    std::vector<double> windows;
};

static void run_user(const Data& d, const Config& cfg, int begin, int end, std::vector<Result>& out) {
    Model model(d, cfg, begin, end);
    ElasticSchedule schedule(cfg.mode - 1);
    std::unordered_set<int> seen;
    std::vector<double> own(d.K);
    bool built = false;
    int last_day = 0;
    for (int i = begin; i < end; i++) {
        const Row& r = d.row[i];
        if (r.stage > 0) {
            if (!built || (r.day != last_day && (cfg.mode < 2 || schedule.retrain(last_day, r.day)))) {
                model.rebuild(i, r.day);
                schedule.restart(r.day);
                built = true;
            }
            last_day = r.day;

            if (cfg.mode > 1) {
                const std::vector<double> s = model.scores(r, 1);
                const double y = s[model.place_of(r.next)];
                const int above = std::count_if(s.begin(), s.end(), [&](double x) { return x > y; });
                schedule.observe(r.day, std::isfinite(y) && above < 5);
            }
            const std::vector<double> s = model.scores(r, cfg.smoothing);
            const double best = *std::max_element(s.begin(), s.end());
            double total = 0;
            std::fill(own.begin(), own.end(), 0);
            for (size_t a = 0; a < s.size(); a++)
                if (std::isfinite(s[a])) total += own[model.app[a]] = std::exp(cfg.exponent * (s[a] - best));
            out[i] = evaluate(d, own, total, escape_share(cfg.escape, seen.size(), i - begin), r.current(), r.next);
        }
        seen.insert(r.next);
        if (cfg.mode == 0 && built) model.add(r, 1);
    }
}

int main(int argc, char** v) {
    if (argc != 9) return fprintf(stderr, "see the top of hinextapp.cpp for the arguments\n"), 1;
    const Data d(v[1]);
    const Config cfg{atoi(v[3]), atoi(v[4]), atof(v[5]), atof(v[6]), atof(v[7]), atof(v[8])};
    std::vector<Result> out(d.n);
#pragma omp parallel for schedule(dynamic)
    for (size_t u = 0; u < d.user.size(); u++) run_user(d, cfg, d.user[u].first, d.user[u].second, out);
    write_results(v[2], out);
}
