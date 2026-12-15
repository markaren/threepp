// A small dense quadratic program, solved exactly.
//
//   minimise    1/2 x' H x - g' x
//   subject to  lower <= x <= upper,  row_i . x >= least_i
//
// H must be positive definite. This is the dual active-set method of Goldfarb and
// Idnani (1983): start at the unconstrained minimum and bring in violated
// constraints one at a time, dropping any that turns out to hold the solution
// back. It needs no feasible starting point and no tuning, and ends at the exact
// minimum after about as many rounds as there are constraints that matter, which
// for a robot's control step is a handful.
//
// It is meant for problems of some tens of variables that are solved over and
// over: one object keeps its storage between solves. Header-only, no
// dependencies.

#ifndef THREEPP_KINEMATICS_QUADRATICPROGRAM_HPP
#define THREEPP_KINEMATICS_QUADRATICPROGRAM_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace threepp {

    class QuadraticProgram {

    public:
        std::vector<double> H;// row-major, only the lower triangle is read
        std::vector<double> g;
        std::vector<double> lower, upper;

        // Start on a problem of `size` variables: everything zero, no limits.
        void reset(size_t size) {
            n_ = size;
            H.assign(n_ * n_, 0.0);
            g.assign(n_, 0.0);
            lower.assign(n_, -std::numeric_limits<double>::infinity());
            upper.assign(n_, std::numeric_limits<double>::infinity());
            rows_.clear();
            least_.clear();
        }

        // Add row . x >= least, and return the row to fill in. The pointer is good
        // until the next one is added.
        double* addRow(double least) {
            rows_.resize(rows_.size() + n_, 0.0);
            least_.push_back(least);
            return rows_.data() + rows_.size() - n_;
        }

        [[nodiscard]] size_t size() const { return n_; }
        [[nodiscard]] size_t rowCount() const { return least_.size(); }
        [[nodiscard]] const double* row(size_t i) const { return rows_.data() + i * n_; }
        [[nodiscard]] double least(size_t i) const { return least_[i]; }

        // How many constraints the last solution leans on.
        [[nodiscard]] size_t activeCount() const { return active_.size(); }

        // Put the minimum in `x`. False when H is not positive definite, or when no
        // point meets every constraint; `x` is then as near as it got, zero in the first case.
        bool solve(std::vector<double>& x) {

            active_.clear();
            u_.clear();
            x.assign(n_, 0.0);
            if (!factor()) return false;

            // The unconstrained minimum, H^-1 g = J J' g.
            for (size_t c = 0; c < n_; ++c) {
                double s = 0.0;
                for (size_t r = 0; r < n_; ++r) s += J_[r * n_ + c] * g[r];
                for (size_t r = 0; r < n_; ++r) x[r] += J_[r * n_ + c] * s;
            }

            norms_.resize(least_.size());
            for (size_t i = 0; i < least_.size(); ++i) {
                double s = 0.0;
                for (size_t k = 0; k < n_; ++k) s += row(i)[k] * row(i)[k];
                norms_[i] = std::sqrt(s);
            }

            d_.resize(n_);
            z_.resize(n_);
            r_.resize(n_);

            // Every round either brings in a constraint for good or drops one, and
            // the cost only ever rises, so a set of constraints cannot come back.
            // The cap is for the arithmetic, not the method.
            for (size_t round = 0; round < 20 * (n_ + least_.size()) + 20; ++round) {

                const auto p = worst(x);
                if (p == kNone) return true;

                double multiplier = 0.0;
                while (true) {

                    // d = J' a. Its head says how the active constraints take up
                    // the push from this one, its tail which way x is free to go.
                    const size_t q = active_.size();
                    normal(p, d_);
                    double length2 = 0.0;
                    for (size_t r = 0; r < n_; ++r) {
                        double s = 0.0;
                        for (size_t c = q; c < n_; ++c) s += J_[r * n_ + c] * d_[c];
                        z_[r] = s;
                    }
                    for (size_t c = q; c < n_; ++c) length2 += d_[c] * d_[c];
                    for (size_t i = q; i-- > 0;) {
                        double s = d_[i];
                        for (size_t k = i + 1; k < q; ++k) s -= R_[i * n_ + k] * r_[k];
                        r_[i] = s / R_[i * n_ + i];
                    }

                    // As far as the first active constraint to lose its grip...
                    double give = std::numeric_limits<double>::infinity();
                    size_t drop = 0;
                    for (size_t i = 0; i < q; ++i) {
                        if (r_[i] > 0.0 && u_[i] / r_[i] < give) {
                            give = u_[i] / r_[i];
                            drop = i;
                        }
                    }
                    // ...or until this one is met.
                    double total2 = 0.0;
                    for (size_t c = 0; c < n_; ++c) total2 += d_[c] * d_[c];
                    const bool free = length2 > 1e-14 * total2;
                    const double full = free ? -slack(p, x) / length2 : std::numeric_limits<double>::infinity();

                    const double t = std::min(give, full);
                    if (!std::isfinite(t)) return false;

                    if (free) {
                        for (size_t k = 0; k < n_; ++k) x[k] += t * z_[k];
                    }
                    for (size_t i = 0; i < q; ++i) u_[i] -= t * r_[i];
                    multiplier += t;

                    if (full <= give) {
                        bringIn(p, multiplier);
                        break;
                    }
                    takeOut(drop);
                }
            }
            return false;
        }

    private:
        static constexpr size_t kNone = static_cast<size_t>(-1);
        static constexpr double kTolerance = 1e-10;

        // Constraints are numbered: the lower bounds, the upper bounds, the rows.

        [[nodiscard]] double slack(size_t p, const std::vector<double>& x) const {
            if (p < n_) return x[p] - lower[p];
            if (p < 2 * n_) return upper[p - n_] - x[p - n_];
            const double* a = row(p - 2 * n_);
            double s = -least_[p - 2 * n_];
            for (size_t k = 0; k < n_; ++k) s += a[k] * x[k];
            return s;
        }

        // The constraint broken by most, measured as a distance.
        [[nodiscard]] size_t worst(const std::vector<double>& x) const {
            size_t found = kNone;
            double most = -kTolerance;
            const auto consider = [&](size_t p, double norm) {
                if (norm <= 0.0) return;
                const double s = slack(p, x) / norm;
                if (s >= most || std::ranges::find(active_, p) != active_.end()) return;
                most = s;
                found = p;
            };
            for (size_t p = 0; p < 2 * n_; ++p) consider(p, 1.0);
            for (size_t i = 0; i < least_.size(); ++i) consider(2 * n_ + i, norms_[i]);
            return found;
        }

        // d = J' a for constraint p.
        void normal(size_t p, std::vector<double>& d) const {
            if (p < 2 * n_) {
                const double sign = p < n_ ? 1.0 : -1.0;
                const double* j = J_.data() + (p % n_) * n_;
                for (size_t c = 0; c < n_; ++c) d[c] = sign * j[c];
                return;
            }
            const double* a = row(p - 2 * n_);
            std::ranges::fill(d, 0.0);
            for (size_t r = 0; r < n_; ++r) {
                if (a[r] == 0.0) continue;
                for (size_t c = 0; c < n_; ++c) d[c] += a[r] * J_[r * n_ + c];
            }
        }

        // H = L L', and J = L^-T, which has J J' = H^-1.
        bool factor() {
            L_.assign(n_ * n_, 0.0);
            for (size_t i = 0; i < n_; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double s = H[i * n_ + j];
                    for (size_t k = 0; k < j; ++k) s -= L_[i * n_ + k] * L_[j * n_ + k];
                    if (i == j) {
                        if (!(s > 0.0)) return false;
                        L_[i * n_ + i] = std::sqrt(s);
                    } else {
                        L_[i * n_ + j] = s / L_[j * n_ + j];
                    }
                }
            }
            J_.assign(n_ * n_, 0.0);
            for (size_t c = 0; c < n_; ++c) {// column c of L^-1 is row c of J
                for (size_t i = c; i < n_; ++i) {
                    double s = i == c ? 1.0 : 0.0;
                    for (size_t k = c; k < i; ++k) s -= L_[i * n_ + k] * J_[c * n_ + k];
                    J_[c * n_ + i] = s / L_[i * n_ + i];
                }
            }
            R_.assign(n_ * n_, 0.0);
            return true;
        }

        // Turn columns a and b of J by the rotation that takes (x, y) to (h, 0).
        void rotate(size_t a, size_t b, double cs, double sn) {
            for (size_t r = 0; r < n_; ++r) {
                const double x = J_[r * n_ + a], y = J_[r * n_ + b];
                J_[r * n_ + a] = cs * x + sn * y;
                J_[r * n_ + b] = cs * y - sn * x;
            }
        }

        // d_ still holds J' a for p: fold its tail into one number, which is the
        // new corner of R.
        void bringIn(size_t p, double multiplier) {
            const size_t q = active_.size();
            for (size_t c = n_ - 1; c > q; --c) {
                const double h = std::hypot(d_[c - 1], d_[c]);
                if (h == 0.0) continue;
                rotate(c - 1, c, d_[c - 1] / h, d_[c] / h);
                d_[c - 1] = h;
                d_[c] = 0.0;
            }
            for (size_t i = 0; i <= q; ++i) R_[i * n_ + q] = d_[i];
            active_.push_back(p);
            u_.push_back(multiplier);
        }

        void takeOut(size_t l) {
            const size_t q = active_.size();
            for (size_t c = l + 1; c < q; ++c) {
                for (size_t i = 0; i <= c; ++i) R_[i * n_ + c - 1] = R_[i * n_ + c];
            }
            for (size_t i = 0; i < q; ++i) R_[i * n_ + q - 1] = 0.0;
            for (size_t c = l; c + 1 < q; ++c) {
                const double x = R_[c * n_ + c], y = R_[(c + 1) * n_ + c];
                const double h = std::hypot(x, y);
                if (h == 0.0) continue;
                const double cs = x / h, sn = y / h;
                for (size_t k = c; k + 1 < q; ++k) {
                    const double a = R_[c * n_ + k], b = R_[(c + 1) * n_ + k];
                    R_[c * n_ + k] = cs * a + sn * b;
                    R_[(c + 1) * n_ + k] = cs * b - sn * a;
                }
                rotate(c, c + 1, cs, sn);
            }
            active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(l));
            u_.erase(u_.begin() + static_cast<std::ptrdiff_t>(l));
        }

        size_t n_ = 0;
        std::vector<double> rows_, least_, norms_;
        std::vector<double> L_, J_, R_;
        std::vector<double> d_, z_, r_, u_;
        std::vector<size_t> active_;
    };

}// namespace threepp

#endif//THREEPP_KINEMATICS_QUADRATICPROGRAM_HPP
