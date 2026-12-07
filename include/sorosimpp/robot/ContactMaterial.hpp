#pragma once

// Contact material: the parameters of the contact law between two bodies.
// Each collision geometry may carry its own (CollisionGeometry::material); a pair's
// parameters combine its two geometries' values (combine_contact_params), unless the
// pair is overridden (CollisionModel::set_pair_contact_params). A geometry with no
// material uses the solver's default (ImexStepOptions::contact).

#include <cmath>

namespace sorosimpp
{
    // Compliant-contact material: a selectable normal law (Hunt-Crossley or
    // linear Kelvin-Voigt) with the physical stiffness/damping used directly,
    // plus regularized (soft-norm) lagged Coulomb friction.
    struct ContactParams
    {
        // Normal force as a function of penetration delta and normal speed vn
        // (vn > 0 == separating), with penetration exponent n (1 = linear,
        // 1.5 = Hertzian):
        //   HuntCrossley  fn = k*delta^n * (1 - d*vn)  -- d is the H-C dissipation [s/m]
        //   KelvinVoigt   fn = k*delta^n - c*vn        -- c is a linear damper     [N*s/m]
        enum class NormalModel { HuntCrossley, KelvinVoigt };
        NormalModel normal_model = NormalModel::HuntCrossley;

        double k       = 1.0e4;  // normal stiffness                        [N/m^n] (n=1: N/m)
        double n       = 1.0;    // penetration exponent (1 = linear, 1.5 = Hertzian)
        double d       = 0.0;    // Hunt-Crossley dissipation coefficient   [s/m]    (used iff normal_model == HuntCrossley)
        double c       = 0.0;    // Kelvin-Voigt normal damping coefficient [N*s/m]  (used iff normal_model == KelvinVoigt)
        double mu      = 0.5;    // Coulomb (sliding) friction coefficient
        double eps_s   = 1.0e-4; // sliding stiction regularization         [m/s]
        double mu_roll = 0.0;    // rolling-resistance coefficient          [m]  (0 disables)
        double mu_spin = 0.0;    // spin (drilling) friction about the normal  [m]  (0 disables)
        double eps_w   = 1.0e-3; // angular stiction regularization         [rad/s]
    };

    // Parameters for a contact between materials a and b. Equal inputs return
    // the value unchanged, so identical materials reproduce a single-material run
    // exactly.
    //   friction mu, mu_roll, mu_spin : geometric mean sqrt(a*b)
    //   stiffness k, damper c         : harmonic mean 2ab/(a+b) (springs/dampers in series, rescaled)
    //   dissipation d, eps_s, eps_w   : arithmetic mean
    //   normal_model, n               : taken from a (both materials should agree)
    inline ContactParams combine_contact_params(const ContactParams& a, const ContactParams& b)
    {
        auto geometric = [](double x, double y) { return x == y ? x : std::sqrt(x * y); };
        auto harmonic  = [](double x, double y) { return x == y ? x : (x + y > 0.0 ? 2.0 * x * y / (x + y) : 0.0); };
        auto mean      = [](double x, double y) { return x == y ? x : 0.5 * (x + y); };
        ContactParams r = a;
        r.k       = harmonic(a.k, b.k);
        r.c       = harmonic(a.c, b.c);
        r.d       = mean(a.d, b.d);
        r.mu      = geometric(a.mu, b.mu);
        r.mu_roll = geometric(a.mu_roll, b.mu_roll);
        r.mu_spin = geometric(a.mu_spin, b.mu_spin);
        r.eps_s   = mean(a.eps_s, b.eps_s);
        r.eps_w   = mean(a.eps_w, b.eps_w);
        return r;
    }
} // namespace sorosimpp
