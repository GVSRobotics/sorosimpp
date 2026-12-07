#pragma once

// Keeps the simulation at a chosen speed. Every frame owes the simulated time that its wall time
// is worth; the steps that pay it run until it is paid or the frame's time for physics is used up.
// What a slow model cannot pay is dropped, so it runs slower instead of piling up work.

#include <algorithm>
#include <chrono>

namespace sorosimpp
{
    class Pacer
    {
    public:
        static constexpr double MAX = 0.0; // speed: as fast as possible

        double speed = 1.0; // simulated seconds per wall second, or MAX

        // Forgets what is owed: after a pause, a reset or a speed change.
        void restart()
        {
            owed_ = 0.0;
            fresh_ = true;
        }

        // Runs `step` (returns false to stop) as often as this frame should. dt: its length.
        // Returns the simulated time taken.
        template <typename Step> double frame(double dt, Step&& step)
        {
            const Clock::time_point now = Clock::now();
            const double wall = fresh_ ? 0.0 : std::chrono::duration<double>(now - last_).count();
            last_ = now;
            if (fresh_) { window_start_ = now; window_time_ = 0.0; achieved_ = speed == MAX ? 1.0 : speed; }
            fresh_ = false;

            owed_ += speed * wall;
            const Clock::time_point deadline = now + std::chrono::microseconds(static_cast<long long>(1e6 * BUDGET));
            double taken = 0.0;
            while ((speed == MAX || owed_ >= 0.5 * dt) && Clock::now() < deadline)
            {
                if (!step()) break;
                owed_ -= dt;
                taken += dt;
            }
            owed_ = std::clamp(owed_, -dt, std::max(dt, BACKLOG * speed));

            window_time_ += taken;
            if (const double window = std::chrono::duration<double>(now - window_start_).count(); window > WINDOW)
            {
                achieved_ = window_time_ / window;
                window_start_ = now;
                window_time_ = 0.0;
            }
            return taken;
        }

        // The speed reached over the last half second.
        double achieved() const { return achieved_; }

    private:
        using Clock = std::chrono::steady_clock;
        static constexpr double BUDGET = 0.012;  // [s] of a frame for physics: leaves room for a 60 Hz display
        static constexpr double BACKLOG = 0.03;  // [s] of wall time that may be owed
        static constexpr double WINDOW = 0.5;    // [s] between speed measurements

        double owed_ = 0.0;
        bool   fresh_ = true;
        Clock::time_point last_{}, window_start_{};
        double window_time_ = 0.0, achieved_ = 1.0;
    };
}
