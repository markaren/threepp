
#include "threepp/core/Clock.hpp"

#include <chrono>

using namespace threepp;


struct Clock::Impl {

    Clock& scope;
    std::chrono::time_point<std::chrono::steady_clock> oldTime_;
    // What elapsedTime is rounded from: a float sum of frame times runs fast
    // after hours, and stops once a frame is less than half its last digit.
    double elapsed_ = 0;

    explicit Impl(Clock& scope): scope(scope) {}

    void start() {

        oldTime_ = std::chrono::steady_clock::now();
        elapsed_ = 0;
        scope.elapsedTime = 0;
        scope.running = true;
    }

    void stop() {

        getElapsedTime();
        scope.running = false;
        scope.autoStart = false;
    }

    float getElapsedTime() {

        getDelta();
        return scope.elapsedTime;
    }

    float getDelta() {

        double diff = 0;

        if (scope.autoStart && !scope.running) {

            start();
            return 0;
        }

        if (scope.running) {

            const auto newTime = std::chrono::steady_clock::now();

            diff = std::chrono::duration<double>(newTime - oldTime_).count();
            oldTime_ = newTime;

            // elapsedTime is public: one set from outside is counted on from.
            if (static_cast<float>(elapsed_) != scope.elapsedTime) elapsed_ = scope.elapsedTime;

            elapsed_ += diff;
            scope.elapsedTime = static_cast<float>(elapsed_);
        }

        return static_cast<float>(diff);
    }
};

Clock::Clock(bool autoStart)
    : autoStart(autoStart),
      pimpl_(std::make_unique<Impl>(*this)) {}


void Clock::start() {

    pimpl_->start();
}

void Clock::stop() {

    pimpl_->stop();
}

float Clock::getElapsedTime() {

    return pimpl_->getElapsedTime();
}

float Clock::getDelta() {

    return pimpl_->getDelta();
}

Clock::~Clock() = default;
