#pragma once

#include <deque>
#include <fstream>
#include <string>

#include "Config.hpp"
#include "Tracker.hpp"

namespace scanner {

struct Event {
    std::string clock;      // HH:MM:SS
    std::string text;
    bool known = false;
    double shownAt = 0.0;   // app time, drives the fade in the HUD
};

// Doorbell style visit log. Every visit becomes one CSV row with a snapshot of the best view.
class EventLog {
public:
    explicit EventLog(const Config& config);

    void arrived(const Track& track, double now);
    void departed(const Track& track, double now);

    const std::deque<Event>& recent() const { return recent_; }

private:
    std::string saveSnapshot(const Track& track, const std::string& stamp) const;
    void push(Event event);

    const Config& config_;
    std::ofstream csv_;
    std::deque<Event> recent_;
};

} // namespace scanner
