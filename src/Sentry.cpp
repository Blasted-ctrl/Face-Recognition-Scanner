#include "Sentry.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace scanner {

namespace {

namespace fs = std::filesystem;

constexpr size_t kRecentEvents = 4;

std::string timestamp(const char* format) {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &t);
#else
    localtime_r(&t, &local);
#endif
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), format, &local);
    return buffer;
}

} // namespace

EventLog::EventLog(const Config& config) : config_(config) {
    const fs::path dir(config.dataDir);
    fs::create_directories(dir / "snapshots");
    const fs::path file = dir / "events.csv";
    const bool fresh = !fs::exists(file);
    csv_.open(file, std::ios::app);
    if (fresh && csv_) {
        csv_ << "date,time,name,enrolled,similarity,seconds,blinks,snapshot\n";
    }
}

void EventLog::arrived(const Track& track, double now) {
    const bool known = track.identity.status == Identity::Status::Known;
    push({timestamp("%H:%M:%S"), track.identity.name + (known ? " RECOGNISED" : " AT THE CAMERA"), known, now});
}

void EventLog::departed(const Track& track, double now) {
    if (!track.identity.settled()) {
        return;
    }
    const bool known = track.identity.status == Identity::Status::Known;
    const std::string snapshot = saveSnapshot(track, timestamp("%Y%m%d_%H%M%S"));
    const double seconds = track.lastSeen - track.bornAt;
    if (csv_) {
        char numbers[64];
        std::snprintf(numbers, sizeof(numbers), "%.3f,%.1f,%d", track.identity.similarity, seconds, track.eyes.blinks);
        csv_ << timestamp("%Y-%m-%d,%H:%M:%S") << ',' << track.identity.name << ',' << (known ? "yes" : "no") << ','
             << numbers << ',' << snapshot << '\n';
        csv_.flush();
    }
    char text[96];
    std::snprintf(text, sizeof(text), "%s LEFT AFTER %.0fs", track.identity.name.c_str(), seconds);
    push({timestamp("%H:%M:%S"), text, known, now});
}

std::string EventLog::saveSnapshot(const Track& track, const std::string& stamp) const {
    if (track.bestCrop.empty()) {
        return {};
    }
    cv::Mat image = track.bestCrop;
    if (config_.privacyBlur && track.identity.status != Identity::Status::Known) {
        const int kernel = (std::max(image.cols, image.rows) / 6) | 1;
        cv::GaussianBlur(track.bestCrop, image, cv::Size(kernel, kernel), 0.0);
    }
    const fs::path file =
        fs::path(config_.dataDir) / "snapshots" / (stamp + "_track" + std::to_string(track.id) + ".jpg");
    return cv::imwrite(file.string(), image) ? file.string() : std::string();
}

void EventLog::push(Event event) {
    recent_.push_front(std::move(event));
    if (recent_.size() > kRecentEvents) {
        recent_.pop_back();
    }
}

} // namespace scanner
