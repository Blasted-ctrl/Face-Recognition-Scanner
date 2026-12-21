#pragma once

#include <deque>
#include <map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Config.hpp"
#include "Sentry.hpp"
#include "Tracker.hpp"

namespace scanner {

// Everything outside the tracks that the HUD shows for one frame.
struct HudFrame {
    double now = 0.0;
    double fps = 0.0;
    double detectMs = 0.0;
    double analyseMs = 0.0;
    size_t enrolled = 0;
    const std::deque<Event>* events = nullptr;

    int enrollTrack = -1;        // track being enrolled, or -1
    bool enrollTyping = false;   // still entering the name
    std::string enrollName;
    float enrollProgress = 0.0f;
};

// Draws the overlay. Each face runs a small state machine:
//   Acquire (brackets fly in) -> Scan (sweep, ring, landmarks) -> Locked (name, telemetry) -> Lost (fade out)
// All line art goes into one layer that is alpha blended and given a soft glow in a single pass.
class Hud {
public:
    explicit Hud(const Config& config) : config_(config) {}
    void render(cv::Mat& frame, const std::vector<Track>& tracks, const HudFrame& info);

private:
    enum class Phase { Acquire, Scan, Locked, Lost };

    struct Visual {
        const Track* track = nullptr;   // null once the face is gone
        Phase phase = Phase::Acquire;
        double phaseStart = 0.0;
        double bornAt = 0.0;
        cv::Rect2f box;                 // eased toward the tracked box
        std::string label;
        cv::Scalar color;
    };

    void sync(const std::vector<Track>& tracks, double now, double dt);
    void enter(Visual& visual, Phase phase, double now);
    void blurUnknown(cv::Mat& frame, const std::vector<Track>& tracks) const;

    void drawFace(const Visual& visual, const HudFrame& info);
    void drawBrackets(const Visual& visual, double t);
    void drawScan(const Visual& visual, double t, double now);
    void drawLock(const Visual& visual, double t);
    void drawLandmarks(const Visual& visual, double t);
    void drawGaze(const Visual& visual);
    void drawLabel(cv::Mat& frame, const Visual& visual, double t);
    void drawEnroll(cv::Mat& frame, const Visual& visual, const HudFrame& info);
    void drawHeader(cv::Mat& frame, size_t faces, const HudFrame& info);
    void drawEvents(cv::Mat& frame, const HudFrame& info);
    void composite(cv::Mat& frame);

    float px(float value) const { return value * unit_; }
    void text(const std::string& value, cv::Point2f origin, float size, const cv::Scalar& color);
    float textWidth(const std::string& value, float size) const;

    const Config& config_;
    std::map<int, Visual> visuals_;
    cv::Mat layer_, alpha_, alpha3_, bloom_, bloomSmall_;
    std::vector<cv::Mat> channels_;
    float unit_ = 1.0f;     // UI scale, 1.0 at 720p
    double last_ = -1.0;
};

} // namespace scanner
