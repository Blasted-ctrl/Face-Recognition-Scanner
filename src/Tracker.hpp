#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Config.hpp"
#include "Gallery.hpp"
#include "Gaze.hpp"
#include "Vision.hpp"

namespace scanner {

// Who a tracked face is. A label is only shown after several consecutive results agree.
struct Identity {
    enum class Status { Pending, Known, Visitor };

    Status status = Status::Pending;
    std::string name;
    float similarity = 0.0f;
    double lastCheck = -1.0;

    bool settled() const { return status != Status::Pending; }

    // Feeds one recognition result. Returns true once enough consecutive results agree on a
    // label that differs from the current one; the caller then calls assign().
    bool vote(const Match& match, int votesToConfirm);
    void assign(const Match& match);

private:
    std::string candidate_;
    int streak_ = 0;
};

struct ExpressionState {
    ExpressionClassifier::Scores scores{};
    int top = -1;
    double lastUpdate = -1.0;

    void blend(const ExpressionClassifier::Scores& fresh, float weight);
    float confidence() const { return top >= 0 ? scores[top] : 0.0f; }
};

// One person followed across frames.
struct Track {
    int id = 0;
    Face face;                  // latest detection, or the predicted box while unmatched
    cv::Point2f velocity;       // pixels per frame
    int hits = 0;
    int missed = 0;
    double bornAt = 0.0;
    double lastSeen = 0.0;

    Identity identity;
    ExpressionState expression;
    Gaze gaze;
    EyeActivity eyes;

    cv::Mat bestCrop;           // sharpest, largest view of this person so far
    float bestQuality = 0.0f;

    bool visible() const { return missed == 0; }
};

// Keeps stable ids for every face in view by matching detections to predicted boxes.
class Tracker {
public:
    explicit Tracker(const Config& config) : config_(config) {}

    void update(const std::vector<Face>& faces, double now);

    std::vector<Track>& tracks() { return tracks_; }
    const std::vector<Track>& tracks() const { return tracks_; }

    // Tracks that left the frame since the last call.
    std::vector<Track> takeFinished();

private:
    const Config& config_;
    std::vector<Track> tracks_;
    std::vector<Track> finished_;
    int nextId_ = 1;
};

} // namespace scanner
