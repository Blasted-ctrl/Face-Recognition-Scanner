#include "Tracker.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace scanner {

namespace {

constexpr float kVelocitySmoothing = 0.5f;
constexpr float kCoastDamping = 0.85f;  // an unmatched track slows down instead of drifting away

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float overlap = (a & b).area();
    const float total = a.area() + b.area() - overlap;
    return total > 0.0f ? overlap / total : 0.0f;
}

struct Pair {
    float overlap;
    size_t track;
    size_t face;
};

} // namespace

bool Identity::vote(const Match& match, int votesToConfirm) {
    if (settled() && match.name == name) {
        similarity = match.similarity;
        candidate_.clear();
        streak_ = 0;
        return false;
    }
    // Once someone is identified, a failed match alone never takes the label away.
    // Staying on the same track is stronger evidence than one bad angle.
    if (settled() && match.name.empty()) {
        return false;
    }
    if (streak_ > 0 && match.name == candidate_) {
        ++streak_;
    } else {
        candidate_ = match.name;
        streak_ = 1;
    }
    return streak_ >= votesToConfirm;
}

void Identity::assign(const Match& match) {
    name = match.name;
    similarity = match.similarity;
    status = match.known ? Status::Known : Status::Visitor;
    candidate_.clear();
    streak_ = 0;
}

void ExpressionState::blend(const ExpressionClassifier::Scores& fresh, float weight) {
    const float w = top < 0 ? 1.0f : weight;
    for (int i = 0; i < ExpressionClassifier::kClasses; ++i) {
        scores[i] += (fresh[i] - scores[i]) * w;
    }
    top = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

void Tracker::update(const std::vector<Face>& faces, double now) {
    // Move every track to where it should be this frame.
    for (Track& track : tracks_) {
        track.face.box.x += track.velocity.x;
        track.face.box.y += track.velocity.y;
    }

    // Greedy matching, best overlap first.
    std::vector<Pair> pairs;
    for (size_t t = 0; t < tracks_.size(); ++t) {
        for (size_t f = 0; f < faces.size(); ++f) {
            const float overlap = iou(tracks_[t].face.box, faces[f].box);
            if (overlap >= config_.matchIou) {
                pairs.push_back({overlap, t, f});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.overlap > b.overlap; });

    std::vector<bool> trackUsed(tracks_.size(), false);
    std::vector<bool> faceUsed(faces.size(), false);
    for (const Pair& pair : pairs) {
        if (trackUsed[pair.track] || faceUsed[pair.face]) {
            continue;
        }
        trackUsed[pair.track] = true;
        faceUsed[pair.face] = true;

        Track& track = tracks_[pair.track];
        const Face& face = faces[pair.face];
        // The box was already advanced by the old velocity, so the residual corrects it.
        const cv::Point2f residual = face.center() - track.face.center();
        track.velocity += residual * kVelocitySmoothing;
        track.face = face;
        track.missed = 0;
        ++track.hits;
        track.lastSeen = now;
    }

    for (size_t t = 0; t < tracks_.size(); ++t) {
        if (!trackUsed[t]) {
            ++tracks_[t].missed;
            tracks_[t].velocity *= kCoastDamping;
        }
    }
    const auto gone = std::stable_partition(tracks_.begin(), tracks_.end(), [this](const Track& track) {
        return track.missed <= config_.maxMissedFrames;
    });
    std::move(gone, tracks_.end(), std::back_inserter(finished_));
    tracks_.erase(gone, tracks_.end());

    for (size_t f = 0; f < faces.size(); ++f) {
        if (faceUsed[f]) {
            continue;
        }
        Track track;
        track.id = nextId_++;
        track.face = faces[f];
        track.hits = 1;
        track.bornAt = now;
        track.lastSeen = now;
        tracks_.push_back(std::move(track));
    }
}

std::vector<Track> Tracker::takeFinished() {
    return std::exchange(finished_, {});
}

} // namespace scanner
