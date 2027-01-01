#include "Hud.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace scanner {

namespace {

// Palette, BGR. One accent per state, everything else stays neutral.
const cv::Scalar kNeutral(236, 236, 236);
const cv::Scalar kScan(255, 196, 92);
const cv::Scalar kKnown(150, 232, 112);
const cv::Scalar kVisitor(72, 184, 255);

// Timings in seconds.
constexpr double kAcquireTime = 0.28;
constexpr double kMinScanTime = 0.9;    // a face is always scanned at least this long before it locks
constexpr double kLockTime = 0.55;
constexpr double kLostTime = 0.32;
constexpr double kSweepPeriod = 1.5;
constexpr double kTypeSpeed = 38.0;     // characters per second
constexpr double kEventLife = 6.0;
constexpr double kFollowRate = 16.0;    // how quickly brackets catch up with the face

constexpr float kGazeDeadZone = 6.0f;   // degrees
constexpr double kHintLife = 12.0;      // key hints fade out after this long
constexpr float kMinUnit = 0.7f, kMaxUnit = 2.0f;

constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
constexpr float kLetterSpacing = 1.6f;

double clamp01(double v) { return std::clamp(v, 0.0, 1.0); }
double easeOutCubic(double t) { t = 1.0 - clamp01(t); return 1.0 - t * t * t; }
double easeInOutQuad(double t) { t = clamp01(t); return t < 0.5 ? 2.0 * t * t : 1.0 - 2.0 * (1.0 - t) * (1.0 - t); }
double easeOutBack(double t) {
    t = clamp01(t) - 1.0;
    constexpr double overshoot = 1.9;
    return 1.0 + (overshoot + 1.0) * t * t * t + overshoot * t * t;
}

// Colours are premultiplied, so fading a stroke is just scaling it.
cv::Scalar fade(const cv::Scalar& color, double alpha) { return color * clamp01(alpha); }

cv::Scalar mix(const cv::Scalar& a, const cv::Scalar& b, double t) {
    t = clamp01(t);
    return a * (1.0 - t) + b * t;
}

cv::Rect2f inflate(const cv::Rect2f& box, float amount) {
    return {box.x - amount, box.y - amount, box.width + 2.0f * amount, box.height + 2.0f * amount};
}

cv::Point2f centerOf(const cv::Rect2f& box) {
    return {box.x + box.width * 0.5f, box.y + box.height * 0.5f};
}

void line(cv::Mat& layer, cv::Point2f a, cv::Point2f b, const cv::Scalar& color, int thickness = 1) {
    cv::line(layer, a, b, color, thickness, cv::LINE_AA);
}

void arc(cv::Mat& layer, cv::Point2f center, float radius, double from, double to, const cv::Scalar& color,
         int thickness = 1) {
    cv::ellipse(layer, center, cv::Size2f(radius, radius), 0.0, from, to, color, thickness, cv::LINE_AA);
}

void darken(cv::Mat& frame, cv::Rect area, double keep) {
    area &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (area.area() > 0) {
        cv::Mat region = frame(area);
        region.convertTo(region, -1, keep);
    }
}

} // namespace

void Hud::render(cv::Mat& frame, const std::vector<Track>& tracks, const HudFrame& info) {
    const double dt = last_ < 0.0 ? 0.0 : info.now - last_;
    last_ = info.now;
    unit_ = std::clamp(frame.rows / 720.0f, kMinUnit, kMaxUnit);
    layer_.create(frame.size(), CV_8UC3);
    layer_.setTo(0);

    sync(tracks, info.now, dt);
    if (config_.privacyBlur) {
        blurUnknown(frame, tracks);
    }
    for (const auto& [id, visual] : visuals_) {
        drawFace(visual, info);
        if (visual.track != nullptr) {
            if (id == info.enrollTrack) {
                drawEnroll(frame, visual, info);
            } else {
                drawLabel(frame, visual, info.now - visual.phaseStart);
            }
        }
    }
    drawHeader(frame, tracks.size(), info);
    drawEvents(frame, info);
    composite(frame);
}

void Hud::sync(const std::vector<Track>& tracks, double now, double dt) {
    for (auto& [id, visual] : visuals_) {
        visual.track = nullptr;
    }
    const float follow = static_cast<float>(1.0 - std::exp(-dt * kFollowRate));
    for (const Track& track : tracks) {
        if (!track.visible() && track.missed > 3) {
            continue;
        }
        const auto [it, created] = visuals_.try_emplace(track.id);
        Visual& visual = it->second;
        visual.track = &track;
        if (created) {
            visual.box = track.face.box;
            visual.color = kScan;
            visual.bornAt = now;
            enter(visual, Phase::Acquire, now);
        }
        visual.box.x += (track.face.box.x - visual.box.x) * follow;
        visual.box.y += (track.face.box.y - visual.box.y) * follow;
        visual.box.width += (track.face.box.width - visual.box.width) * follow;
        visual.box.height += (track.face.box.height - visual.box.height) * follow;

        const Identity& identity = track.identity;
        const bool scanned = now - visual.bornAt >= kMinScanTime;
        if (identity.settled() && scanned && (visual.phase != Phase::Locked || visual.label != identity.name)) {
            visual.label = identity.name;
            visual.color = identity.status == Identity::Status::Known ? kKnown : kVisitor;
            enter(visual, Phase::Locked, now);
        } else if (visual.phase == Phase::Acquire && now - visual.phaseStart >= kAcquireTime) {
            enter(visual, Phase::Scan, now);
        } else if (visual.phase == Phase::Lost) {
            enter(visual, Phase::Scan, now);
        }
    }
    for (auto it = visuals_.begin(); it != visuals_.end();) {
        Visual& visual = it->second;
        if (visual.track == nullptr && visual.phase != Phase::Lost) {
            enter(visual, Phase::Lost, now);
        }
        if (visual.phase == Phase::Lost && now - visual.phaseStart > kLostTime) {
            it = visuals_.erase(it);
        } else {
            ++it;
        }
    }
}

void Hud::enter(Visual& visual, Phase phase, double now) {
    visual.phase = phase;
    visual.phaseStart = now;
}

void Hud::blurUnknown(cv::Mat& frame, const std::vector<Track>& tracks) const {
    for (const Track& track : tracks) {
        if (track.identity.status == Identity::Status::Known) {
            continue;
        }
        const cv::Rect area = cv::Rect(inflate(track.face.box, track.face.box.width * 0.1f)) &
                              cv::Rect(0, 0, frame.cols, frame.rows);
        if (area.area() == 0) {
            continue;
        }
        const int kernel = (std::max(area.width, area.height) / 4) | 1;
        cv::Mat region = frame(area);
        cv::GaussianBlur(region, region, cv::Size(kernel, kernel), 0.0);
    }
}

void Hud::drawFace(const Visual& visual, const HudFrame& info) {
    const double t = info.now - visual.phaseStart;
    drawBrackets(visual, t);
    if (visual.track == nullptr) {
        return;
    }
    if (visual.phase == Phase::Scan) {
        drawScan(visual, t, info.now);
    } else if (visual.phase == Phase::Locked) {
        drawLock(visual, t);
    }
    if (visual.phase != Phase::Acquire && visual.track->visible()) {
        drawLandmarks(visual, t);
        if (visual.phase == Phase::Locked) {
            drawGaze(visual);
        }
    }
}

void Hud::drawBrackets(const Visual& visual, double t) {
    float spread = 0.0f;    // how far the brackets sit outside the face box
    double alpha = 1.0;
    cv::Scalar color = visual.color;
    const float size = std::min(visual.box.width, visual.box.height);
    switch (visual.phase) {
        case Phase::Acquire:
            spread = static_cast<float>((1.0 - easeOutCubic(t / kAcquireTime)) * size * 0.45);
            alpha = easeOutCubic(t / kAcquireTime);
            break;
        case Phase::Scan:
            break;
        case Phase::Locked:
            // Snap inward with a little overshoot while the colour settles.
            spread = static_cast<float>(-px(7.0f) * easeOutBack(t / 0.3));
            color = mix(kScan, visual.color, t / 0.25);
            break;
        case Phase::Lost:
            spread = static_cast<float>(easeOutCubic(t / kLostTime) * size * 0.25);
            alpha = 1.0 - easeInOutQuad(t / kLostTime);
            break;
    }
    const cv::Rect2f box = inflate(visual.box, px(10.0f) + spread);
    const float arm = std::max(px(10.0f), size * 0.16f);
    const cv::Scalar stroke = fade(color, alpha);
    const int thickness = std::max(2, cvRound(px(2.0f)));

    const cv::Point2f corners[4] = {box.tl(), {box.x + box.width, box.y}, box.br(), {box.x, box.y + box.height}};
    const cv::Point2f along[4] = {{1, 0}, {-1, 0}, {-1, 0}, {1, 0}};
    const cv::Point2f down[4] = {{0, 1}, {0, 1}, {0, -1}, {0, -1}};
    for (int i = 0; i < 4; ++i) {
        line(layer_, corners[i], corners[i] + along[i] * arm, stroke, thickness);
        line(layer_, corners[i], corners[i] + down[i] * arm, stroke, thickness);
    }
}

void Hud::drawScan(const Visual& visual, double t, double now) {
    const cv::Rect2f box = inflate(visual.box, px(4.0f));
    const double appear = easeOutCubic(t / 0.25);

    // Sweep line with a short trail behind it.
    const double phase = std::fmod(now, kSweepPeriod) / kSweepPeriod;
    const double position = easeInOutQuad(phase < 0.5 ? phase * 2.0 : 2.0 - phase * 2.0);
    const double direction = phase < 0.5 ? -1.0 : 1.0;
    const float y = box.y + static_cast<float>(position) * box.height;
    constexpr int kTrail = 9;
    for (int i = 0; i < kTrail; ++i) {
        const float trailY = y + static_cast<float>(direction * i * px(3.0f));
        if (trailY < box.y || trailY > box.y + box.height) {
            continue;
        }
        const double strength = (i == 0 ? 0.9 : 0.35 * (1.0 - static_cast<double>(i) / kTrail)) * appear;
        line(layer_, {box.x, trailY}, {box.x + box.width, trailY}, fade(kScan, strength));
    }

    // Two arcs circling the face.
    const cv::Point2f center = centerOf(visual.box);
    const float radius = std::max(visual.box.width, visual.box.height) * 0.78f;
    const double spin = now * 140.0;
    arc(layer_, center, radius, spin, spin + 70.0, fade(kScan, 0.9 * appear), 2);
    arc(layer_, center, radius, spin + 180.0, spin + 250.0, fade(kScan, 0.9 * appear), 2);
    arc(layer_, center, radius, 0.0, 360.0, fade(kNeutral, 0.14 * appear));
}

void Hud::drawLock(const Visual& visual, double t) {
    // The ring closes around the face, then relaxes into a faint outline.
    const cv::Point2f center = centerOf(visual.box);
    const float radius = std::max(visual.box.width, visual.box.height) * 0.78f;
    const double sweep = easeOutCubic(t / kLockTime) * 360.0;
    const double settle = 1.0 - 0.72 * easeInOutQuad((t - kLockTime) / 0.5);
    arc(layer_, center, radius, -90.0, -90.0 + sweep, fade(visual.color, settle), t < kLockTime + 0.5 ? 2 : 1);
}

void Hud::drawLandmarks(const Visual& visual, double t) {
    const Face& face = visual.track->face;
    const bool locked = visual.phase == Phase::Locked;
    const cv::Scalar color = locked ? visual.color : kScan;
    const double strength = locked ? 0.55 : 0.9;
    const float dot = std::max(1.5f, face.eyeDistance() * 0.035f);

    // Points appear one after another while scanning.
    constexpr double kStagger = 0.08;
    for (int i = 0; i < LandmarkCount; ++i) {
        const double appear = locked ? 1.0 : easeOutCubic((t - i * kStagger) / 0.2);
        if (appear <= 0.0) {
            continue;
        }
        const bool isEye = i == RightEye || i == LeftEye;
        if (isEye && visual.track->eyes.closed) {
            const cv::Point2f half(face.eyeDistance() * 0.11f, 0.0f);
            line(layer_, face.landmarks[i] - half, face.landmarks[i] + half, fade(color, strength));
        } else if (isEye) {
            cv::circle(layer_, face.landmarks[i], cvRound(face.eyeDistance() * 0.11f * appear), fade(color, strength), 1,
                       cv::LINE_AA);
        }
        cv::circle(layer_, face.landmarks[i], cvRound(dot), fade(color, appear), cv::FILLED, cv::LINE_AA);
    }

    const double mesh = locked ? 0.22 : 0.4 * easeOutCubic((t - LandmarkCount * kStagger) / 0.3);
    if (mesh > 0.0) {
        static const int kEdges[][2] = {{RightEye, LeftEye},   {RightEye, NoseTip},     {LeftEye, NoseTip},
                                        {NoseTip, MouthRight}, {NoseTip, MouthLeft},    {MouthRight, MouthLeft},
                                        {RightEye, MouthRight}, {LeftEye, MouthLeft}};
        for (const auto& edge : kEdges) {
            line(layer_, face.landmarks[edge[0]], face.landmarks[edge[1]], fade(color, mesh));
        }
    }
}

void Hud::drawGaze(const Visual& visual) {
    const Track& track = *visual.track;
    if (!track.gaze.valid) {
        return;
    }
    const Face& face = track.face;
    const cv::Point2f origin = (face.landmarks[RightEye] + face.landmarks[LeftEye]) * 0.5f;
    // A small dead zone keeps the pointer still while the person looks at the camera.
    // Past it, 45 degrees maps to roughly one face width.
    cv::Point2f direction(track.gaze.direction.x, -track.gaze.direction.y);
    const float angle = std::hypot(direction.x, direction.y);
    if (angle < kGazeDeadZone) {
        cv::circle(layer_, origin, cvRound(px(4.0f)), fade(visual.color, 0.9), 1, cv::LINE_AA);
        return;
    }
    const cv::Point2f offset = direction * ((angle - kGazeDeadZone) / angle) * (face.box.width / 45.0f);
    const cv::Scalar color = track.eyes.attentive ? visual.color : kVisitor;
    line(layer_, origin, origin + offset, fade(color, 0.85), 2);
    cv::circle(layer_, origin + offset, cvRound(px(4.0f)), fade(color, 0.95), cv::FILLED, cv::LINE_AA);
}

void Hud::drawLabel(cv::Mat& frame, const Visual& visual, double t) {
    const Track& track = *visual.track;
    std::string title = "SCANNING";
    std::string detail;
    if (visual.phase == Phase::Acquire) {
        title = "FACE FOUND";
    } else if (visual.phase == Phase::Locked) {
        title = visual.label;
        char buffer[48];
        if (track.identity.status == Identity::Status::Known) {
            std::snprintf(buffer, sizeof(buffer), "MATCH %.2f", track.identity.similarity);
            detail = buffer;
        } else {
            detail = "NOT ENROLLED";
        }
        // The name types itself in.
        const size_t shown = static_cast<size_t>(std::max(0.0, (t - 0.12) * kTypeSpeed));
        title = title.substr(0, std::min(title.size(), shown));
    }

    std::string telemetry;
    if (visual.phase == Phase::Locked && t > 0.5) {
        char buffer[96];
        if (config_.expressions && track.expression.top >= 0) {
            std::snprintf(buffer, sizeof(buffer), "%s %d%%   ", ExpressionClassifier::label(track.expression.top),
                          cvRound(track.expression.confidence() * 100.0f));
            telemetry += buffer;
        }
        if (track.gaze.valid) {
            std::snprintf(buffer, sizeof(buffer), "GAZE %s   BLINKS %d", gazeLabel(track.gaze.zone), track.eyes.blinks);
            telemetry += buffer;
            if (!track.eyes.attentive) {
                detail = "LOOKING AWAY";
            }
        }
    }

    const float titleSize = 0.62f, smallSize = 0.42f;
    const float width = std::max({textWidth(title, titleSize), textWidth(detail, smallSize),
                                  textWidth(telemetry, smallSize), px(120.0f)});
    const float lineGap = px(20.0f);
    const float height = px(30.0f) + (detail.empty() ? 0.0f : lineGap) + (telemetry.empty() ? 0.0f : lineGap);
    cv::Point2f origin(visual.box.x - px(10.0f), visual.box.y + visual.box.height + px(22.0f));
    if (origin.y + height > frame.rows) {
        origin.y = visual.box.y - px(22.0f) - height;     // no room below, go above the face
    }
    origin.x = std::clamp(origin.x, px(8.0f), std::max(px(8.0f), frame.cols - width - px(24.0f)));

    darken(frame, cv::Rect(cv::Rect2f(origin.x, origin.y, width + px(20.0f), height)), 0.45);
    line(layer_, origin, {origin.x, origin.y + height}, fade(visual.color, 0.9), 2);

    cv::Point2f cursor(origin.x + px(10.0f), origin.y + px(21.0f));
    text(title, cursor, titleSize, visual.phase == Phase::Locked ? visual.color : kNeutral);
    if (!detail.empty()) {
        cursor.y += lineGap;
        text(detail, cursor, smallSize, fade(kNeutral, 0.8));
    }
    if (!telemetry.empty()) {
        cursor.y += lineGap;
        text(telemetry, cursor, smallSize, fade(kNeutral, 0.62 * easeOutCubic((t - 0.5) / 0.3)));
    }
}

void Hud::drawEnroll(cv::Mat& frame, const Visual& visual, const HudFrame& info) {
    // Segmented ring that fills as samples are captured.
    const cv::Point2f center = centerOf(visual.box);
    const float radius = std::max(visual.box.width, visual.box.height) * 0.92f;
    const int segments = config_.enrollSamples;
    const double step = 360.0 / segments;
    for (int i = 0; i < segments; ++i) {
        const bool filled = !info.enrollTyping && i < cvRound(info.enrollProgress * segments);
        arc(layer_, center, radius, -90.0 + i * step + 4.0, -90.0 + (i + 1) * step - 4.0,
            filled ? kKnown : fade(kNeutral, 0.3), filled ? 3 : 2);
    }

    const bool cursorOn = std::fmod(info.now, 1.0) < 0.5;
    const std::string title = info.enrollTyping ? "NAME: " + info.enrollName + (cursorOn ? "_" : " ")
                                                : "ENROLLING " + info.enrollName;
    const std::string hint = info.enrollTyping ? "TYPE A NAME, ENTER TO START, ESC TO CANCEL"
                                               : "LOOK AT THE CAMERA AND TURN YOUR HEAD SLOWLY";
    const float width = std::max(textWidth(title, 0.62f), textWidth(hint, 0.42f));
    cv::Point2f origin(center.x - width * 0.5f, center.y + radius + px(34.0f));
    origin.x = std::clamp(origin.x, px(8.0f), std::max(px(8.0f), frame.cols - width - px(16.0f)));
    origin.y = std::min(origin.y, frame.rows - px(40.0f));
    darken(frame, cv::Rect(cv::Rect2f(origin.x - px(10.0f), origin.y - px(22.0f), width + px(20.0f), px(52.0f))), 0.4);
    text(title, origin, 0.62f, kKnown);
    text(hint, {origin.x, origin.y + px(20.0f)}, 0.42f, fade(kNeutral, 0.75));
}

void Hud::drawHeader(cv::Mat& frame, size_t faces, const HudFrame& info) {
    const int band = cvRound(px(38.0f));
    darken(frame, cv::Rect(0, 0, frame.cols, band), 0.5);
    line(layer_, {0.0f, static_cast<float>(band)}, {static_cast<float>(frame.cols), static_cast<float>(band)},
         fade(kNeutral, 0.25));

    // A slow pulse shows the pipeline is alive.
    const double pulse = 0.55 + 0.45 * std::sin(info.now * 3.0);
    cv::circle(layer_, {cvRound(px(20.0f)), band / 2}, cvRound(px(4.0f)), fade(kScan, pulse), cv::FILLED, cv::LINE_AA);
    text("FACE SCANNER", {px(34.0f), band * 0.5f + px(5.0f)}, 0.5f, kNeutral);

    char stats[160];
    std::snprintf(stats, sizeof(stats), "FACES %zu    ENROLLED %zu    %.0f FPS    DETECT %.1f MS    ANALYSE %.1f MS",
                  faces, info.enrolled, info.fps, info.detectMs, info.analyseMs);
    text(stats, {frame.cols - textWidth(stats, 0.42f) - px(16.0f), band * 0.5f + px(5.0f)}, 0.42f, fade(kNeutral, 0.7));

    const char* keys = "E ENROLL    B BLUR    M EXPRESSION    ESC QUIT";
    const double hint = 0.5 * (1.0 - easeInOutQuad((info.now - kHintLife) / 1.0));
    text(keys, {frame.cols - textWidth(keys, 0.38f) - px(16.0f), frame.rows - px(14.0f)}, 0.38f, fade(kNeutral, hint));
}

void Hud::drawEvents(cv::Mat& frame, const HudFrame& info) {
    if (info.events == nullptr) {
        return;
    }
    float y = frame.rows - px(16.0f);
    for (const Event& event : *info.events) {
        const double age = info.now - event.shownAt;
        if (age > kEventLife) {
            continue;
        }
        const double alpha = easeOutCubic(age / 0.3) * (1.0 - easeInOutQuad((age - (kEventLife - 1.0)) / 1.0));
        const float slide = static_cast<float>((1.0 - easeOutCubic(age / 0.3)) * px(18.0f));
        const std::string row = event.clock + "   " + event.text;
        const cv::Point2f origin(px(22.0f) - slide, y);
        line(layer_, {origin.x - px(8.0f), y - px(11.0f)}, {origin.x - px(8.0f), y + px(3.0f)},
             fade(event.known ? kKnown : kVisitor, alpha), 2);
        text(row, origin, 0.42f, fade(kNeutral, 0.8 * alpha));
        y -= px(22.0f);
    }
}

void Hud::composite(cv::Mat& frame) {
    // Coverage is the brightest channel of the premultiplied layer.
    cv::split(layer_, channels_);
    cv::max(channels_[0], channels_[1], alpha_);
    cv::max(alpha_, channels_[2], alpha_);
    cv::bitwise_not(alpha_, alpha_);
    cv::cvtColor(alpha_, alpha3_, cv::COLOR_GRAY2BGR);
    cv::multiply(frame, alpha3_, frame, 1.0 / 255.0);
    cv::add(frame, layer_, frame);

    // Soft glow, computed at quarter size.
    cv::resize(layer_, bloomSmall_, cv::Size(), 0.25, 0.25, cv::INTER_AREA);
    cv::GaussianBlur(bloomSmall_, bloomSmall_, cv::Size(0, 0), 2.5 * unit_ + 0.5);
    cv::resize(bloomSmall_, bloom_, frame.size(), 0.0, 0.0, cv::INTER_LINEAR);
    cv::addWeighted(frame, 1.0, bloom_, 0.55, 0.0, frame);
}

void Hud::text(const std::string& value, cv::Point2f origin, float size, const cv::Scalar& color) {
    const double scale = size * unit_;
    char glyph[2] = {0, 0};
    for (const char c : value) {
        glyph[0] = c;
        cv::putText(layer_, glyph, origin, kFont, scale, color, 1, cv::LINE_AA);
        origin.x += cv::getTextSize(glyph, kFont, scale, 1, nullptr).width + kLetterSpacing * unit_;
    }
}

float Hud::textWidth(const std::string& value, float size) const {
    const double scale = size * unit_;
    float width = 0.0f;
    char glyph[2] = {0, 0};
    for (const char c : value) {
        glyph[0] = c;
        width += cv::getTextSize(glyph, kFont, scale, 1, nullptr).width + kLetterSpacing * unit_;
    }
    return width;
}

} // namespace scanner
