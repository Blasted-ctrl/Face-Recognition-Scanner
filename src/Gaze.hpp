#pragma once

#include <opencv2/core.hpp>

#include "Config.hpp"
#include "Vision.hpp"

namespace scanner {

// Directions are in image space: Left means toward the left edge of the frame.
enum class GazeZone { Camera, Left, Right, Up, Down };

const char* gazeLabel(GazeZone zone);

struct Gaze {
    bool valid = false;
    float yaw = 0.0f;            // head rotation in degrees relative to the camera, positive toward image right
    float pitch = 0.0f;          // positive looking up
    float roll = 0.0f;
    bool eyesTracked = false;    // face is large enough to read the eyes
    float irisOffset = 0.0f;     // horizontal iris position relative to the eye landmark, in half eye widths
    float eyeOpenness = 0.0f;    // iris contrast against the surrounding skin, 0 when no iris is visible
    cv::Point2f direction;       // smoothed head plus eye direction in degrees (x right, y up)
    GazeZone zone = GazeZone::Camera;
};

// Blink counting and attention over time for one person.
struct EyeActivity {
    int blinks = 0;
    bool closed = false;
    bool attentive = true;

    void update(const Gaze& gaze, double now, const Config& config);

private:
    float openBaseline_ = 0.0f;
    int closedFrames_ = 0;
    double lastOnCamera_ = -1.0;
};

// Head pose from the five detector landmarks plus iris position from the eye regions.
// This is a coarse estimate meant for zones (camera, left, right, up, down), not a cursor.
class GazeEstimator {
public:
    explicit GazeEstimator(const Config& config) : config_(config) {}
    // `previous` is the same person's last estimate, used to steady the direction.
    Gaze estimate(const cv::Mat& gray, const Face& face, const Gaze& previous) const;

private:
    const Config& config_;
};

} // namespace scanner
