#include "Gaze.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/opencv.hpp>

namespace scanner {

namespace {

constexpr float kRadToDeg = 180.0f / static_cast<float>(CV_PI);

// Generic adult face in millimetres, camera convention (x right, y down, z away from the camera).
// Order matches the Landmark enum.
const std::vector<cv::Point3f> kFaceModel = {
    {-31.0f, -35.0f, 28.0f}, {31.0f, -35.0f, 28.0f}, {0.0f, 0.0f, 0.0f},
    {-24.0f, 33.0f, 24.0f},  {24.0f, 33.0f, 24.0f},
};

// Eye region relative to the distance between the eyes.
constexpr float kEyeWidth = 0.46f;
constexpr int kEyePatchWidth = 48;
constexpr int kEyePatchHeight = 32;
constexpr int kIrisSize = 13;               // iris diameter inside the patch, in pixels
constexpr int kIrisSearchX = 12;            // how far from the eye landmark the iris may sit
constexpr int kIrisSearchY = 8;
constexpr double kMinEyeContrast = 18.0;
constexpr float kMinEyeDistance = 28.0f;    // below this the landmarks are too coarse for head pose
constexpr float kMinEyeDistanceForIris = 50.0f;
constexpr float kMinEyeScore = 0.9f;        // weaker detections are usually partly covered faces

// The generic model reads a level head as tilted down by about this much with YuNet landmarks.
constexpr float kNeutralPitch = 11.0f;

// Eyes count as closed when iris contrast falls below this share of the person's baseline.
constexpr float kClosedRatio = 0.72f;
constexpr float kBaselineRate = 0.05f;
constexpr int kMaxBlinkFrames = 15;         // longer than this is closed or covered eyes, not a blink

// Fills yaw, pitch and roll from the five landmarks.
void headPose(const Face& face, cv::Size frameSize, Gaze& gaze) {
    const cv::Point2f eyeLine = face.landmarks[LeftEye] - face.landmarks[RightEye];
    gaze.roll = std::atan2(eyeLine.y, eyeLine.x) * kRadToDeg;

    // Without calibration, a focal length equal to the frame width is a fair webcam guess.
    const double focal = frameSize.width;
    const cv::Matx33d camera(focal, 0.0, frameSize.width * 0.5, 0.0, focal, frameSize.height * 0.5, 0.0, 0.0, 1.0);
    const std::vector<cv::Point2f> image(face.landmarks.begin(), face.landmarks.end());

    cv::Vec3d rvec, tvec;
    if (!cv::solvePnP(kFaceModel, image, camera, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_SQPNP)) {
        return;
    }
    cv::Matx33d rotation;
    cv::Rodrigues(rvec, rotation);
    // Where the face normal (model -z) points in camera space.
    const cv::Vec3d forward = rotation * cv::Vec3d(0.0, 0.0, -1.0);
    // Measure against the line from the face to the camera rather than the optical axis,
    // so zero means "looking at the camera" anywhere in the frame.
    const double bearingX = std::atan2(tvec[0], tvec[2]);
    const double bearingY = std::atan2(tvec[1], tvec[2]);
    gaze.yaw = static_cast<float>(std::atan2(forward[0], -forward[2]) + bearingX) * kRadToDeg;
    gaze.pitch = static_cast<float>(std::atan2(-forward[1], -forward[2]) - bearingY) * kRadToDeg + kNeutralPitch;
}

struct Eye {
    bool found = false;
    float offset = 0.0f;
    float openness = 0.0f;
};

Eye analyseEye(const cv::Mat& gray, cv::Point2f center, float eyeDistance, float roll) {
    Eye eye;
    // Cut an upright patch around the eye so head roll does not skew the measurement.
    const float scale = kEyePatchWidth / (eyeDistance * kEyeWidth);
    cv::Mat warp = cv::getRotationMatrix2D(center, roll, scale);
    warp.at<double>(0, 2) += kEyePatchWidth * 0.5 - center.x;
    warp.at<double>(1, 2) += kEyePatchHeight * 0.5 - center.y;
    cv::Mat patch;
    cv::warpAffine(gray, patch, warp, cv::Size(kEyePatchWidth, kEyePatchHeight), cv::INTER_LINEAR,
                   cv::BORDER_REPLICATE);
    cv::GaussianBlur(patch, patch, cv::Size(3, 3), 0.0);

    // The iris is the darkest iris-sized disc in the patch. Averaging over that size first
    // keeps thin dark lines (lashes, glasses frames) from winning.
    cv::Mat averaged;
    cv::blur(patch, averaged, cv::Size(kIrisSize, kIrisSize));
    const cv::Rect search(kEyePatchWidth / 2 - kIrisSearchX, kEyePatchHeight / 2 - kIrisSearchY,
                          2 * kIrisSearchX + 1, 2 * kIrisSearchY + 1);
    double irisLevel = 0.0;
    cv::Point iris;
    cv::minMaxLoc(averaged(search), &irisLevel, nullptr, &iris);
    iris += search.tl();
    const double skinLevel = cv::mean(patch)[0];
    if (skinLevel - irisLevel < kMinEyeContrast) {
        return eye;
    }
    eye.offset = (iris.x - kEyePatchWidth * 0.5f) / (kEyePatchWidth * 0.5f);

    // How strongly the iris stands out. This drops sharply when the lid covers it.
    eye.openness = static_cast<float>((skinLevel - irisLevel) / skinLevel);
    eye.found = true;
    return eye;
}

} // namespace

const char* gazeLabel(GazeZone zone) {
    switch (zone) {
        case GazeZone::Left:  return "LEFT";
        case GazeZone::Right: return "RIGHT";
        case GazeZone::Up:    return "UP";
        case GazeZone::Down:  return "DOWN";
        default:              return "CAMERA";
    }
}

void EyeActivity::update(const Gaze& gaze, double now, const Config& config) {
    if (!gaze.valid) {
        return;
    }
    if (gaze.zone == GazeZone::Camera || lastOnCamera_ < 0.0) {
        lastOnCamera_ = now;
    }
    attentive = now - lastOnCamera_ < config.awaySeconds;
    if (!gaze.eyesTracked) {
        return;
    }
    // The baseline is the usual iris contrast for this person. A blink is a short dip below it.
    const bool nowClosed = openBaseline_ > 0.0f && gaze.eyeOpenness < openBaseline_ * kClosedRatio;
    if (nowClosed) {
        ++closedFrames_;
    } else {
        if (closedFrames_ > 0 && closedFrames_ <= kMaxBlinkFrames) {
            ++blinks;
        }
        closedFrames_ = 0;
        openBaseline_ += (gaze.eyeOpenness - openBaseline_) * (openBaseline_ == 0.0f ? 1.0f : kBaselineRate);
    }
    closed = closedFrames_ > 0;
}

Gaze GazeEstimator::estimate(const cv::Mat& gray, const Face& face, const Gaze& previous) const {
    Gaze gaze;
    const float eyeDistance = face.eyeDistance();
    if (eyeDistance < kMinEyeDistance) {
        return gaze;
    }
    headPose(face, gray.size(), gaze);

    gaze.eyesTracked = eyeDistance >= kMinEyeDistanceForIris && face.score >= kMinEyeScore;
    if (gaze.eyesTracked) {
        const Eye right = analyseEye(gray, face.landmarks[RightEye], eyeDistance, gaze.roll);
        const Eye left = analyseEye(gray, face.landmarks[LeftEye], eyeDistance, gaze.roll);
        const int found = static_cast<int>(right.found) + static_cast<int>(left.found);
        if (found > 0) {
            gaze.irisOffset = (right.offset + left.offset) / static_cast<float>(found);
        }
        // An eye with no visible iris counts as closed, so it pulls the average down.
        gaze.eyeOpenness = (right.openness + left.openness) * 0.5f;
    }

    // Eyes refine the horizontal direction. Vertically the iris sits too close to the lids to
    // measure from five landmarks, so up and down come from head pose alone.
    gaze.direction = {gaze.yaw + gaze.irisOffset * config_.irisGain, gaze.pitch};
    if (previous.valid) {
        gaze.direction = previous.direction + (gaze.direction - previous.direction) * config_.gazeSmoothing;
    }
    if (std::abs(gaze.direction.x) > config_.gazeYawLimit) {
        gaze.zone = gaze.direction.x > 0.0f ? GazeZone::Right : GazeZone::Left;
    } else if (std::abs(gaze.direction.y) > config_.gazePitchLimit) {
        gaze.zone = gaze.direction.y > 0.0f ? GazeZone::Up : GazeZone::Down;
    }
    gaze.valid = true;
    return gaze;
}

} // namespace scanner
