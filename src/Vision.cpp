#include "Vision.hpp"

#include <cmath>

#include <opencv2/opencv.hpp>

namespace scanner {

namespace {

constexpr int kAlignedSize = 112;

// ArcFace reference positions for the five landmarks inside a 112x112 crop.
const std::array<cv::Point2f, LandmarkCount> kTemplate = {{
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
}};

} // namespace

float Face::eyeDistance() const {
    const cv::Point2f d = landmarks[LeftEye] - landmarks[RightEye];
    return std::hypot(d.x, d.y);
}

FaceDetector::FaceDetector(const std::string& modelPath, float scoreThreshold, int maxWidth)
    : net_(cv::FaceDetectorYN::create(modelPath, "", cv::Size(320, 320), scoreThreshold, 0.3f, 200)),
      maxWidth_(maxWidth) {}

std::vector<Face> FaceDetector::detect(const cv::Mat& frame) {
    const float scale = frame.cols > maxWidth_ ? static_cast<float>(maxWidth_) / frame.cols : 1.0f;
    if (scale < 1.0f) {
        cv::resize(frame, scaled_, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
        scaled_ = frame;
    }
    if (scaled_.size() != inputSize_) {
        inputSize_ = scaled_.size();
        net_->setInputSize(inputSize_);
    }
    net_->detect(scaled_, raw_);

    std::vector<Face> faces;
    faces.reserve(raw_.rows);
    const float back = 1.0f / scale;
    for (int i = 0; i < raw_.rows; ++i) {
        const float* row = raw_.ptr<float>(i);
        Face face;
        face.box = cv::Rect2f(row[0] * back, row[1] * back, row[2] * back, row[3] * back);
        for (int k = 0; k < LandmarkCount; ++k) {
            face.landmarks[k] = {row[4 + 2 * k] * back, row[5 + 2 * k] * back};
        }
        face.score = row[14];
        faces.push_back(face);
    }
    return faces;
}

cv::Mat alignFace(const cv::Mat& frame, const Face& face) {
    const std::vector<cv::Point2f> from(face.landmarks.begin(), face.landmarks.end());
    const std::vector<cv::Point2f> to(kTemplate.begin(), kTemplate.end());
    const cv::Mat warp = cv::estimateAffinePartial2D(from, to, cv::noArray(), cv::LMEDS);
    cv::Mat aligned;
    if (warp.empty()) {
        return aligned;
    }
    cv::warpAffine(frame, aligned, warp, cv::Size(kAlignedSize, kAlignedSize));
    return aligned;
}

FaceEmbedder::FaceEmbedder(const std::string& modelPath)
    : net_(cv::FaceRecognizerSF::create(modelPath, "")) {}

cv::Mat FaceEmbedder::embed(const cv::Mat& alignedFace) {
    cv::Mat feature;
    net_->feature(alignedFace, feature);
    cv::Mat embedding;
    cv::normalize(feature.reshape(1, 1), embedding, 1.0, 0.0, cv::NORM_L2, CV_32F);
    return embedding;
}

float similarity(const cv::Mat& a, const cv::Mat& b) {
    return static_cast<float>(a.dot(b));
}

ExpressionClassifier::ExpressionClassifier(const std::string& modelPath)
    : net_(cv::dnn::readNet(modelPath)) {}

ExpressionClassifier::Scores ExpressionClassifier::classify(const cv::Mat& alignedFace) {
    // The model takes RGB scaled to [-1, 1].
    const cv::Mat blob = cv::dnn::blobFromImage(alignedFace, 1.0 / 127.5, cv::Size(kAlignedSize, kAlignedSize),
                                                cv::Scalar(127.5, 127.5, 127.5), true, false);
    net_.setInput(blob);
    const cv::Mat logits = net_.forward().reshape(1, 1);

    Scores scores{};
    double maxLogit = 0.0;
    cv::minMaxLoc(logits, nullptr, &maxLogit);
    float sum = 0.0f;
    for (int i = 0; i < kClasses; ++i) {
        scores[i] = std::exp(logits.at<float>(i) - static_cast<float>(maxLogit));
        sum += scores[i];
    }
    for (float& s : scores) {
        s /= sum;
    }
    return scores;
}

const char* ExpressionClassifier::label(int index) {
    static const char* const kLabels[kClasses] = {"ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD", "SURPRISE"};
    return index >= 0 && index < kClasses ? kLabels[index] : "";
}

} // namespace scanner
