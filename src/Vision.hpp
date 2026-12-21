#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>

namespace scanner {

// Landmark order produced by YuNet. Left and right are the subject's own.
enum Landmark { RightEye, LeftEye, NoseTip, MouthRight, MouthLeft, LandmarkCount };

struct Face {
    cv::Rect2f box;
    std::array<cv::Point2f, LandmarkCount> landmarks{};
    float score = 0.0f;

    cv::Point2f center() const { return {box.x + box.width * 0.5f, box.y + box.height * 0.5f}; }
    float eyeDistance() const;
};

// YuNet face detector. Frames are downscaled before inference and results mapped back.
class FaceDetector {
public:
    FaceDetector(const std::string& modelPath, float scoreThreshold, int maxWidth);
    std::vector<Face> detect(const cv::Mat& frame);

private:
    cv::Ptr<cv::FaceDetectorYN> net_;
    int maxWidth_;
    cv::Size inputSize_;
    cv::Mat scaled_;
    cv::Mat raw_;
};

// Warps a face to the 112x112 template that both SFace and the expression model expect.
cv::Mat alignFace(const cv::Mat& frame, const Face& face);

// SFace identity embeddings. Returned vectors are L2 normalised, so similarity is a dot product.
class FaceEmbedder {
public:
    explicit FaceEmbedder(const std::string& modelPath);
    cv::Mat embed(const cv::Mat& alignedFace);

private:
    cv::Ptr<cv::FaceRecognizerSF> net_;
};

float similarity(const cv::Mat& a, const cv::Mat& b);

// Seven class facial expression model from OpenCV Zoo.
class ExpressionClassifier {
public:
    static constexpr int kClasses = 7;
    using Scores = std::array<float, kClasses>;

    explicit ExpressionClassifier(const std::string& modelPath);
    Scores classify(const cv::Mat& alignedFace);

    static const char* label(int index);

private:
    cv::dnn::Net net_;
};

} // namespace scanner
