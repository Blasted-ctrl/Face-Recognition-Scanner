#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Config.hpp"

namespace scanner {

struct Match {
    std::string name;       // empty when nobody is close enough
    float similarity = 0.0f;
    bool known = false;     // true for an enrolled person, false for a session visitor
};

// Enrolled people (saved to disk) plus anonymous visitors seen this session (memory only).
class Gallery {
public:
    explicit Gallery(const Config& config);

    Match identify(const cv::Mat& embedding) const;
    void enroll(const std::string& name, const std::vector<cv::Mat>& embeddings);
    std::string addVisitor(const cv::Mat& embedding);

    bool save() const;
    size_t size() const { return people_.size(); }

private:
    struct Person {
        std::string name;
        cv::Mat embeddings; // one row per sample
    };

    static float bestScore(const Person& person, const cv::Mat& embedding);
    void load();

    const Config& config_;
    std::string path_;
    std::vector<Person> people_;
    std::vector<Person> visitors_;
    int visitorCount_ = 0;
};

} // namespace scanner
