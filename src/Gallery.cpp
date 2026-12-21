#include "Gallery.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace scanner {

namespace {
constexpr size_t kMaxVisitors = 200;
}

Gallery::Gallery(const Config& config)
    : config_(config), path_((std::filesystem::path(config.dataDir) / "gallery.yml").string()) {
    load();
}

float Gallery::bestScore(const Person& person, const cv::Mat& embedding) {
    const cv::Mat scores = person.embeddings * embedding.t();
    double best = 0.0;
    cv::minMaxLoc(scores, nullptr, &best);
    return static_cast<float>(best);
}

Match Gallery::identify(const cv::Mat& embedding) const {
    Match best;
    float runnerUp = -1.0f;
    best.similarity = -1.0f;
    for (const Person& person : people_) {
        const float score = bestScore(person, embedding);
        if (score > best.similarity) {
            runnerUp = best.similarity;
            best = {person.name, score, true};
        } else {
            runnerUp = std::max(runnerUp, score);
        }
    }
    // An enrolled match has to clear the threshold and stand apart from the next closest person.
    if (best.similarity >= config_.matchThreshold && best.similarity - runnerUp >= config_.matchMargin) {
        return best;
    }

    Match visitor;
    for (const Person& person : visitors_) {
        const float score = bestScore(person, embedding);
        if (score >= config_.matchThreshold && score > visitor.similarity) {
            visitor = {person.name, score, false};
        }
    }
    return visitor;
}

void Gallery::enroll(const std::string& name, const std::vector<cv::Mat>& embeddings) {
    if (embeddings.empty()) {
        return;
    }
    cv::Mat stacked;
    cv::vconcat(embeddings, stacked);
    const auto existing = std::find_if(people_.begin(), people_.end(),
                                       [&name](const Person& person) { return person.name == name; });
    if (existing != people_.end()) {
        existing->embeddings.push_back(stacked);
    } else {
        people_.push_back({name, stacked});
    }
}

std::string Gallery::addVisitor(const cv::Mat& embedding) {
    char name[32];
    std::snprintf(name, sizeof(name), "VISITOR %02d", ++visitorCount_);
    if (visitors_.size() >= kMaxVisitors) {
        visitors_.erase(visitors_.begin());     // forget the oldest so a long session stays bounded
    }
    visitors_.push_back({name, embedding.clone()});
    return name;
}

bool Gallery::save() const {
    std::filesystem::create_directories(std::filesystem::path(path_).parent_path());
    cv::FileStorage file(path_, cv::FileStorage::WRITE);
    if (!file.isOpened()) {
        return false;
    }
    file << "people" << "[";
    for (const Person& person : people_) {
        file << "{" << "name" << person.name << "embeddings" << person.embeddings << "}";
    }
    file << "]";
    return true;
}

void Gallery::load() {
    if (!std::filesystem::exists(path_)) {
        return;
    }
    const cv::FileStorage file(path_, cv::FileStorage::READ);
    if (!file.isOpened()) {
        return;
    }
    for (const cv::FileNode& node : file["people"]) {
        Person person;
        node["name"] >> person.name;
        node["embeddings"] >> person.embeddings;
        if (!person.name.empty() && !person.embeddings.empty()) {
            people_.push_back(person);
        }
    }
}

} // namespace scanner
