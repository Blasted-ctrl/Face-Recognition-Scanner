#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "Config.hpp"
#include "Gallery.hpp"
#include "Gaze.hpp"
#include "Hud.hpp"
#include "Sentry.hpp"
#include "Tracker.hpp"
#include "Vision.hpp"

namespace scanner {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr const char* kWindow = "Face Scanner";
constexpr double kFileFps = 30.0;
constexpr double kPendingRetrySeconds = 0.15;
constexpr double kEnrollSampleSeconds = 0.25;
constexpr size_t kMaxNameLength = 16;
constexpr int kKeyEsc = 27, kKeyEnter = 13, kKeyNewline = 10, kKeyBackspace = 8, kKeyDelete = 127;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Exponentially smoothed duration in milliseconds.
struct StageTimer {
    double ms = 0.0;
    void add(double seconds) { ms += (seconds * 1000.0 - ms) * (ms == 0.0 ? 1.0 : 0.1); }
};

bool isImage(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

bool isCameraIndex(const std::string& source) {
    return !source.empty() && std::all_of(source.begin(), source.end(), [](unsigned char c) { return std::isdigit(c); });
}

bool isNameChar(int c) {
    return std::isalnum(c) || c == ' ' || c == '-';
}

bool isValidName(const std::string& name) {
    return !name.empty() && name.size() <= kMaxNameLength &&
           std::all_of(name.begin(), name.end(), [](unsigned char c) { return isNameChar(c); });
}

std::string modelPath(const Config& config, const char* file) {
    return (fs::path(config.modelDir) / file).string();
}

const Face* largest(const std::vector<Face>& faces) {
    const auto it = std::max_element(faces.begin(), faces.end(), [](const Face& a, const Face& b) {
        return a.box.area() < b.box.area();
    });
    return it == faces.end() ? nullptr : &*it;
}

// Name entry and sample capture for a new person.
struct Enrollment {
    int track = -1;
    bool typing = false;
    std::string name;
    std::vector<cv::Mat> samples;
    double lastSample = -1.0;

    bool active() const { return track >= 0; }
    void reset() { *this = Enrollment(); }
};

} // namespace

class App {
public:
    explicit App(Config config)
        : config_(std::move(config)),
          detector_(modelPath(config_, "face_detection_yunet_2023mar.onnx"), config_.detectScore, config_.detectWidth),
          embedder_(modelPath(config_, "face_recognition_sface_2021dec.onnx")),
          expression_(modelPath(config_, "facial_expression_recognition_mobilefacenet_2022july.onnx")),
          gaze_(config_),
          tracker_(config_),
          gallery_(config_),
          events_(config_),
          hud_(config_) {}

    int run(int frameLimit);
    int enrollFromImages(const std::string& name, const std::vector<std::string>& images);

private:
    bool open();
    bool read(cv::Mat& frame);
    void analyse(const cv::Mat& frame, double now);
    void observe(Track& track, const cv::Mat& frame, const cv::Mat& gray, double now);
    void recognise(Track& track, const cv::Mat& frame, double now);
    void readExpression(Track& track, const cv::Mat& frame, double now);
    bool captureEnrollment(const cv::Mat& frame, double now);
    void finishEnrollment(double now);
    bool handleKey(int key);
    void show(cv::Mat& frame, double now, double fps);

    Config config_;
    FaceDetector detector_;
    FaceEmbedder embedder_;
    ExpressionClassifier expression_;
    GazeEstimator gaze_;
    Tracker tracker_;
    Gallery gallery_;
    EventLog events_;
    Hud hud_;

    cv::VideoCapture capture_;
    cv::VideoWriter writer_;
    cv::Mat still_, gray_;
    bool live_ = false;
    Enrollment enrollment_;
    StageTimer detectTime_, analyseTime_;
};

bool App::open() {
    if (isImage(config_.source)) {
        still_ = cv::imread(config_.source);
        return !still_.empty();
    }
    live_ = isCameraIndex(config_.source);
    return live_ ? capture_.open(std::stoi(config_.source)) : capture_.open(config_.source);
}

bool App::read(cv::Mat& frame) {
    if (!still_.empty()) {
        still_.copyTo(frame);
        return true;
    }
    return capture_.read(frame) && !frame.empty();
}

int App::run(int frameLimit) {
    if (!open()) {
        std::cerr << "Could not open source: " << config_.source << "\n";
        return EXIT_FAILURE;
    }
    if (config_.showWindow) {
        cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
    }

    const Clock::time_point started = Clock::now();
    Clock::time_point lastFrame = started;
    double fps = 0.0;
    double now = 0.0;
    cv::Mat frame;
    for (int index = 0; frameLimit <= 0 || index < frameLimit; ++index) {
        if (!read(frame)) {
            break;
        }
        // Files play back on a fixed clock so recordings look the same on any machine.
        now = live_ ? secondsSince(started) : index / kFileFps;

        Clock::time_point mark = Clock::now();
        const std::vector<Face> faces = detector_.detect(frame);
        detectTime_.add(secondsSince(mark));

        mark = Clock::now();
        tracker_.update(faces, now);
        analyse(frame, now);
        for (const Track& track : tracker_.takeFinished()) {
            events_.departed(track, now);
        }
        analyseTime_.add(secondsSince(mark));

        const double frameSeconds = secondsSince(lastFrame);
        lastFrame = Clock::now();
        if (frameSeconds > 0.0) {
            fps += (1.0 / frameSeconds - fps) * (fps == 0.0 ? 1.0 : 0.1);
        }
        show(frame, now, fps);

        if (config_.showWindow && !handleKey(cv::waitKey(1))) {
            break;
        }
    }
    for (const Track& track : tracker_.tracks()) {
        events_.departed(track, now);
    }
    return EXIT_SUCCESS;
}

void App::analyse(const cv::Mat& frame, double now) {
    cv::cvtColor(frame, gray_, cv::COLOR_BGR2GRAY);

    // The neural nets are the expensive part, so each one runs on a single face per frame:
    // whichever has waited longest. Geometry (gaze, blinks) is cheap and runs for everyone.
    Track* recogniseNext = nullptr;
    Track* expressionNext = nullptr;
    for (Track& track : tracker_.tracks()) {
        if (!track.visible()) {
            continue;
        }
        observe(track, frame, gray_, now);
        if (track.face.box.width < config_.minFaceSize || track.face.score < config_.recogniseScore ||
            track.id == enrollment_.track) {
            continue;
        }
        const double wait = track.identity.settled() ? config_.recheckSeconds : kPendingRetrySeconds;
        if (now - track.identity.lastCheck >= wait &&
            (recogniseNext == nullptr || track.identity.lastCheck < recogniseNext->identity.lastCheck)) {
            recogniseNext = &track;
        }
        if (config_.expressions && now - track.expression.lastUpdate >= config_.expressionSeconds &&
            (expressionNext == nullptr || track.expression.lastUpdate < expressionNext->expression.lastUpdate)) {
            expressionNext = &track;
        }
    }
    const bool embedderBusy = enrollment_.active() && captureEnrollment(frame, now);
    if (!embedderBusy && recogniseNext != nullptr) {
        recognise(*recogniseNext, frame, now);
    }
    if (expressionNext != nullptr) {
        readExpression(*expressionNext, frame, now);
    }
}

void App::observe(Track& track, const cv::Mat& frame, const cv::Mat& gray, double now) {
    track.gaze = gaze_.estimate(gray, track.face, track.gaze);
    track.eyes.update(track.gaze, now, config_);

    // Keep the best looking view of this person for the event log.
    const float frontal = 1.0f - std::min(std::abs(track.gaze.yaw) / 60.0f, 0.8f);
    const float quality = track.face.score * track.face.box.area() * frontal;
    if (quality > track.bestQuality * 1.15f) {
        const cv::Rect2f padded(track.face.box.x - track.face.box.width * 0.3f,
                                track.face.box.y - track.face.box.height * 0.3f, track.face.box.width * 1.6f,
                                track.face.box.height * 1.6f);
        const cv::Rect area = cv::Rect(padded) & cv::Rect(0, 0, frame.cols, frame.rows);
        if (area.area() > 0) {
            track.bestCrop = frame(area).clone();
            track.bestQuality = quality;
        }
    }
}

void App::recognise(Track& track, const cv::Mat& frame, double now) {
    track.identity.lastCheck = now;
    const cv::Mat aligned = alignFace(frame, track.face);
    if (aligned.empty()) {
        return;
    }
    const cv::Mat embedding = embedder_.embed(aligned);
    Match match = gallery_.identify(embedding);
    if (!track.identity.vote(match, config_.votesToConfirm)) {
        return;
    }
    if (match.name.empty()) {
        // Nobody we know, twice in a row. Remember the face for the rest of the session.
        match = {gallery_.addVisitor(embedding), 0.0f, false};
    }
    track.identity.assign(match);
    events_.arrived(track, now);
}

void App::readExpression(Track& track, const cv::Mat& frame, double now) {
    track.expression.lastUpdate = now;
    const cv::Mat aligned = alignFace(frame, track.face);
    if (!aligned.empty()) {
        track.expression.blend(expression_.classify(aligned), config_.expressionSmoothing);
    }
}

// Takes one enrollment sample when it is time. Returns true if the embedder ran this frame.
bool App::captureEnrollment(const cv::Mat& frame, double now) {
    const auto& tracks = tracker_.tracks();
    const auto it = std::find_if(tracks.begin(), tracks.end(),
                                 [this](const Track& track) { return track.id == enrollment_.track; });
    if (it == tracks.end()) {
        enrollment_.reset();    // the person walked away
        return false;
    }
    if (enrollment_.typing || !it->visible() || now - enrollment_.lastSample < kEnrollSampleSeconds) {
        return false;
    }
    const cv::Mat aligned = alignFace(frame, it->face);
    if (aligned.empty()) {
        return false;
    }
    enrollment_.samples.push_back(embedder_.embed(aligned));
    enrollment_.lastSample = now;
    if (static_cast<int>(enrollment_.samples.size()) >= config_.enrollSamples) {
        finishEnrollment(now);
    }
    return true;
}

void App::finishEnrollment(double now) {
    gallery_.enroll(enrollment_.name, enrollment_.samples);
    if (!gallery_.save()) {
        std::cerr << "Could not save the gallery to " << config_.dataDir << "\n";
    }
    for (Track& track : tracker_.tracks()) {
        if (track.id == enrollment_.track) {
            track.identity.assign({enrollment_.name, 1.0f, true});
            track.identity.lastCheck = now;
            events_.arrived(track, now);
        }
    }
    enrollment_.reset();
}

// Returns false when the app should quit.
bool App::handleKey(int key) {
    if (key < 0) {
        return true;
    }
    key &= 0xFF;
    if (enrollment_.active() && enrollment_.typing) {
        if (key == kKeyEsc) {
            enrollment_.reset();
        } else if ((key == kKeyEnter || key == kKeyNewline) && !enrollment_.name.empty()) {
            enrollment_.typing = false;
        } else if ((key == kKeyBackspace || key == kKeyDelete) && !enrollment_.name.empty()) {
            enrollment_.name.pop_back();
        } else if (isNameChar(key) && enrollment_.name.size() < kMaxNameLength) {
            enrollment_.name.push_back(static_cast<char>(std::toupper(key)));
        }
        return true;
    }
    switch (key) {
        case kKeyEsc:
        case 'q':
            return false;
        case 'b':
            config_.privacyBlur = !config_.privacyBlur;
            break;
        case 'm':
            config_.expressions = !config_.expressions;
            break;
        case 'e': {
            // Enroll whoever is closest to the camera.
            const Track* target = nullptr;
            for (const Track& track : tracker_.tracks()) {
                if (track.visible() && (target == nullptr || track.face.box.area() > target->face.box.area())) {
                    target = &track;
                }
            }
            if (target != nullptr) {
                enrollment_.reset();
                enrollment_.track = target->id;
                enrollment_.typing = true;
            }
            break;
        }
        default:
            break;
    }
    return true;
}

void App::show(cv::Mat& frame, double now, double fps) {
    HudFrame info;
    info.now = now;
    info.fps = fps;
    info.detectMs = detectTime_.ms;
    info.analyseMs = analyseTime_.ms;
    info.enrolled = gallery_.size();
    info.events = &events_.recent();
    info.enrollTrack = enrollment_.track;
    info.enrollTyping = enrollment_.typing;
    info.enrollName = enrollment_.name;
    info.enrollProgress = static_cast<float>(enrollment_.samples.size()) / config_.enrollSamples;
    hud_.render(frame, tracker_.tracks(), info);

    if (!config_.recordPath.empty()) {
        if (!writer_.isOpened()) {
            writer_.open(config_.recordPath, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), kFileFps, frame.size());
        }
        writer_.write(frame);
    }
    if (config_.showWindow) {
        cv::imshow(kWindow, frame);
    }
}

int App::enrollFromImages(const std::string& name, const std::vector<std::string>& images) {
    if (!isValidName(name)) {
        std::cerr << "Names may use letters, digits, spaces and dashes, up to " << kMaxNameLength << " characters\n";
        return EXIT_FAILURE;
    }
    std::vector<cv::Mat> samples;
    for (const std::string& path : images) {
        const cv::Mat image = cv::imread(path);
        const std::vector<Face> faces = image.empty() ? std::vector<Face>() : detector_.detect(image);
        const Face* face = largest(faces);
        if (face == nullptr) {
            std::cerr << "No face found in " << path << "\n";
            continue;
        }
        const cv::Mat aligned = alignFace(image, *face);
        if (!aligned.empty()) {
            samples.push_back(embedder_.embed(aligned));
        }
    }
    if (samples.empty()) {
        return EXIT_FAILURE;
    }
    gallery_.enroll(name, samples);
    if (!gallery_.save()) {
        std::cerr << "Could not save the gallery to " << config_.dataDir << "\n";
        return EXIT_FAILURE;
    }
    std::cout << "Enrolled " << name << " from " << samples.size() << " image(s)\n";
    return EXIT_SUCCESS;
}

} // namespace scanner

namespace {

void printUsage() {
    std::cout << "Usage: face_scanner [options]\n"
                 "  --source <n|file>     camera index, video file or image (default 0)\n"
                 "  --models <dir>        folder with the ONNX models (default models)\n"
                 "  --data <dir>          gallery, event log and snapshots (default data)\n"
                 "  --enroll <name> <images...>   add a person from photos, then exit\n"
                 "  --threshold <value>   cosine similarity needed for a match (default 0.363)\n"
                 "  --record <file.avi>   save the rendered output\n"
                 "  --frames <n>          stop after n frames\n"
                 "  --blur                blur faces that are not enrolled\n"
                 "  --no-expression       turn the expression readout off\n"
                 "  --no-window           run without a window (use with --record)\n";
}

} // namespace

int main(int argc, char** argv) {
    scanner::Config config;
    int frameLimit = 0;
    std::string enrollName;
    std::vector<std::string> enrollImages;

    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& arg = args[i];
            const auto value = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : std::string(); };
            if (arg == "--source") {
                config.source = value();
            } else if (arg == "--models") {
                config.modelDir = value();
            } else if (arg == "--data") {
                config.dataDir = value();
            } else if (arg == "--record") {
                config.recordPath = value();
            } else if (arg == "--threshold") {
                config.matchThreshold = std::stof(value());
            } else if (arg == "--frames") {
                frameLimit = std::stoi(value());
            } else if (arg == "--blur") {
                config.privacyBlur = true;
            } else if (arg == "--no-expression") {
                config.expressions = false;
            } else if (arg == "--no-window") {
                config.showWindow = false;
            } else if (arg == "--enroll") {
                enrollName = value();
                while (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
                    enrollImages.push_back(args[++i]);
                }
            } else {
                printUsage();
                return arg == "--help" ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }

        scanner::App app(config);
        return enrollName.empty() ? app.run(frameLimit) : app.enrollFromImages(enrollName, enrollImages);
    } catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << "\nCheck that the models are in '" << config.modelDir << "'.\n";
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        printUsage();
        return EXIT_FAILURE;
    }
}
