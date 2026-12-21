#pragma once

#include <string>

namespace scanner {

// Every tunable in one place. Command line flags override a few of these (see main.cpp).
struct Config {
    std::string source = "0";        // camera index, video file or image file
    std::string modelDir = "models";
    std::string dataDir = "data";    // gallery, event log and snapshots live here
    std::string recordPath;          // write the rendered output to this .avi when set
    bool showWindow = true;
    bool privacyBlur = false;        // blur faces that are not enrolled
    bool expressions = true;

    // Detection
    int detectWidth = 640;           // frames are downscaled to this width before detection
    float detectScore = 0.7f;

    // Recognition
    float matchThreshold = 0.363f;   // SFace cosine threshold from OpenCV, calibrate per camera
    float matchMargin = 0.05f;       // best match must beat the runner-up by this much
    int votesToConfirm = 2;          // consecutive agreeing results before a label is shown
    double recheckSeconds = 2.0;     // how often a settled track is verified again
    float minFaceSize = 48.0f;       // faces smaller than this are tracked but not recognised
    float recogniseScore = 0.85f;    // detections weaker than this (occluded, turned away) are not recognised
    int enrollSamples = 8;

    // Tracking
    float matchIou = 0.2f;
    int maxMissedFrames = 12;

    // Expression
    double expressionSeconds = 0.25;
    float expressionSmoothing = 0.35f;

    // Gaze
    float gazeYawLimit = 16.0f;      // degrees away from the camera before it counts as looking away
    float gazePitchLimit = 18.0f;
    float irisGain = 30.0f;          // degrees of eye rotation per unit of iris offset
    float gazeSmoothing = 0.25f;     // share of each new reading blended into the direction
    double awaySeconds = 2.0;        // looking away for this long marks the person inattentive
};

} // namespace scanner
