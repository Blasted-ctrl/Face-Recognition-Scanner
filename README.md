# Face Recognition Scanner

One of my first projects, rebuilt. It started as a Haar cascade that drew a box around a face. Now it is a small on-device face scanner in C++ and OpenCV that knows who is in front of the camera, follows several people at once, reads where they are looking, and keeps a log of who came by.

![HUD going from face found to scanning to recognised](docs/hud.gif)

## What it is

Think of a doorbell camera or a desk camera that runs entirely on your own machine. A face shows up, the scanner locks onto it, checks it against the people you enrolled, and either greets them by name or files them as a visitor. Nothing leaves the computer.

```
Camera -> Detect faces -> Track each person -> Recognise -> Gaze + expression
       -> HUD overlay -> Visit log (CSV + snapshot)
```

## What it does

- **Finds faces** with YuNet, a small neural detector that replaced the old Haar cascade
- **Recognises people** with SFace embeddings. Enroll yourself once and it knows you next time
- **Tracks several people at once**, each with a stable id, so labels do not jump between faces
- **Remembers strangers for the session** as `VISITOR 01`, `VISITOR 02`, so the same unknown person keeps the same label when they come back
- **Reads gaze**: head pose from the face landmarks plus iris position, turned into zones (camera, left, right, up, down), with a "looking away" flag and a blink counter
- **Reads expression** with a seven class model (optional, press `M`)
- **Logs every visit** to `data/events.csv` with the name, how long they stayed, and a snapshot of their best frame
- **Privacy blur** for anyone who is not enrolled (press `B`)
- **Animated HUD** where every animation maps to a real state of the pipeline

![Two people tracked at once, one enrolled and one visitor](docs/two_people.png)

## The HUD

Each face runs its own small state machine, and the animation is how you see it.

| State | What you see | What is happening |
|---|---|---|
| Acquire | Brackets fly in around the face | A new track was created |
| Scan | Sweep line, spinning arcs, landmarks appear one by one | Embeddings are being compared against the gallery |
| Locked | Ring closes, brackets snap in, name types out | Enough results in a row agreed |
| Lost | Brackets expand and fade | The person left the frame |

Green means enrolled, amber means visitor, blue means still working on it. Nothing else gets a color.

![Scanning state](docs/scanning.png)

The images above are the real HUD code drawn over a placeholder silhouette so there are no real faces in this repo. Run it with `--record demo.avi` to capture your own.

## How it works

```mermaid
flowchart LR
    A[Frame] --> B[FaceDetector<br/>YuNet]
    B --> C[Tracker<br/>stable ids]
    C --> D[GazeEstimator<br/>every face, every frame]
    C --> E[FaceEmbedder<br/>one face per frame]
    C --> F[ExpressionClassifier<br/>one face per frame]
    E --> G[Gallery<br/>enrolled + visitors]
    G --> H[Identity vote]
    D --> I[Hud]
    F --> I
    H --> I
    H --> J[EventLog<br/>CSV + snapshots]
```

The part I care about most is the scheduling. Detection and gaze are cheap, so they run on every face every frame. The two neural nets that are not cheap (identity and expression) run on one face per frame, whichever has waited longest. A new face gets checked right away, and a face that is already identified only gets re-checked every two seconds. That keeps the frame rate steady when more people walk in.

A name is only shown after two results in a row agree, and the best match has to beat the runner-up by a margin. Once someone is identified, one bad angle does not take the label away.

## Stack

- C++17 and CMake
- OpenCV 4.8 or newer (built and tested on 4.12), using the DNN module for all three models
- YuNet for detection, SFace for recognition, MobileFaceNet for expression, all from [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
- `solvePnP` for head pose
- No other dependencies

## Running it

```bash
git clone https://github.com/Blasted-ctrl/Face-Recognition-Scanner.git
cd Face-Recognition-Scanner
cmake -B build
cmake --build build --config Release
./build/face_scanner
```

CMake downloads the three models into `models/` the first time you configure (about 44 MB). On Windows with Visual Studio the exe lands in `build/Release/`, so run it from the repo root as `build\Release\face_scanner.exe`.

### Keys

| Key | Action |
|---|---|
| `E` | Enroll the closest face. Type a name, press Enter, then look at the camera while it takes 8 samples |
| `B` | Toggle privacy blur for people who are not enrolled |
| `M` | Toggle the expression readout |
| `Esc` | Quit |

### Options

```
--source <n|file>            camera index, video file or image (default 0)
--enroll <name> <images...>  add a person from photos, then exit
--threshold <value>          cosine similarity needed for a match (default 0.363)
--record <file.avi>          save the rendered output
--blur                       start with privacy blur on
--no-expression              start with the expression readout off
--no-window                  run without a window (use with --record)
--frames <n>                 stop after n frames
--models <dir>  --data <dir> where models and data live
```

## Where things are

```
src/
  main.cpp      app loop, scheduling, enrollment, command line
  Vision        detector, embedder, expression model
  Tracker       tracks, identity voting
  Gallery       enrolled people and session visitors
  Gaze          head pose, iris, blinks, attention
  Hud           all drawing and animation
  Sentry        visit log and snapshots
  Config.hpp    every threshold and timing in one struct
```

Each module only knows about the ones below it. If you want to change how something looks, it is in `Hud.cpp`. If you want to change a threshold, it is in `Config.hpp`.

## Limits

Being straight about what this is and is not:

- **It can be fooled by a photo.** There is no liveness check yet, so do not use it to unlock anything.
- **Gaze is coarse.** It works from five landmarks and the iris, which is enough for zones but not for a cursor. Up and down come from head pose only. It needs a face at least about 50 px between the eyes, and sunglasses defeat it.
- **Expression is a rough guess.** The model does well on its own benchmark and much worse on other data. It reads the shape of a face, not how someone feels, so treat it as a visualization.
- **The match threshold is OpenCV's default.** It should be tuned for your own camera and lighting.
- **Visitors are forgotten when the app closes.** Only people you enroll are saved, in `data/gallery.yml`, as embeddings and not photos.

## Next

- Liveness check (blink or head turn challenge) so a photo cannot pass
- Notifications when a visitor shows up
- Run it on a Raspberry Pi as a standalone door camera

## Credits

Models come from OpenCV Zoo: YuNet (MIT), SFace (Apache 2.0) and the MobileFaceNet expression model (Apache 2.0).
