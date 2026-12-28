# automobile-MOT

A radar only multi-object tracker for self-driving cars, written in C++20. It takes raw radar points and works out what's moving around the car, where it's going, and which object is which from one moment to the next.

![Tracks following cars ahead and oncoming traffic, seen from above](docs/demo.gif)

The white box is our car. Colored dots are tracks, each with an id, a trail, and an arrow to where it should be in one second. They go hollow when the tracker is predicting without a new match. Grey dots are radar points that aren't moving, and white dots are ones that seem to be. Many of the white ones are noise, and sorting those out is most of the job.

In this recording, track 6 (the car ahead) keeps the same id for 97 seconds.

## More scenes

| Stopped at a busy junction | Taking a sharp turn |
|---|---|
| ![Traffic crossing in both directions](docs/crossing.gif) | ![Tracks staying steady while the car turns](docs/turn.gif) |

| Trucks passing in front | People on foot | Cyclists |
|---|---|---|
| ![Trucks and cars crossing close to the car](docs/trucks.gif) | ![Groups of pedestrians](docs/pedestrians.gif) | ![Two cyclists going around a corner](docs/cyclists.gif) |

## How it works

Recordings are replayed like live sensors, one message at a time, so no stage can see the future.

1. **Build frames.** Group scans from four unsynchronized radars into 75 ms frames.
2. **Remove the car's own motion.** Place every point in a fixed world frame, and correct its Doppler speed for how the car was moving.
3. **Drop what isn't moving.** Anything under 0.3 m/s goes (threshold is configurable).
4. **Cluster.** Group nearby points into objects with DBSCAN.
5. **Track.** Match clusters to tracks with the Hungarian algorithm, then update each track with a Kalman filter that uses both position and Doppler speed.

The Kalman filter, Hungarian matching and DBSCAN are all written from scratch, with Eigen for the matrix math.

## Results

Scored on the 26 [RadarScenes](https://radar-scenes.com) validation sequences, which I didn't use to tune the tracker:

|                        | First version | Current   |
|------------------------|---------------|-----------|
| MOTA                   | 0.300         | **0.497** |
| False tracks per frame | 1.36          | **0.43**  |
| Id switches            | 1,798         | **858**   |
| Recall                 | **68.1%**     | 61.9%     |

MOTA is an overall score that counts missed objects, false tracks and id switches, where 1 is perfect. On the 129 training sequences it went from 0.195 to 0.453.

Most of the gain came from finding out that noise was being confirmed as real objects too easily. Making confirmation stricter fixed that, at the cost of some recall. Using Doppler in the Kalman filter then cut false tracks by another 24% on the training set.

Each 75 ms frame takes about 0.1 ms to process on a laptop CPU, including reading the data from disk. That's roughly 700x faster than real time.

**What it's not good at yet:** pedestrians (44% recall in training, against 67% for cars), and long vehicles like buses, which can split into several clusters.

**Next:** continue to identify weaknesses and optimize using the training data set. Particularly looking at improving recall for pedestrians and long vehicles.

The reasons behind the main choices are in [docs/conventions.md](docs/conventions.md#design-decisions).

## Build

You need a C++20 compiler (GCC 13+), CMake 3.21+, Ninja, HDF5 and Eigen. CMake downloads the rest.

```
sudo apt-get install ninja-build libhdf5-dev libeigen3-dev
```

Build the optimized version, which the commands under "Run" use:

```
cmake --preset release
cmake --build --preset release
```

To run the tests, use `debug` instead, or `asan` for memory and undefined-behavior checks. CI runs both on every pull request.

```
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

## Run

Download [RadarScenes](https://radar-scenes.com) and put it in `data/`, so the sequences are at `data/RadarScenes/data/sequence_1` and so on. Then, from the project folder:

```
# track one sequence and save the result
./build/release/run data/RadarScenes/data/sequence_129 default tracks.csv

# score the tracker on every validation sequence (or use train)
./build/release/eval validation config/default.json
```

To draw a GIF from the saved tracks:

```
python -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
python python/make_gif.py sequence_129 tracks.csv docs/demo.gif --start 78
```

## AI Usage

This is a personal project built to deepen my understanding of the radar MOT pipeline and improve my C++ skills, so I avoided using AI anywhere it would get in the way of actually learning the material, writing the C++ tracker by hand while letting AI handle most of the supporting Python scripts. That said, I tried to treat it like a fellow developer: someone to bounce high-level design ideas off of, review my PRs before merging, and talk through low-level, hard-to-find bugs with. And just as I used it to check my work, I did the same for it, making sure I actually understood and agreed with its conclusions and the logic it suggested.

- **Exploratory Analysis:** A big part of this project happened before a single line of C++ was written. The RadarScenes website has good documentation, but I needed to dig much deeper into the dataset before designing the tracker. I used AI to check my own analysis and build on it so I had a solid understanding of the data before making design decisions that depended on it.
- **High-Level Design:** I came up with my own design plan for each part of the pipeline and went back and forth with the AI on it, adopting some of its ideas and rejecting others. It took a while to iron out, but doing that upfront is the main reason I was able to move quickly once I started coding and always knew what to tackle next.
- **Unit Tests:** Each stage was developed with TDD, and AI helped write many of the unit tests. Having concrete, well-written tests to code against helped me move faster and gave me clearer direction. Any tests I didn't write myself were reviewed line by line to make sure they actually tested the right behavior.
- **Code Review:** One of the first PRs in this repo set up a Claude review hook whenever a new PR is opened. On a solo project, this was great for catching bugs early and picking up idiomatic C++ practices. I also co-wrote [REVIEW.md](REVIEW.md) and [docs/conventions.md](docs/conventions.md) with it to keep the reviews focused and grounded.
- **Config Testing:** The tracker has a lot of runtime config parameters, and tuning them meant running a ton of experiments and comparing outputs. AI was a huge time saver here for running different configs and reporting the results back for me to analyze.

## License

The code is [MIT](LICENSE). The GIFs are made from the RadarScenes dataset by Schumann et al., so they're shared under its license, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
