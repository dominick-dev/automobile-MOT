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

## License

The code is [MIT](LICENSE). The GIFs are made from the RadarScenes dataset by Schumann et al., so they're shared under its license, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
