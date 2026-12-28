"""Makes a top-down GIF of the tracker following objects around the car.

Run the tracker first to get a CSV of tracks, then pass it to this script:

  ./build/release/run data/RadarScenes/data/sequence_129 default tracks.csv
  python python/make_gif.py sequence_129 tracks.csv docs/demo.gif --start 78

What's in the picture:
  white box      our car, always facing right
  grey dots      radar points that aren't moving, like walls and curbs
  white dots     radar points that are moving
  colored dots   tracks, with an id, a trail, and an arrow to where they'd be in 1 second
  hollow dots    tracks that had no match this frame, so the position is a prediction
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # draw to memory, no window needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RT_DATA_DIR", REPO / "data/RadarScenes/data"))

# Must match c++ configs that generated the csv, namely MIN_MOVING_VR
FRAME_US = 75_000    # length of a frame, microseconds
MIN_MOVING_VR = 0.3  # slowest speed that counts as moving, m/s

# How much of the road to show, in meters from the car
BEHIND, AHEAD = -35, 85
RIGHT, LEFT = -32, 32

STATIC_FRAMES = 8  # how long grey dots stay on screen
TRAIL_FRAMES = 27  # how much of a track's path to draw, about 2 seconds

WIDTH_PX = 900
HEIGHT_PX = WIDTH_PX * (LEFT - RIGHT) / (AHEAD - BEHIND)

BACKGROUND = "#0f1419"
RING_COLOR = "#253039"
RING_TEXT_COLOR = "#7b8a97"
STATIC_COLOR = "#5c6b78"
CLOCK_COLOR = "#9fb0bd"
TRACK_COLORS = [
    "#4cc9f0", "#f9844a", "#90be6d", "#f9c74f", "#c77dff", "#ff6b8b", "#43e0b0", "#8ea8ff",
]


# ---------- loading ----------


"""Returns {frame number: [tracks in that frame]}."""
def load_tracks(csv_path):
    tracks = defaultdict(list)

    with open(csv_path) as f:
        for row in csv.DictReader(f):
            frame = int(row["frame_idx"])
            tracks[frame].append({
                "id": int(row["track_id"]),
                "position": np.array([float(row["x_seq"]), float(row["y_seq"])]),
                "velocity": np.array([float(row["vx"]), float(row["vy"])]),
                "coasting": int(row["misses_in_a_row"]) > 0,
            })

    return tracks

"""The radar points and the car's path from one sequence."""
class Recording:

    def __init__(self, sequence):
        with h5py.File(DATA / sequence / "radar_data.h5", "r") as f:
            radar = f["radar_data"][:]
            odometry = f["odometry"][:]

        # like the tracker, time starts at the first radar point
        start = radar["timestamp"][0]

        self.point_frames = (radar["timestamp"] - start) // FRAME_US
        self.points = np.column_stack([radar["x_seq"], radar["y_seq"]]).astype(float)
        self.is_moving = np.abs(radar["vr_compensated"]) > MIN_MOVING_VR

        self.car_times = odometry["timestamp"] - start
        self.car_x = odometry["x_seq"]
        self.car_y = odometry["y_seq"]
        # unwrap removes the jump from +180 to -180 degrees, so we can interpolate
        self.car_yaw = np.unwrap(odometry["yaw_seq"])

        self.last_frame = int(self.point_frames.max())

    """Where the car is in the middle of a frame, and which way it's facing."""
    def car_pose(self, frame):
        time = (frame + 0.5) * FRAME_US
        x = np.interp(time, self.car_times, self.car_x)
        y = np.interp(time, self.car_times, self.car_y)
        yaw = np.interp(time, self.car_times, self.car_yaw)
        return np.array([x, y]), yaw


# ---------- drawing ----------


"""Turns world positions into positions as seen from the car."""
class CarView:

    def __init__(self, car_position, yaw):
        self.car_position = car_position
        self.rotation = np.array([
            [np.cos(yaw), np.sin(yaw)],
            [-np.sin(yaw), np.cos(yaw)],
        ])

    def positions(self, points):
        return (points - self.car_position) @ self.rotation.T

    def direction(self, vector):
        # a velocity only needs turning, it has no position to shift
        return self.rotation @ vector


def on_screen(position):
    x, y = position
    return BEHIND < x < AHEAD and RIGHT < y < LEFT


def draw_distance_rings(ax):
    for radius in (20, 40, 60, 80):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=RING_COLOR, lw=0.8))

        # put the label near the bottom, out of the way of traffic
        angle = -np.arcsin(min(26 / radius, 0.95))
        x, y = radius * np.cos(angle), radius * np.sin(angle)
        ax.text(x, y, f"{radius} m", color=RING_TEXT_COLOR, fontsize=7, ha="center", va="center",
                backgroundcolor=BACKGROUND)


def draw_radar_points(ax, frame, recording, view):
    age = frame - recording.point_frames

    # one frame of still points is sparse, so show the last few together
    is_recent = (age >= 0) & (age < STATIC_FRAMES)
    still = view.positions(recording.points[is_recent & ~recording.is_moving])
    ax.scatter(still[:, 0], still[:, 1], s=1.5, color=STATIC_COLOR, lw=0)

    moving = view.positions(recording.points[(age == 0) & recording.is_moving])
    ax.scatter(moving[:, 0], moving[:, 1], s=9, color="white", lw=0, alpha=0.8)


def draw_car(ax):
    # (0, 0) is the rear axle, so most of the car is in front of it
    ax.add_patch(plt.Rectangle((-1, -0.95), 4.8, 1.9, color="white", zorder=5))


"""Where a track has been over the last couple of seconds."""
def recent_path(track_id, frame, tracks):
    path = []
    for past_frame in range(frame - TRAIL_FRAMES, frame + 1):
        for track in tracks.get(past_frame, []):
            if track["id"] == track_id:
                path.append(track["position"])
    return np.array(path)


def draw_track(ax, track, path, color, view):
    x, y = view.positions(track["position"])
    vx, vy = view.direction(track["velocity"])

    trail = view.positions(path)
    ax.plot(trail[:, 0], trail[:, 1], color=color, lw=1.6, alpha=0.5)

    # velocity is in m/s, so adding it once gives the position in 1 second
    ax.annotate("", xy=(x + vx, y + vy), xytext=(x, y),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.4})

    fill = BACKGROUND if track["coasting"] else color
    ax.scatter(x, y, s=70, lw=1.6, edgecolor=color, facecolor=fill, zorder=6)
    ax.text(x, y + 2.2, str(track["id"]), color=color, fontsize=9, ha="center", weight="bold",
            clip_on=True)


def draw_frame(ax, frame, recording, tracks, track_colors):
    view = CarView(*recording.car_pose(frame))

    # setup frame
    ax.clear()
    ax.set(xlim=(BEHIND, AHEAD), ylim=(RIGHT, LEFT))
    ax.axis("off")

    # draw non-track objects
    draw_distance_rings(ax)
    draw_radar_points(ax, frame, recording, view)
    draw_car(ax)

    # time to draw tracks
    for track in tracks[frame]:
        if not on_screen(view.positions(track["position"])):
            continue

        # a new track gets the next color in the list, and keeps it
        track_id = track["id"]
        if track_id not in track_colors:
            track_colors[track_id] = TRACK_COLORS[len(track_colors) % len(TRACK_COLORS)]

        # get path history, then draw the track
        path = recent_path(track_id, frame, tracks)
        draw_track(ax, track, path, track_colors[track_id], view)

    seconds = frame * FRAME_US / 1e6
    ax.text(0.01, 0.97, f"{seconds:.1f} s", color=CLOCK_COLOR, fontsize=9, transform=ax.transAxes,
            va="top")


# ---------- saving ----------


"""Puts images on top of each other to make one tall image."""
def stack(images):
    width = images[0].width
    tall = Image.new("RGB", (width, sum(image.height for image in images)))

    y = 0
    for image in images:
        tall.paste(image, (0, y))
        y += image.height

    return tall

"""
Picks the 128 colors to use for the whole GIF.
If each image picked its own, the track colors would flicker.
"""
def pick_palette(images):
    every_few = max(1, len(images) // 8)
    samples = images[::every_few]

    # add a block of each track color, or the small dots could lose theirs
    blocks = [Image.new("RGB", (images[0].width, 40), color) for color in TRACK_COLORS]

    return stack(samples + blocks).quantize(128, dither=Image.Dither.NONE)


def save_gif(images, path, ms_per_image):
    palette = pick_palette(images)
    images = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms_per_image, loop=0)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", help="for example sequence_129")
    parser.add_argument("tracks", help="the CSV that run wrote")
    parser.add_argument("output", help="where to save the GIF")
    parser.add_argument("--start", type=float, default=0, help="seconds into the sequence")
    parser.add_argument("--seconds", type=float, default=12, help="length of the clip")
    parser.add_argument("--step", type=int, default=1, help="draw every Nth frame, to save space")
    return parser.parse_args()


def main():
    # parse args and capture data to draw
    args = parse_args()
    tracks = load_tracks(args.tracks)
    recording = Recording(args.sequence)

    # create figure
    fig = plt.figure(figsize=(WIDTH_PX / 100, HEIGHT_PX / 100), dpi=100, facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))  # fill the whole picture, no margins

    # determine fames that we'll include in the gif
    first = int(args.start * 1e6 / FRAME_US)
    last = first + int(args.seconds * 1e6 / FRAME_US)
    # the tracker drops the last few frames, so stop before them
    last = min(last, recording.last_frame - 3)

    # draw gif frame by frame
    images = []
    track_colors = {}
    for frame in range(first, last, args.step):
        draw_frame(ax, frame, recording, tracks, track_colors)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(pixels).convert("RGB"))

    if not images:
        raise SystemExit("nothing to draw, --start is past the end of the sequence")

    # GIF timing only goes down to 10 ms, so a 75 ms frame is shown for 80 ms
    ms_per_image = round(args.step * FRAME_US / 10_000) * 10
    save_gif(images, args.output, ms_per_image)

    # print size to the user
    size_mb = Path(args.output).stat().st_size / 1e6
    print(f"wrote {args.output}: {len(images)} frames, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
