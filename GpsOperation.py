#!/usr/bin/env python3
"""
Kalman-smoothed reconstruction of a long gap in an aircraft track.

Input:
    left_track  = list of (lat, lon, t) before the gap
    right_track = list of (lat, lon, t) after the gap

Output:
    full_track_reconstructed = left_track + gap_points + right_track
"""

import numpy as np
from datetime import datetime, timedelta
from math import radians, sin, cos, sqrt, atan2, degrees

from GpxTrackPoint import GpxTrackPoint, read_gpx, save_gpx
from GpxInterpolation import interpolate
from Kalman import KalmanCV

N_GAP_POINTS = 50  # number of points to fill in the gap
THRESHOLD_METER = 100_000 # 100 km
THRESHOLD_MINUTES = -1
POINTS = 50

# ----------------------------------------------------------------------
# Coordinate helpers
# ----------------------------------------------------------------------
def latlon_to_xy(lat, lon, lat0, lon0):
    """Approximate lat/lon to local tangent plane (meters)."""
    R = 6371000.0
    dlat = radians(lat - lat0)
    dlon = radians(lon - lon0)
    lat0r = radians(lat0)

    x = dlon * R * cos(lat0r)
    y = dlat * R
    return x, y

def xy_to_latlon(x, y, lat0, lon0):
    """Inverse of latlon_to_xy."""
    R = 6371000.0
    lat = lat0 + (y / R) * 180.0 / np.pi
    lon = lon0 + (x / (R * cos(radians(lat0)))) * 180.0 / np.pi
    return lat, lon

# ----------------------------------------------------------------------
# Great-circle interpolation between two lat/lon points
# ----------------------------------------------------------------------
def interpolate_gc(lat1, lon1, lat2, lon2, n_points):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    points = []

    # Angular distance
    sin_dlat = sin((lat2 - lat1) / 2.0)
    sin_dlon = sin((lon2 - lon1) / 2.0)
    a = sin_dlat**2 + cos(lat1) * cos(lat2) * sin_dlon**2
    d = 2.0 * atan2(sqrt(a), sqrt(1.0 - a))

    if d == 0:
        return [(degrees(lat1), degrees(lon1))] * n_points

    for i in range(1, n_points + 1):
        f = i / (n_points + 1)
        A = sin((1.0 - f) * d) / sin(d)
        B = sin(f * d) / sin(d)

        x = A * cos(lat1) * cos(lon1) + B * cos(lat2) * cos(lon2)
        y = A * cos(lat1) * sin(lon1) + B * cos(lat2) * sin(lon2)
        z = A * sin(lat1) + B * sin(lat2)

        lat = atan2(z, sqrt(x * x + y * y))
        lon = atan2(y, x)
        points.append((degrees(lat), degrees(lon)))

    return points

# ----------------------------------------------------------------------
# Run Kalman forward on a track
# ----------------------------------------------------------------------
def run_forward(track):
    if len(track) < 2:
        raise ValueError("Track must have at least 2 points for dt estimation.")

    dt = track[1].ele - track[0].ele
    kf = KalmanCV(dt=dt)

    lat0, lon0 = track[0].lat, track[0].lon
    states = []

    for point in track:
        x, y = latlon_to_xy(point.lat, point.lon, lat0, lon0)
        kf.update([x, y])
        state = kf.predict()
        states.append(state.copy())

    return states, kf, lat0, lon0

# ----------------------------------------------------------------------
# Run Kalman backward on a track (time-reversed)
# ----------------------------------------------------------------------
def run_backward(track):
    rev = list(reversed(track))
    states_rev, kf, lat0, lon0 = run_forward(rev)
    states = list(reversed(states_rev))
    return states, kf, lat0, lon0

# ----------------------------------------------------------------------
# Main reconstruction
# ----------------------------------------------------------------------
def reconstruct_gap(left_track, right_track, n_gap_points):
    # Kalman on left and right segments
    left_states, left_kf, lat0L, lon0L = run_backward(left_track)
    right_states, right_kf, lat0R, lon0R = run_forward(right_track)

    # Predicted endpoints in local coordinates
    xL, yL = left_states[-1][0, 0], left_states[-1][1, 0]
    xR, yR = right_states[0][0, 0], right_states[0][1, 0]

    # Convert endpoints back to lat/lon
    latL, lonL = xy_to_latlon(xL, yL, lat0L, lon0L)
    latR, lonR = xy_to_latlon(xR, yR, lat0R, lon0R)

    # Interpolate gap along great-circle between Kalman endpoints
    gap_points = interpolate_gc(latL, lonL, latR, lonR, n_gap_points)

    # Build full reconstructed track (no timestamps for gap by default)
    left_part = left_track[:]  # original left
    right_part = right_track[:]  # original right

    # Optionally, you can interpolate timestamps too
    t_start = left_part[-1].time
    t_end = right_part[0].time

    alt_start = left_part[-1].ele
    alt_end = left_part[0].ele
    dt_gap = (t_end - t_start) / (n_gap_points + 1)

    dalt_gap = (alt_end - alt_start) / (n_gap_points + 1)

    gap_with_time = []
    for i, (g_lat, g_lon) in enumerate(gap_points, start=1):
        t = t_start + i * dt_gap
        alt = alt_start + i * dalt_gap
        gap_with_time.append(GpxTrackPoint(g_lat, g_lon, alt, t, None))

    #full_track = left_part + gap_with_time + right_part
    return gap_with_time


def detect_gaps(points, threshold_minutes=THRESHOLD_MINUTES, threshold_meter = THRESHOLD_METER):
    """
    Detect gaps larger than threshold_minutes.
    Returns a list of the index positions before the gap
    """
    gaps = []
    threshold = timedelta(minutes=threshold_minutes)

    for i in range(len(points) - 1):
        trpt1 = points[i]
        trpt2 = points[i + 1]

        # check the time delta
        if threshold_minutes > 0 and trpt1.time != None and trpt2.time != None:
            dt = trpt2.time - trpt1.time
            if dt > threshold:
                gaps.append(i)
                print("Found gap of " + str(dt) + " minutes")
            continue
        
        # check the distance
        if threshold_meter > 0:
            distance = trpt1.get_distance(trpt2)
            if distance > threshold_meter:
                gaps.append(i)
                print("Found gap with a distance of " + str(distance) + " m between point " + str(i) + " and " + str(i+1))
            continue

    return gaps

# ----------------------------------------------------------------------
# Run and print result
# ----------------------------------------------------------------------
if __name__ == "__main__":
    filename = "../DLH454.gpx"

    print("Processing " + filename)
    trackpoints = read_gpx(filename)
    print("Read " + str(len(trackpoints)) + " from file")
    gaps = detect_gaps(trackpoints)

    if len(gaps) == 0:
        print("[1] No gaps to fill.")
        full_track = trackpoints
    else:
        print("[1] Filling " + str(len(gaps)) + " gaps")

        current_point = 0
        full_track = []

        for gap in gaps:
            print("Processing Gap " + str(current_point) + "/" + str(gap))
            left_track = trackpoints[gap-POINTS:gap]
            right_track = trackpoints[gap+1:gap+1+POINTS]
            track_reconstructed = reconstruct_gap(left_track, right_track, N_GAP_POINTS)

            print("Adding existing points")
            for i in range(current_point, gap+1):
                full_track.append(trackpoints[i])
                current_point = current_point + 1

            print("Adding Filled points")
            for i in track_reconstructed:
                full_track.append(i)
        
        for i in range(current_point, len(trackpoints)-1):
            full_track.append(trackpoints[i])
            current_point = current_point + 1

    print("[2] Interpolating")
    interpolated_track = interpolate(full_track, 500, None, True)
    filename = filename.replace(".gpx", "_interpolated.gpx")
    save_gpx(interpolated_track, filename)
    
