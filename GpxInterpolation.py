# imports
import numpy as np

from datetime import datetime, tzinfo
from typing import Dict, List, Union, Optional

from scipy.interpolate import pchip_interpolate

from GpxTrackPoint import GpxTrackPoint

# types
GPXData = Dict[str, Union[List[float], tzinfo, None]]

# globals
EARTH_RADIUS = 6371e3 # meters
EPS = 1e-6 # seconds

# functions
def gpx_interpolate(gpx_data: List[GpxTrackPoint], res: float = 1.0, num: Optional[int] = None) -> GPXData:
    """
    Returns gpx_data interpolated with a spatial resolution res using piecewise cubic Hermite splines.

    if num is passed, gpx_data is interpolated to num points and res is ignored.
    """

    # 1. Remove duplicates
    pts = gpx_remove_duplicates(gpx_data)

    # 2. Compute distances between points
    dist = gpx_calculate_distance(pts, elevation=True)

    # 3. Cumulative distance
    xi = np.cumsum(dist)

    # 4. Extract numeric arrays from objects
    lat = np.array([p.lat for p in pts])
    lon = np.array([p.lon for p in pts])
    ele = np.array([p.ele for p in pts]) if pts[0].ele is not None else None
    time = np.array([p.time.timestamp() for p in pts]) if pts[0].time is not None else None

    # Build yi matrix dynamically
    yi_list = [lat, lon]
    if ele is not None:
        yi_list.append(ele)
    if time is not None:
        yi_list.append(time)

    yi = np.vstack(yi_list)

    # 5. Determine number of output points
    num = num if num is not None else int(np.ceil(xi[-1] / res))

    # 6. New distance axis
    x = np.linspace(xi[0], xi[-1], num=num, endpoint=True)

    # 7. Interpolate
    y = pchip_interpolate(xi, yi, x, axis=1)

    # 8. Rebuild list of GpxTrackPoint objects
    out = []
    idx_lat = 0
    idx_lon = 1
    idx_ele = 2 if ele is not None else None
    idx_time = (3 if ele is not None and time is not None
                  else 2 if time is not None
                  else None)

    for i in range(num):
        out.append(GpxTrackPoint(
            lat=float(y[idx_lat, i]),
            lon=float(y[idx_lon, i]),
            elevation=float(y[idx_ele, i]) if idx_ele is not None else None,
            time=datetime.fromtimestamp(y[idx_time, i]) if idx_time is not None else None,
            nodes=None
        ))

    return out

def gpx_calculate_distance(gpx_data: List[GpxTrackPoint], elevation: bool = True) -> List[float]:
    """
    Returns the distance between GPX trackpoints.

    if use_ele is True and gpx_data['ele'] is not None, the elevation data is used to compute the distance.
    """

    gpx_dist = np.zeros(len(gpx_data))

    for i in range(len(gpx_dist)-1):
        distance = gpx_data[i].get_distance(gpx_data[i+1], elevation)
        gpx_dist[i+1] = distance

    return gpx_dist.tolist()

def gpx_calculate_speed(gpx_data: List[GpxTrackPoint]) -> List[GpxTrackPoint]:
    """
    Returns the speed between GPX trackpoints.
    """

    # Distance between consecutive points (meters)
    dist = gpx_calculate_distance(gpx_data, elevation=True)

    # Extract timestamps
    t = np.array([p.time.timestamp() for p in gpx_data], dtype=datetime)

    # Time differences (seconds)
    dt = np.diff(t, prepend=t[0])

    # Avoid division by zero or negative time
    dt[dt < EPS] = np.nan

    # Speed = distance / time
    speed = np.nan_to_num(dist / dt, nan=0.0)

    # Assign speed back into objects
    for i in range(len(gpx_data)):
        gpx_data[i].speed = float(speed[i])

    return gpx_data

def gpx_remove_duplicates(gpx_data: List[GpxTrackPoint]) -> List[GpxTrackPoint]:
    """
    Returns gpx_data where duplicate trackpoints are removed.
    """

    gpx_dist = gpx_calculate_distance(gpx_data, elevation=False)

    data = []

    for i in range(1, len(gpx_data)):
        if gpx_dist[i] > 0.0:
            data.append(gpx_data[i])

    return data


def interpolate(points: List[GpxTrackPoint], resolution: float, num_of_points: int, speed : bool) -> List[GpxTrackPoint]:
        gpx_data_nodup = gpx_remove_duplicates(points)
        
        gpx_data_interp = gpx_interpolate(gpx_data_nodup, resolution, num_of_points)

        if speed:
            return gpx_calculate_speed(gpx_data_interp)
        return gpx_data_interp
