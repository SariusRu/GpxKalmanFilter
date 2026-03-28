from datetime import datetime
import xml.etree.ElementTree as ET
from math import radians, sin, cos, sqrt, atan, tan, atan2, degrees

# WGS-84 ellipsoid
MAJOR_AXIS = 6378137.0          # semi-major axis
FLATTENING = 1 / 298.257223563  # flattening
SEMI_MINOR_AXIS = MAJOR_AXIS * (1 - FLATTENING)        # semi-minor axis

class GpxTrackPoint:
    """
    Stores the information from the GPX Track for the interpolation
    """
    def __init__(self, lat : float, lon : float, elevation : float, time : datetime, nodes):
        self.lat = lat
        self.lon = lon
        self.ele = elevation
        self.time = time
        self.nodes = nodes

    def __str__(self):
        return "(" + str(self.lat) + ", " + str(self.lon) + ", " + str(self.ele) + ")"

    def get_distance(self, point, elevation: bool = False) -> float:
        """
        Returns the distance between this and another point.

        if elevation is True and the points have an elevation.
        """

        lat1 = self.lat
        lon1 = self.lon

        lat2 = point.lat
        lon2 = point.lon

        # Convert to radians
        lat1r = radians(lat1)
        lon1r = radians(lon1)
        lat2r = radians(lat2)
        lon2r = radians(lon2)

        # Reduced latitudes
        U1 = atan((1 - FLATTENING) * tan(lat1r))
        U2 = atan((1 - FLATTENING) * tan(lat2r))

        # Differences
        L = lon2r - lon1r
        sinU1, cosU1 = sin(U1), cos(U1)
        sinU2, cosU2 = sin(U2), cos(U2)

        # Lambert’s formula components
        sin_sigma = sqrt((cosU2 * sin(L))**2 +
                        (cosU1 * sinU2 - sinU1 * cosU2 * cos(L))**2)

        cos_sigma = sinU1 * sinU2 + cosU1 * cosU2 * cos(L)
        sigma = atan(sin_sigma / cos_sigma)


        horizontal = 0
        if sin_sigma != 0:
            # Correction term
            sin_alpha = cosU1 * cosU2 * sin(L) / sin_sigma
            cos2_alpha = 1 - sin_alpha**2

            if cos2_alpha != 0:
                cos2_sigma_m = cos_sigma - 2 * sinU1 * sinU2 / cos2_alpha
            else:
                cos2_sigma_m = 0

            C = FLATTENING / 16 * cos2_alpha * (4 + FLATTENING * (4 - 3 * cos2_alpha))

            # Horizontal ellipsoidal distance
            horizontal = SEMI_MINOR_AXIS * (sigma - C * sin_sigma *
                            (cos2_sigma_m + C * cos_sigma *
                            (2 * cos2_sigma_m**2 - 1)))

        if elevation and point.ele != None and self.ele != None:
            # Vertical difference
            dh = point.ele - self.ele

            # Final 3D slant range
            return sqrt(horizontal**2 + dh**2)
        return horizontal
    
def save_gpx(track, filename="output.gpx"):
    """
    Save a list of (lat, lon, timestamp) points to a GPX 1.1 file.
    """

    gpx = ET.Element("gpx", {
        "version": "1.1",
        "creator": "TrackReconstructor",
        "xmlns": "http://www.topografix.com/GPX/1/1"
    })

    trk = ET.SubElement(gpx, "trk")
    trkseg = ET.SubElement(trk, "trkseg")

    for point in track:
        trkpt = ET.SubElement(trkseg, "trkpt", {
            "lat": f"{point.lat:.8f}",
            "lon": f"{point.lon:.8f}"
        })
        # Optional: convert timestamp to ISO8601
        # If your timestamps are seconds since start, you can adapt this
        if point.time != None:
            ET.SubElement(trkpt, "time").text = f"{point.time.strftime("%Y-%m-%dT%H:%M:%SZ")}"
        
        if point.ele != None:
            ET.SubElement(trkpt, "ele").text = f"{point.ele:.8f}"

    tree = ET.ElementTree(gpx)
    tree.write(filename, encoding="utf-8", xml_declaration=True)


def read_gpx(filename):
    """
    Read a GPX file and return a list of (lat, lon, time) tuples.
    """
    tree = ET.parse(filename)
    root = tree.getroot()

    # GPX namespace
    ns = {"gpx": "http://www.topografix.com/GPX/1/1"}

    points = []

    # Find all track points
    for trkpt in root.findall(".//gpx:trkpt", ns):
        lat = float(trkpt.attrib["lat"])
        lon = float(trkpt.attrib["lon"])

        altitudeNode = trkpt.find("gpx:ele", ns)
        if altitudeNode is not None:
            altitude = int(altitudeNode.text)
        else:
            altitude = None

        time_elem = trkpt.find("gpx:time", ns)
        if time_elem is not None:
            time_value = datetime.fromisoformat(time_elem.text.replace("Z", "+00:00"))
        else:
            time_value = None

        points.append(GpxTrackPoint(lat, lon, altitude, time_value, trkpt))

    return points