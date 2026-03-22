"""GPS timeline interpolation from JSON files."""

from __future__ import annotations

import bisect
import json
import math
from datetime import datetime


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in meters between two GPS points."""
    R = 6_371_000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class GpsTimeline:
    """Holds GPS+timestamp entries from a JSON file and interpolates
    GPS coordinates for any given timestamp.

    Supports two JSON formats:

    Format 1 (app recording):
    {"frames": [
      {"timestamp": 1774134410547, "latitude": 37.78, "longitude": -122.41,
       "heading": 180.0, "altitude": 10.0, "horizontalAccuracy": 5.0, ...},
      ...
    ]}

    Format 2 (simple):
    [
      {"timestamp": "2026-03-21T10:00:00.000", "gps_lat": 40.7128, "gps_lon": -74.0060},
      ...
    ]
    """

    def __init__(self, entries: list[dict]):
        if not entries:
            raise ValueError("GPS timeline JSON is empty")

        self._times: list[float] = []  # seconds since epoch
        self._lats: list[float] = []
        self._lons: list[float] = []
        self._headings: list[float] = []
        self._altitudes: list[float] = []
        self._h_accuracies: list[float] = []

        nan = float("nan")

        for entry in entries:
            if "latitude" in entry:
                # Format 1 — app recording
                ts_sec = float(entry["timestamp"]) / 1000.0
                self._times.append(ts_sec)
                self._lats.append(float(entry["latitude"]))
                self._lons.append(float(entry["longitude"]))
                self._headings.append(float(entry.get("heading", nan)))
                self._altitudes.append(float(entry.get("altitude", nan)))
                self._h_accuracies.append(float(entry.get("horizontalAccuracy", nan)))
            else:
                # Format 2 — simple
                ts = datetime.fromisoformat(entry["timestamp"])
                self._times.append(ts.timestamp())
                self._lats.append(float(entry["gps_lat"]))
                self._lons.append(float(entry["gps_lon"]))
                self._headings.append(nan)
                self._altitudes.append(nan)
                self._h_accuracies.append(nan)

        self.start_time: datetime = datetime.fromtimestamp(self._times[0])
        self.end_time: datetime = datetime.fromtimestamp(self._times[-1])

    def _interp_scalar(self, arr: list[float], t: float) -> float:
        """Linear interpolation of a scalar array at epoch time t."""
        if t <= self._times[0]:
            return arr[0]
        if t >= self._times[-1]:
            return arr[-1]
        idx = bisect.bisect_right(self._times, t)
        t0, t1 = self._times[idx - 1], self._times[idx]
        if t1 == t0:
            return arr[idx - 1]
        frac = (t - t0) / (t1 - t0)
        return arr[idx - 1] + frac * (arr[idx] - arr[idx - 1])

    def interpolate(self, ts: datetime) -> tuple[float, float]:
        """Return (lat, lon) for the given timestamp, interpolated between
        the two nearest GPS entries."""
        t = ts.timestamp()
        lat = self._interp_scalar(self._lats, t)
        lon = self._interp_scalar(self._lons, t)
        return lat, lon

    def speed_at(self, ts: datetime) -> float:
        """Speed in m/s at timestamp, calculated from bracketing GPS samples."""
        t = ts.timestamp()
        if t <= self._times[0] or t >= self._times[-1]:
            return 0.0
        idx = bisect.bisect_right(self._times, t)
        dt = self._times[idx] - self._times[idx - 1]
        if dt <= 0:
            return 0.0
        dist = haversine(
            self._lats[idx - 1], self._lons[idx - 1],
            self._lats[idx], self._lons[idx],
        )
        return dist / dt

    def heading_at(self, ts: datetime) -> float:
        """Interpolated heading in degrees at timestamp. Returns NaN if unavailable."""
        return self._interp_scalar(self._headings, ts.timestamp())

    def heading_delta(self, ts1: datetime, ts2: datetime) -> float:
        """Absolute angular difference (0-180) between headings at two times."""
        h1 = self.heading_at(ts1)
        h2 = self.heading_at(ts2)
        if math.isnan(h1) or math.isnan(h2):
            return 0.0
        diff = abs(h2 - h1) % 360
        return min(diff, 360 - diff)

    def accuracy_at(self, ts: datetime) -> float:
        """Interpolated horizontal accuracy in meters. Returns NaN if unavailable."""
        return self._interp_scalar(self._h_accuracies, ts.timestamp())

    @classmethod
    def from_file(cls, json_path: str) -> GpsTimeline:
        with open(json_path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict) and "frames" in data:
            data = data["frames"]
        return cls(data)
