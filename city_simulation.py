"""Small city traffic simulation with ambulance priority and environment alerts."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Deque, Dict, List, TextIO, Tuple

import pygame

Color = Tuple[int, int, int]

# Canvas and layout constants
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 820
LEFT_PANEL_WIDTH = 280
RIGHT_PANEL_WIDTH = 280
CENTER_WIDTH = WINDOW_WIDTH - LEFT_PANEL_WIDTH - RIGHT_PANEL_WIDTH

# Simulation defaults
DEFAULT_FPS = 60
DEFAULT_GAS_THRESHOLD = 70.0
DEFAULT_NOISE_THRESHOLD = 80.0

# World geometry
ROAD_WIDTH = 54
INTERSECTION_SIZE = 150
CAR_LENGTH = 20
CAR_WIDTH = 12
AMBULANCE_LENGTH = 28
AMBULANCE_WIDTH = 14
SPAWN_PROBABILITY_PER_SECOND = 2.8
PEDESTRIAN_SPAWN_PROBABILITY_PER_SECOND = 0.58
DAY_NIGHT_CYCLE_SECONDS = 180.0
EDGE_PACKET_INTERVAL_SECONDS = 0.22
MIN_CAR_SPAWN_RATE = 0.1
MAX_CAR_SPAWN_RATE = 8.0
MIN_PEDESTRIAN_SPAWN_RATE = 0.0
MAX_PEDESTRIAN_SPAWN_RATE = 3.0
MIN_DAY_CYCLE_SECONDS = 30.0
MAX_DAY_CYCLE_SECONDS = 480.0


class Direction(Enum):
    EASTBOUND = "eastbound"
    WESTBOUND = "westbound"
    SOUTHBOUND = "southbound"
    NORTHBOUND = "northbound"


class LightState(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class AmbulanceMode(Enum):
    IDLE = "idle"
    PREEMPTING = "preempting"
    ACTIVE = "active"
    RECOVERY = "recovery"


class PedestrianAxis(Enum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class PedestrianState(Enum):
    WAITING = "waiting"
    CROSSING = "crossing"


class LedMode(Enum):
    OFF = "off"
    DIM = "dim"
    BRIGHT = "bright"
    PULSE = "pulse"


@dataclass
class TrafficLight:
    intersection_id: int
    x: float
    y: float
    phase_offset: float
    cycle_time: float = 14.0
    green_duration: float = 6.0
    yellow_duration: float = 2.0
    state_ns: LightState = LightState.RED
    state_ew: LightState = LightState.RED
    override_ns_green: bool = False
    override_ew_green: bool = False

    def update(self, sim_time: float) -> None:
        if self.override_ns_green:
            self.state_ns = LightState.GREEN
            self.state_ew = LightState.RED
            return
        if self.override_ew_green:
            self.state_ew = LightState.GREEN
            self.state_ns = LightState.RED
            return

        t = (sim_time + self.phase_offset) % self.cycle_time
        g = self.green_duration
        y = self.yellow_duration

        # Sequence: EW green -> EW yellow -> NS green -> NS yellow
        if t < g:
            self.state_ew = LightState.GREEN
            self.state_ns = LightState.RED
        elif t < g + y:
            self.state_ew = LightState.YELLOW
            self.state_ns = LightState.RED
        elif t < 2 * g + y:
            self.state_ns = LightState.GREEN
            self.state_ew = LightState.RED
        else:
            self.state_ns = LightState.YELLOW
            self.state_ew = LightState.RED


@dataclass
class Vehicle:
    lane_key: str
    x: float
    y: float
    speed: float
    desired_speed: float
    direction: Direction
    is_ambulance: bool = False
    is_waiting: bool = False


@dataclass
class AmbulanceEvent:
    active: bool = False
    lane_key: str = ""
    next_spawn_time: float = 0.0


@dataclass
class EnvironmentMetrics:
    gas_raw: float = 0.0
    gas_smooth: float = 0.0
    noise_raw: float = 0.0
    noise_smooth: float = 0.0
    gas_alert: bool = False
    noise_alert: bool = False


@dataclass(frozen=True)
class LaneSpawn:
    x: float
    y: float
    direction: Direction


@dataclass
class Pedestrian:
    ped_id: int
    intersection_id: int
    axis: PedestrianAxis
    side: int
    progress: float
    speed: float
    state: PedestrianState = PedestrianState.WAITING
    wait_timer: float = 0.0
    near_miss_latch: float = 0.0


@dataclass
class SimEvent:
    time_s: float
    kind: str
    message: str
    severity: str = "info"


@dataclass
class EdgePacket:
    seq: int
    created_at: float
    deliver_at: float
    latency_ms: float


@dataclass
class EdgeNetworkMetrics:
    queue_depth: int = 0
    queue_peak: int = 0
    delivered: int = 0
    dropped: int = 0
    avg_latency_ms: float = 0.0
    last_latency_ms: float = 0.0


def clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    return max(lo, min(hi, value))


class CitySimulation:
    def __init__(
        self,
        gas_threshold: float,
        noise_threshold: float,
        seed: int,
        fps: int,
        headless: bool,
        max_seconds: float,
        telemetry_path: str = "",
        pedestrians_enabled: bool = True,
        edge_pipeline_enabled: bool = True,
        car_spawn_rate: float = SPAWN_PROBABILITY_PER_SECOND,
        pedestrian_spawn_rate: float = PEDESTRIAN_SPAWN_PROBABILITY_PER_SECOND,
        day_cycle_seconds: float = DAY_NIGHT_CYCLE_SECONDS,
        start_hour: float = 12.0,
        manual_time_mode: bool = False,
    ) -> None:
        self.gas_threshold = gas_threshold
        self.noise_threshold = noise_threshold
        self.fps = max(15, fps)
        self.headless = headless
        self.max_seconds = max_seconds
        self.rng = random.Random(seed)
        self.telemetry_path = Path(telemetry_path).expanduser() if telemetry_path else None
        self.pedestrians_enabled = pedestrians_enabled
        self.edge_pipeline_enabled = edge_pipeline_enabled
        self.car_spawn_rate = clamp(car_spawn_rate, MIN_CAR_SPAWN_RATE, MAX_CAR_SPAWN_RATE)
        self.pedestrian_spawn_rate = clamp(
            pedestrian_spawn_rate,
            MIN_PEDESTRIAN_SPAWN_RATE,
            MAX_PEDESTRIAN_SPAWN_RATE,
        )
        self.day_cycle_seconds = clamp(
            day_cycle_seconds,
            MIN_DAY_CYCLE_SECONDS,
            MAX_DAY_CYCLE_SECONDS,
        )
        self.manual_time_mode = manual_time_mode
        self.manual_hour = start_hour % 24.0

        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        pygame.init()
        pygame.display.set_caption("City Simulation - Traffic / Ambulance / Emissions")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("consolas", 24, bold=True)
        self.font_header = pygame.font.SysFont("consolas", 19, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 16)
        self.font_small = pygame.font.SysFont("consolas", 14)

        self.sim_time = 0.0
        self.running = True
        self.vehicles: List[Vehicle] = []
        self.pedestrians: List[Pedestrian] = []
        self.metrics = EnvironmentMetrics()
        self.ambulance_event = AmbulanceEvent(next_spawn_time=self._next_ambulance_time(0.0))
        self.ambulance_mode = AmbulanceMode.IDLE
        self.ambulance_recovery_until = 0.0

        self.events: Deque[SimEvent] = deque(maxlen=8)

        self.edge_packets: List[EdgePacket] = []
        self.edge_metrics = EdgeNetworkMetrics()
        self.edge_packet_seq = 0
        self.edge_emit_timer = 0.0
        self.edge_warn_cooldown_until = 0.0

        self.pedestrian_id_seq = 1
        self.near_miss_total = 0

        self.robot_led_mode = LedMode.OFF
        self.robot_hour = self.manual_hour if self.manual_time_mode else start_hour % 24.0

        self.gas_hotspot_strength = 0.0

        self._telemetry_file: TextIO | None = None
        self._telemetry_write_count = 0
        self._telemetry_flush_timer = 0.0
        self._frame_telemetry_timer = 0.0

        self.center_rect = pygame.Rect(LEFT_PANEL_WIDTH, 0, CENTER_WIDTH, WINDOW_HEIGHT)
        self.left_panel_rect = pygame.Rect(0, 0, LEFT_PANEL_WIDTH, WINDOW_HEIGHT)
        self.right_panel_rect = pygame.Rect(WINDOW_WIDTH - RIGHT_PANEL_WIDTH, 0, RIGHT_PANEL_WIDTH, WINDOW_HEIGHT)

        self.intersections = self._build_intersections()
        self.spawn_bases = self._build_spawn_bases()

        if self.telemetry_path is not None:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            self._telemetry_file = self.telemetry_path.open("a", encoding="utf-8")
            self._write_telemetry(
                {
                    "type": "run_start",
                    "seed": seed,
                    "fps": self.fps,
                    "gas_threshold": self.gas_threshold,
                    "noise_threshold": self.noise_threshold,
                    "pedestrians_enabled": self.pedestrians_enabled,
                    "edge_pipeline_enabled": self.edge_pipeline_enabled,
                    "car_spawn_rate": round(self.car_spawn_rate, 3),
                    "pedestrian_spawn_rate": round(self.pedestrian_spawn_rate, 3),
                    "day_cycle_seconds": round(self.day_cycle_seconds, 2),
                    "manual_time_mode": self.manual_time_mode,
                    "start_hour": round(self.manual_hour, 2),
                }
            )
            self._emit_event("system", f"Telemetry log: {self.telemetry_path.name}")

    def _road_centers(self) -> Tuple[float, float, float, float]:
        mid_x = LEFT_PANEL_WIDTH + CENTER_WIDTH / 2
        mid_y = WINDOW_HEIGHT / 2

        left_vertical_center = mid_x - 160 + ROAD_WIDTH / 2
        right_vertical_center = mid_x + 100 + ROAD_WIDTH / 2
        top_horizontal_center = mid_y - 120 + ROAD_WIDTH / 2
        bottom_horizontal_center = mid_y + 60 + ROAD_WIDTH / 2
        return (
            left_vertical_center,
            right_vertical_center,
            top_horizontal_center,
            bottom_horizontal_center,
        )

    def _build_intersections(self) -> List[TrafficLight]:
        lane_x_left, lane_x_right, lane_y_top, lane_y_bottom = self._road_centers()

        positions = [
            (lane_x_left, lane_y_top),
            (lane_x_right, lane_y_top),
            (lane_x_left, lane_y_bottom),
            (lane_x_right, lane_y_bottom),
        ]

        lights = []
        for i, (x, y) in enumerate(positions):
            phase = i * 2.4
            lights.append(TrafficLight(intersection_id=i, x=x, y=y, phase_offset=phase))
        return lights

    def _build_spawn_bases(self) -> Dict[str, LaneSpawn]:
        lane_x_left, lane_x_right, lane_y_top, lane_y_bottom = self._road_centers()
        lane_offset = ROAD_WIDTH * 0.24

        return {
            # Horizontal roads: eastbound uses lower side, westbound uses upper side.
            "eastbound_top": LaneSpawn(LEFT_PANEL_WIDTH + 15, lane_y_top + lane_offset, Direction.EASTBOUND),
            "eastbound_bottom": LaneSpawn(LEFT_PANEL_WIDTH + 15, lane_y_bottom + lane_offset, Direction.EASTBOUND),
            "westbound_top": LaneSpawn(
                LEFT_PANEL_WIDTH + CENTER_WIDTH - 15,
                lane_y_top - lane_offset,
                Direction.WESTBOUND,
            ),
            "westbound_bottom": LaneSpawn(
                LEFT_PANEL_WIDTH + CENTER_WIDTH - 15,
                lane_y_bottom - lane_offset,
                Direction.WESTBOUND,
            ),
            # Vertical roads: each direction keeps to the right side of travel.
            "southbound_left": LaneSpawn(lane_x_left - lane_offset, 15, Direction.SOUTHBOUND),
            "southbound_right": LaneSpawn(lane_x_right - lane_offset, 15, Direction.SOUTHBOUND),
            "northbound_left": LaneSpawn(lane_x_left + lane_offset, WINDOW_HEIGHT - 15, Direction.NORTHBOUND),
            "northbound_right": LaneSpawn(lane_x_right + lane_offset, WINDOW_HEIGHT - 15, Direction.NORTHBOUND),
        }

    def _next_ambulance_time(self, t_now: float) -> float:
        return t_now + self.rng.uniform(12.0, 25.0)

    def _emit_event(self, kind: str, message: str, severity: str = "info") -> None:
        event = SimEvent(time_s=self.sim_time, kind=kind, message=message, severity=severity)
        self.events.appendleft(event)
        self._write_telemetry(
            {
                "type": "event",
                "kind": kind,
                "severity": severity,
                "message": message,
            }
        )

    def _write_telemetry(self, payload: Dict[str, object]) -> None:
        if self._telemetry_file is None:
            return
        envelope = {"time_s": round(self.sim_time, 3)}
        envelope.update(payload)
        self._telemetry_file.write(json.dumps(envelope, separators=(",", ":")) + "\n")
        self._telemetry_write_count += 1

    def _adjust_car_spawn_rate(self, delta: float) -> None:
        prev = self.car_spawn_rate
        self.car_spawn_rate = clamp(self.car_spawn_rate + delta, MIN_CAR_SPAWN_RATE, MAX_CAR_SPAWN_RATE)
        if abs(self.car_spawn_rate - prev) > 1e-6:
            self._emit_event("controls", f"car spawn rate {self.car_spawn_rate:.2f}/s")

    def _adjust_pedestrian_spawn_rate(self, delta: float) -> None:
        prev = self.pedestrian_spawn_rate
        self.pedestrian_spawn_rate = clamp(
            self.pedestrian_spawn_rate + delta,
            MIN_PEDESTRIAN_SPAWN_RATE,
            MAX_PEDESTRIAN_SPAWN_RATE,
        )
        if abs(self.pedestrian_spawn_rate - prev) > 1e-6:
            self._emit_event("controls", f"pedestrian spawn rate {self.pedestrian_spawn_rate:.2f}/s")

    def _set_manual_hour(self, hour: float) -> None:
        self.manual_time_mode = True
        self.manual_hour = hour % 24.0
        self.robot_hour = self.manual_hour
        self._emit_event("controls", f"manual hour {self.manual_hour:0.1f}")

    def _toggle_time_mode(self) -> None:
        self.manual_time_mode = not self.manual_time_mode
        if self.manual_time_mode:
            self.manual_hour = self.robot_hour % 24.0
        mode = "manual" if self.manual_time_mode else "auto"
        self._emit_event("controls", f"time mode {mode}")

    def _adjust_day_cycle_seconds(self, delta: float) -> None:
        prev = self.day_cycle_seconds
        self.day_cycle_seconds = clamp(
            self.day_cycle_seconds + delta,
            MIN_DAY_CYCLE_SECONDS,
            MAX_DAY_CYCLE_SECONDS,
        )
        if abs(prev - self.day_cycle_seconds) > 1e-6:
            self._emit_event("controls", f"day cycle {self.day_cycle_seconds:.0f}s")

    def _reset_runtime_controls(self) -> None:
        self.car_spawn_rate = SPAWN_PROBABILITY_PER_SECOND
        self.pedestrian_spawn_rate = PEDESTRIAN_SPAWN_PROBABILITY_PER_SECOND
        self.day_cycle_seconds = DAY_NIGHT_CYCLE_SECONDS
        self.manual_time_mode = False
        self.manual_hour = self.robot_hour
        self._emit_event("controls", "runtime controls reset")

    def _record_frame_telemetry(self, dt: float) -> None:
        self._frame_telemetry_timer += dt
        self._telemetry_flush_timer += dt

        if self._frame_telemetry_timer >= 0.25:
            self._frame_telemetry_timer -= 0.25
            ambulance = self._get_ambulance()
            cars = [v for v in self.vehicles if not v.is_ambulance]
            crossing = sum(1 for p in self.pedestrians if p.state == PedestrianState.CROSSING)
            waiting = sum(1 for p in self.pedestrians if p.state == PedestrianState.WAITING)
            self._write_telemetry(
                {
                    "type": "frame",
                    "ambulance_mode": self.ambulance_mode.value,
                    "ambulance_active": ambulance is not None,
                    "vehicle_count": len(cars),
                    "ped_crossing": crossing,
                    "ped_waiting": waiting,
                    "near_miss_total": self.near_miss_total,
                    "gas_ppm": round(self.metrics.gas_smooth, 2),
                    "noise_db": round(self.metrics.noise_smooth, 2),
                    "gas_alert": self.metrics.gas_alert,
                    "noise_alert": self.metrics.noise_alert,
                    "led_mode": self.robot_led_mode.value,
                    "hour": round(self.robot_hour, 2),
                    "manual_time_mode": self.manual_time_mode,
                    "car_spawn_rate": round(self.car_spawn_rate, 3),
                    "pedestrian_spawn_rate": round(self.pedestrian_spawn_rate, 3),
                    "day_cycle_seconds": round(self.day_cycle_seconds, 2),
                    "edge_queue": self.edge_metrics.queue_depth,
                    "edge_dropped": self.edge_metrics.dropped,
                    "edge_delivered": self.edge_metrics.delivered,
                    "edge_avg_latency_ms": round(self.edge_metrics.avg_latency_ms, 2),
                }
            )

        if self._telemetry_file is not None and (
            self._telemetry_flush_timer >= 1.2 or self._telemetry_write_count % 25 == 0
        ):
            self._telemetry_file.flush()
            self._telemetry_flush_timer = 0.0

    def _update_ambulance_mode(self) -> None:
        previous = self.ambulance_mode
        ambulance = self._get_ambulance()
        if ambulance is None:
            if previous in (AmbulanceMode.ACTIVE, AmbulanceMode.PREEMPTING):
                self.ambulance_mode = AmbulanceMode.RECOVERY
                self.ambulance_recovery_until = self.sim_time + 2.0
            elif previous == AmbulanceMode.RECOVERY and self.sim_time >= self.ambulance_recovery_until:
                self.ambulance_mode = AmbulanceMode.IDLE
            elif previous == AmbulanceMode.IDLE:
                self.ambulance_mode = AmbulanceMode.IDLE
        else:
            nearest = self._light_for_vehicle(ambulance)
            if nearest is None:
                self.ambulance_mode = AmbulanceMode.ACTIVE
            else:
                dist = self._distance_to_stop_line(ambulance, nearest)
                self.ambulance_mode = (
                    AmbulanceMode.PREEMPTING if dist < 130.0 else AmbulanceMode.ACTIVE
                )

        if previous != self.ambulance_mode:
            severity = "warn" if self.ambulance_mode == AmbulanceMode.PREEMPTING else "info"
            self._emit_event("ambulance", f"mode -> {self.ambulance_mode.value}", severity)

    def _spawn_pedestrians(self, dt: float) -> None:
        if not self.pedestrians_enabled:
            return
        if len(self.pedestrians) >= 18:
            return

        spawn_prob = clamp(self.pedestrian_spawn_rate * dt, 0.0, 0.35)
        if self.rng.random() >= spawn_prob:
            return

        light = self.rng.choice(self.intersections)
        axis = (
            PedestrianAxis.VERTICAL
            if self.rng.random() < 0.5
            else PedestrianAxis.HORIZONTAL
        )
        side = -1 if self.rng.random() < 0.5 else 1
        pedestrian = Pedestrian(
            ped_id=self.pedestrian_id_seq,
            intersection_id=light.intersection_id,
            axis=axis,
            side=side,
            progress=0.0,
            speed=self.rng.uniform(32.0, 50.0),
        )
        self.pedestrian_id_seq += 1
        self.pedestrians.append(pedestrian)

    def _pedestrian_position(self, pedestrian: Pedestrian) -> Tuple[float, float]:
        light = self.intersections[pedestrian.intersection_id]
        span = INTERSECTION_SIZE / 2 + 16
        t = clamp(pedestrian.progress, 0.0, 1.0)

        if pedestrian.axis == PedestrianAxis.VERTICAL:
            x = light.x + ROAD_WIDTH * 0.36
            if pedestrian.side < 0:
                y = (light.y - span) + 2.0 * span * t
            else:
                y = (light.y + span) - 2.0 * span * t
            return x, y

        y = light.y - ROAD_WIDTH * 0.36
        if pedestrian.side < 0:
            x = (light.x - span) + 2.0 * span * t
        else:
            x = (light.x + span) - 2.0 * span * t
        return x, y

    def _pedestrian_can_cross(self, pedestrian: Pedestrian) -> bool:
        light = self.intersections[pedestrian.intersection_id]
        if pedestrian.axis == PedestrianAxis.VERTICAL:
            signal_ok = light.state_ew == LightState.RED
        else:
            signal_ok = light.state_ns == LightState.RED

        if not signal_ok:
            return False

        ambulance = self._get_ambulance()
        if ambulance is None:
            return True

        px, py = self._pedestrian_position(pedestrian)
        return math.hypot(ambulance.x - px, ambulance.y - py) > 165.0

    def _is_near_vehicle(self, x: float, y: float, threshold: float) -> bool:
        for vehicle in self.vehicles:
            buffer = 6.0 if vehicle.is_ambulance else 3.0
            if math.hypot(vehicle.x - x, vehicle.y - y) <= threshold + buffer:
                return True
        return False

    def _update_pedestrians(self, dt: float) -> None:
        if not self.pedestrians_enabled:
            self.pedestrians = []
            return

        span = 2.0 * (INTERSECTION_SIZE / 2 + 16)
        ambulance = self._get_ambulance()

        remaining: List[Pedestrian] = []
        for pedestrian in self.pedestrians:
            pedestrian.near_miss_latch = max(0.0, pedestrian.near_miss_latch - dt)

            if pedestrian.state == PedestrianState.WAITING:
                pedestrian.wait_timer += dt
                if self._pedestrian_can_cross(pedestrian):
                    pedestrian.state = PedestrianState.CROSSING
                    pedestrian.wait_timer = 0.0
            else:
                speed_boost = 1.0
                if ambulance is not None:
                    px, py = self._pedestrian_position(pedestrian)
                    if math.hypot(ambulance.x - px, ambulance.y - py) < 185.0:
                        speed_boost = 1.35
                pedestrian.progress += (pedestrian.speed * speed_boost * dt) / span

                px, py = self._pedestrian_position(pedestrian)
                if self._is_near_vehicle(px, py, threshold=17.0) and pedestrian.near_miss_latch <= 0.0:
                    self.near_miss_total += 1
                    pedestrian.near_miss_latch = 1.15
                    self._emit_event("pedestrian", "near-miss detected", "warn")

            if pedestrian.progress < 1.0:
                remaining.append(pedestrian)

        self.pedestrians = remaining

    def _update_robot_led_state(self) -> None:
        previous = self.robot_led_mode
        if self.manual_time_mode:
            self.robot_hour = self.manual_hour % 24.0
        else:
            self.robot_hour = (self.sim_time / self.day_cycle_seconds * 24.0) % 24.0
        is_night = self.robot_hour >= 19.0 or self.robot_hour < 6.0
        crossing_count = sum(1 for p in self.pedestrians if p.state == PedestrianState.CROSSING)

        if not is_night:
            self.robot_led_mode = LedMode.OFF
        elif self.ambulance_event.active:
            self.robot_led_mode = LedMode.PULSE
        elif crossing_count > 0:
            self.robot_led_mode = LedMode.BRIGHT
        else:
            self.robot_led_mode = LedMode.DIM

        if previous != self.robot_led_mode and self.sim_time > 1.0:
            self._emit_event("robot_led", f"mode -> {self.robot_led_mode.value}")

    def _simulate_edge_pipeline(self, dt: float) -> None:
        if not self.edge_pipeline_enabled:
            self.edge_packets = []
            self.edge_metrics.queue_depth = 0
            return

        self.edge_emit_timer += dt
        while self.edge_emit_timer >= EDGE_PACKET_INTERVAL_SECONDS:
            self.edge_emit_timer -= EDGE_PACKET_INTERVAL_SECONDS
            self._enqueue_edge_packet()

        self._deliver_edge_packets()

    def _enqueue_edge_packet(self) -> None:
        queue_penalty = 7.5 * len(self.edge_packets)
        jitter = self.rng.uniform(-18.0, 22.0)
        latency_ms = clamp(68.0 + queue_penalty + jitter, 18.0, 420.0)
        drop_prob = clamp(0.012 + 0.007 * len(self.edge_packets), 0.012, 0.34)

        if self.rng.random() < drop_prob:
            self.edge_metrics.dropped += 1
            if self.sim_time >= self.edge_warn_cooldown_until:
                self._emit_event("edge", "packet dropped", "warn")
                self.edge_warn_cooldown_until = self.sim_time + 2.0
            self.edge_metrics.queue_depth = len(self.edge_packets)
            return

        packet = EdgePacket(
            seq=self.edge_packet_seq,
            created_at=self.sim_time,
            deliver_at=self.sim_time + latency_ms / 1000.0,
            latency_ms=latency_ms,
        )
        self.edge_packet_seq += 1
        self.edge_packets.append(packet)

        self.edge_metrics.queue_depth = len(self.edge_packets)
        self.edge_metrics.queue_peak = max(self.edge_metrics.queue_peak, self.edge_metrics.queue_depth)

    def _deliver_edge_packets(self) -> None:
        if not self.edge_packets:
            return

        kept: List[EdgePacket] = []
        for packet in self.edge_packets:
            if packet.deliver_at > self.sim_time:
                kept.append(packet)
                continue

            observed_ms = max(0.0, (self.sim_time - packet.created_at) * 1000.0)
            self.edge_metrics.delivered += 1
            self.edge_metrics.last_latency_ms = observed_ms
            if self.edge_metrics.delivered == 1:
                self.edge_metrics.avg_latency_ms = observed_ms
            else:
                self.edge_metrics.avg_latency_ms += 0.22 * (
                    observed_ms - self.edge_metrics.avg_latency_ms
                )

            if observed_ms > 170.0 and self.sim_time >= self.edge_warn_cooldown_until:
                self._emit_event("edge", f"high latency {observed_ms:0.0f} ms", "warn")
                self.edge_warn_cooldown_until = self.sim_time + 2.0

        self.edge_packets = kept
        self.edge_metrics.queue_depth = len(self.edge_packets)

    def run(self) -> None:
        try:
            while self.running:
                dt = self.clock.tick(self.fps) / 1000.0
                self.sim_time += dt

                self._handle_events()
                self._update(dt)
                self._render()

                if self.max_seconds > 0 and self.sim_time >= self.max_seconds:
                    self.running = False
        finally:
            if self._telemetry_file is not None:
                self._write_telemetry({"type": "run_end", "time_s": round(self.sim_time, 3)})
                self._telemetry_file.flush()
                self._telemetry_file.close()
            pygame.quit()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_RIGHT:
                    self._spawn_manual_ambulance(["eastbound_top", "eastbound_bottom"], "right")
                elif event.key == pygame.K_LEFT:
                    self._spawn_manual_ambulance(["westbound_top", "westbound_bottom"], "left")
                elif event.key == pygame.K_UP:
                    self._spawn_manual_ambulance(["northbound_left", "northbound_right"], "up")
                elif event.key == pygame.K_DOWN:
                    self._spawn_manual_ambulance(["southbound_left", "southbound_right"], "down")
                elif event.key == pygame.K_a:
                    self._spawn_manual_ambulance(list(self.spawn_bases.keys()), "any")
                elif event.key == pygame.K_q:
                    self._adjust_car_spawn_rate(+0.25)
                elif event.key == pygame.K_w:
                    self._adjust_car_spawn_rate(-0.25)
                elif event.key == pygame.K_e:
                    self._adjust_pedestrian_spawn_rate(+0.12)
                elif event.key == pygame.K_r:
                    self._adjust_pedestrian_spawn_rate(-0.12)
                elif event.key == pygame.K_LEFTBRACKET:
                    base = self.manual_hour if self.manual_time_mode else self.robot_hour
                    self._set_manual_hour(base - 1.0)
                elif event.key == pygame.K_RIGHTBRACKET:
                    base = self.manual_hour if self.manual_time_mode else self.robot_hour
                    self._set_manual_hour(base + 1.0)
                elif event.key == pygame.K_t:
                    self._toggle_time_mode()
                elif event.key == pygame.K_d:
                    self._set_manual_hour(12.0)
                elif event.key == pygame.K_n:
                    self._set_manual_hour(22.0)
                elif event.key == pygame.K_z:
                    self._adjust_day_cycle_seconds(-15.0)
                elif event.key == pygame.K_x:
                    self._adjust_day_cycle_seconds(+15.0)
                elif event.key == pygame.K_0:
                    self._reset_runtime_controls()

    def _update(self, dt: float) -> None:
        for light in self.intersections:
            light.override_ns_green = False
            light.override_ew_green = False

        self._spawn_ambulance_if_needed()
        self._apply_ambulance_override()
        self._update_ambulance_mode()

        for light in self.intersections:
            light.update(self.sim_time)

        self._spawn_regular_vehicles(dt)
        self._update_vehicle_motion(dt)
        self._spawn_pedestrians(dt)
        self._update_pedestrians(dt)
        self._cleanup_vehicles()
        self._update_metrics(dt)
        self._update_alerts()
        self._update_robot_led_state()
        self._simulate_edge_pipeline(dt)
        self._record_frame_telemetry(dt)

    def _spawn_regular_vehicles(self, dt: float) -> None:
        spawn_prob = clamp(self.car_spawn_rate * dt, 0.0, 0.75)
        for lane_key, lane in self.spawn_bases.items():
            if self.ambulance_event.active and lane_key == self.ambulance_event.lane_key:
                # Keep lane available while ambulance is active.
                continue
            if self.rng.random() < spawn_prob and self._lane_spawn_is_clear(lane_key):
                vehicle = Vehicle(
                    lane_key=lane_key,
                    x=lane.x,
                    y=lane.y,
                    speed=0.0,
                    desired_speed=self.rng.uniform(65.0, 100.0),
                    direction=lane.direction,
                )
                self.vehicles.append(vehicle)

    def _lane_spawn_is_clear(self, lane_key: str, minimum_gap: float = 90.0) -> bool:
        lane = self.spawn_bases[lane_key]
        lane_vehicles = [v for v in self.vehicles if v.lane_key == lane_key]
        if not lane_vehicles:
            return True
        for v in lane_vehicles:
            if self._distance_from_spawn(v, lane) < minimum_gap:
                return False
        return True

    def _distance_from_spawn(self, vehicle: Vehicle, lane: LaneSpawn) -> float:
        if lane.direction == Direction.EASTBOUND:
            return vehicle.x - lane.x
        if lane.direction == Direction.WESTBOUND:
            return lane.x - vehicle.x
        if lane.direction == Direction.SOUTHBOUND:
            return vehicle.y - lane.y
        return lane.y - vehicle.y

    def _spawn_ambulance_if_needed(self) -> None:
        if self.ambulance_event.active:
            return
        if self.sim_time < self.ambulance_event.next_spawn_time:
            return

        lane_key = self.rng.choice(list(self.spawn_bases.keys()))
        if not self._spawn_ambulance_on_lane(lane_key, source="auto"):
            self.ambulance_event.next_spawn_time = self.sim_time + 1.5

    def _spawn_ambulance_on_lane(self, lane_key: str, source: str) -> bool:
        if self.ambulance_event.active:
            return False
        if lane_key not in self.spawn_bases:
            return False
        if not self._lane_spawn_is_clear(lane_key, minimum_gap=130.0):
            return False

        lane = self.spawn_bases[lane_key]
        ambulance = Vehicle(
            lane_key=lane_key,
            x=lane.x,
            y=lane.y,
            speed=95.0,
            desired_speed=132.0,
            direction=lane.direction,
            is_ambulance=True,
        )

        self.vehicles.append(ambulance)
        self.ambulance_event.active = True
        self.ambulance_event.lane_key = lane_key
        self.ambulance_event.next_spawn_time = self._next_ambulance_time(self.sim_time)
        self._emit_event("ambulance", f"{source} spawn on {lane_key}", "warn")
        return True

    def _spawn_manual_ambulance(self, preferred_lanes: List[str], key_name: str) -> None:
        if self.ambulance_event.active:
            self._emit_event("ambulance", "manual spawn ignored (already active)")
            return

        ordered = list(preferred_lanes)
        self.rng.shuffle(ordered)
        for lane_key in ordered:
            if self._spawn_ambulance_on_lane(lane_key, source=f"manual-{key_name}"):
                return

        # If all lanes are blocked, clear one nearby non-ambulance vehicle and force spawn.
        for lane_key in ordered:
            if self._clear_lane_for_manual_spawn(lane_key, minimum_gap=130.0):
                if self._spawn_ambulance_on_lane(lane_key, source=f"manual-{key_name}-forced"):
                    return

        self._emit_event("ambulance", f"manual spawn blocked ({key_name})", "warn")

    def _clear_lane_for_manual_spawn(self, lane_key: str, minimum_gap: float) -> bool:
        lane = self.spawn_bases.get(lane_key)
        if lane is None:
            return False

        blockers: List[Tuple[float, Vehicle]] = []
        for vehicle in self.vehicles:
            if vehicle.is_ambulance or vehicle.lane_key != lane_key:
                continue
            dist = self._distance_from_spawn(vehicle, lane)
            if -5.0 <= dist < minimum_gap:
                blockers.append((dist, vehicle))

        if not blockers:
            return False

        blockers.sort(key=lambda item: item[0])
        to_remove = blockers[0][1]
        self.vehicles.remove(to_remove)
        self._emit_event("ambulance", f"cleared lane {lane_key} for manual spawn")
        return True

    def _apply_ambulance_override(self) -> None:
        ambulance = self._get_ambulance()
        if ambulance is None:
            self.ambulance_event.active = False
            self.ambulance_event.lane_key = ""
            return

        # Give priority only to intersections on the ambulance route corridor.
        targeted = False
        for light in self.intersections:
            if not self._light_on_route(ambulance, light):
                continue
            targeted = True
            if ambulance.direction in (Direction.EASTBOUND, Direction.WESTBOUND):
                light.override_ew_green = True
            else:
                light.override_ns_green = True

        if not targeted:
            nearest = self._light_for_vehicle(ambulance)
            if nearest is None:
                return
            if ambulance.direction in (Direction.EASTBOUND, Direction.WESTBOUND):
                nearest.override_ew_green = True
            else:
                nearest.override_ns_green = True

    def _light_on_route(self, vehicle: Vehicle, light: TrafficLight, lookahead: float = 360.0) -> bool:
        corridor_tolerance = ROAD_WIDTH * 1.2
        behind_margin = 35.0

        if vehicle.direction == Direction.EASTBOUND:
            return (
                abs(light.y - vehicle.y) <= corridor_tolerance
                and -behind_margin <= (light.x - vehicle.x) <= lookahead
            )
        if vehicle.direction == Direction.WESTBOUND:
            return (
                abs(light.y - vehicle.y) <= corridor_tolerance
                and -behind_margin <= (vehicle.x - light.x) <= lookahead
            )
        if vehicle.direction == Direction.SOUTHBOUND:
            return (
                abs(light.x - vehicle.x) <= corridor_tolerance
                and -behind_margin <= (light.y - vehicle.y) <= lookahead
            )
        return (
            abs(light.x - vehicle.x) <= corridor_tolerance
            and -behind_margin <= (vehicle.y - light.y) <= lookahead
        )

    def _light_for_vehicle(self, vehicle: Vehicle) -> TrafficLight | None:
        closest = None
        best_dist = 9e9
        corridor_tolerance = ROAD_WIDTH * 1.2

        for light in self.intersections:
            if vehicle.direction == Direction.EASTBOUND and light.x > vehicle.x:
                if abs(light.y - vehicle.y) > corridor_tolerance:
                    continue
                d = light.x - vehicle.x
            elif vehicle.direction == Direction.WESTBOUND and light.x < vehicle.x:
                if abs(light.y - vehicle.y) > corridor_tolerance:
                    continue
                d = vehicle.x - light.x
            elif vehicle.direction == Direction.SOUTHBOUND and light.y > vehicle.y:
                if abs(light.x - vehicle.x) > corridor_tolerance:
                    continue
                d = light.y - vehicle.y
            elif vehicle.direction == Direction.NORTHBOUND and light.y < vehicle.y:
                if abs(light.x - vehicle.x) > corridor_tolerance:
                    continue
                d = vehicle.y - light.y
            else:
                continue

            if d < best_dist:
                best_dist = d
                closest = light

        return closest

    def _light_state_for_direction(self, light: TrafficLight, direction: Direction) -> LightState:
        if direction in (Direction.EASTBOUND, Direction.WESTBOUND):
            return light.state_ew
        return light.state_ns

    def _crosswalk_blocked_for_vehicle(self, vehicle: Vehicle, light: TrafficLight) -> bool:
        if not self.pedestrians_enabled:
            return False

        for pedestrian in self.pedestrians:
            if pedestrian.state != PedestrianState.CROSSING:
                continue
            if pedestrian.intersection_id != light.intersection_id:
                continue

            # EW vehicles conflict with vertical crossing flow; NS with horizontal.
            if vehicle.direction in (Direction.EASTBOUND, Direction.WESTBOUND):
                if pedestrian.axis != PedestrianAxis.VERTICAL:
                    continue
            else:
                if pedestrian.axis != PedestrianAxis.HORIZONTAL:
                    continue

            if 0.08 <= pedestrian.progress <= 0.92:
                return True

        return False

    def _update_vehicle_motion(self, dt: float) -> None:
        for lane_key in self.spawn_bases:
            lane_vehicles = [v for v in self.vehicles if v.lane_key == lane_key]
            lane_vehicles.sort(key=self._progress_key, reverse=True)

            for i, vehicle in enumerate(lane_vehicles):
                vehicle.is_waiting = False

                target_speed = vehicle.desired_speed
                front = lane_vehicles[i - 1] if i > 0 else None
                if front is not None:
                    gap = self._gap_to_front(vehicle, front)
                    safe_gap = 16.0 + 0.22 * vehicle.speed
                    if gap < safe_gap:
                        target_speed = min(target_speed, max(0.0, front.speed * 0.78))
                        if target_speed < 8.0:
                            vehicle.is_waiting = True

                light = self._light_for_vehicle(vehicle)
                if light is not None:
                    dist_to_stop = self._distance_to_stop_line(vehicle, light)
                    if dist_to_stop < 80.0:
                        state = self._light_state_for_direction(light, vehicle.direction)
                        if state in (LightState.RED, LightState.YELLOW) and not vehicle.is_ambulance:
                            target_speed = min(target_speed, max(0.0, dist_to_stop * 1.3))
                            if target_speed < 8.0:
                                vehicle.is_waiting = True

                    if (
                        dist_to_stop < 95.0
                        and not vehicle.is_ambulance
                        and self._crosswalk_blocked_for_vehicle(vehicle, light)
                    ):
                        target_speed = min(target_speed, max(0.0, dist_to_stop * 1.1))
                        if target_speed < 8.0:
                            vehicle.is_waiting = True

                accel = 95.0 if vehicle.is_ambulance else 62.0
                decel = 120.0
                if vehicle.speed < target_speed:
                    vehicle.speed = min(vehicle.speed + accel * dt, target_speed)
                else:
                    vehicle.speed = max(vehicle.speed - decel * dt, target_speed)

                self._move_vehicle(vehicle, dt)

    def _progress_key(self, vehicle: Vehicle) -> float:
        if vehicle.direction == Direction.EASTBOUND:
            return vehicle.x
        if vehicle.direction == Direction.WESTBOUND:
            return -vehicle.x
        if vehicle.direction == Direction.SOUTHBOUND:
            return vehicle.y
        return -vehicle.y

    def _vehicle_length(self, vehicle: Vehicle) -> float:
        return float(AMBULANCE_LENGTH if vehicle.is_ambulance else CAR_LENGTH)

    def _gap_to_front(self, current: Vehicle, front: Vehicle) -> float:
        spacing = (self._vehicle_length(current) + self._vehicle_length(front)) / 2.0
        if current.direction == Direction.EASTBOUND:
            return front.x - current.x - spacing
        if current.direction == Direction.WESTBOUND:
            return current.x - front.x - spacing
        if current.direction == Direction.SOUTHBOUND:
            return front.y - current.y - spacing
        return current.y - front.y - spacing

    def _distance_to_stop_line(self, vehicle: Vehicle, light: TrafficLight) -> float:
        stop_offset = INTERSECTION_SIZE / 2 + 10
        half_len = self._vehicle_length(vehicle) / 2.0
        if vehicle.direction == Direction.EASTBOUND:
            return (light.x - stop_offset) - (vehicle.x + half_len)
        if vehicle.direction == Direction.WESTBOUND:
            return (vehicle.x - half_len) - (light.x + stop_offset)
        if vehicle.direction == Direction.SOUTHBOUND:
            return (light.y - stop_offset) - (vehicle.y + half_len)
        return (vehicle.y - half_len) - (light.y + stop_offset)

    def _move_vehicle(self, vehicle: Vehicle, dt: float) -> None:
        if vehicle.direction == Direction.EASTBOUND:
            vehicle.x += vehicle.speed * dt
        elif vehicle.direction == Direction.WESTBOUND:
            vehicle.x -= vehicle.speed * dt
        elif vehicle.direction == Direction.SOUTHBOUND:
            vehicle.y += vehicle.speed * dt
        else:
            vehicle.y -= vehicle.speed * dt

    def _cleanup_vehicles(self) -> None:
        kept = []
        had_active_ambulance = self.ambulance_event.active
        ambulance_still_present = False
        for vehicle in self.vehicles:
            in_bounds = (
                LEFT_PANEL_WIDTH - 50 <= vehicle.x <= LEFT_PANEL_WIDTH + CENTER_WIDTH + 50
                and -50 <= vehicle.y <= WINDOW_HEIGHT + 50
            )
            if in_bounds:
                kept.append(vehicle)
                if vehicle.is_ambulance:
                    ambulance_still_present = True

        self.vehicles = kept
        if not ambulance_still_present:
            self.ambulance_event.active = False
            self.ambulance_event.lane_key = ""
            if had_active_ambulance:
                self._emit_event("ambulance", "cleared simulation bounds")

    def _get_ambulance(self) -> Vehicle | None:
        for vehicle in self.vehicles:
            if vehicle.is_ambulance:
                return vehicle
        return None

    def _update_metrics(self, dt: float) -> None:
        normal_vehicles = [v for v in self.vehicles if not v.is_ambulance]
        moving = sum(1 for v in normal_vehicles if v.speed > 8.0)
        waiting = sum(1 for v in normal_vehicles if v.is_waiting)
        has_ambulance = self._get_ambulance() is not None
        crossing_pedestrians = sum(
            1 for p in self.pedestrians if p.state == PedestrianState.CROSSING
        )

        traffic_intensity = len(normal_vehicles)
        avg_speed = 0.0
        if traffic_intensity > 0:
            avg_speed = sum(v.speed for v in normal_vehicles) / traffic_intensity

        congestion_factor = clamp((60.0 - avg_speed) / 60.0, 0.0, 1.5)

        # Intermittent hotspot increases represent localized gas buildup zones.
        self.gas_hotspot_strength = max(0.0, self.gas_hotspot_strength - 2.6 * dt)
        if self.rng.random() < 0.045 * dt:
            self.gas_hotspot_strength = self.rng.uniform(8.0, 18.0)
            self._emit_event("gas", "hotspot event")

        gas = (
            20.0
            + 0.55 * moving
            + 2.9 * waiting
            + 12.0 * congestion_factor
            + 0.7 * crossing_pedestrians
            + self.gas_hotspot_strength
            + self.rng.uniform(-0.9, 0.9)
        )
        if has_ambulance:
            gas += 4.0

        noise = (
            46.0
            + 0.5 * moving
            + 0.25 * waiting
            + 0.12 * max(0.0, avg_speed - 65.0)
            + self.rng.uniform(-1.2, 1.2)
        )
        if has_ambulance:
            # Siren sweep effect while ambulance is present.
            sweep = 10.0 + 8.0 * (0.5 + 0.5 * math.sin(self.sim_time * 8.0))
            noise += sweep

        self.metrics.gas_raw = clamp(gas, 0.0, 120.0)
        self.metrics.noise_raw = clamp(noise, 0.0, 120.0)

        alpha = clamp(1.0 - math.exp(-3.0 * dt), 0.05, 0.45)
        if self.sim_time < 0.5 and self.metrics.gas_smooth == 0.0 and self.metrics.noise_smooth == 0.0:
            self.metrics.gas_smooth = self.metrics.gas_raw
            self.metrics.noise_smooth = self.metrics.noise_raw
        self.metrics.gas_smooth += alpha * (self.metrics.gas_raw - self.metrics.gas_smooth)
        self.metrics.noise_smooth += alpha * (self.metrics.noise_raw - self.metrics.noise_smooth)

    def _update_alerts(self) -> None:
        previous_gas = self.metrics.gas_alert
        previous_noise = self.metrics.noise_alert
        gas_on = previous_gas
        noise_on = previous_noise

        if gas_on:
            if self.metrics.gas_smooth <= self.gas_threshold - 3.0:
                gas_on = False
        elif self.metrics.gas_smooth >= self.gas_threshold:
            gas_on = True

        if noise_on:
            if self.metrics.noise_smooth <= self.noise_threshold - 3.0:
                noise_on = False
        elif self.metrics.noise_smooth >= self.noise_threshold:
            noise_on = True

        self.metrics.gas_alert = gas_on
        self.metrics.noise_alert = noise_on

        if gas_on != previous_gas:
            self._emit_event("gas", "alert ON" if gas_on else "alert OFF", "warn" if gas_on else "info")
        if noise_on != previous_noise:
            self._emit_event(
                "noise",
                "alert ON" if noise_on else "alert OFF",
                "warn" if noise_on else "info",
            )

    def _render(self) -> None:
        self.screen.fill((14, 18, 24))

        self._draw_panels()
        self._draw_city_scene()
        self._draw_panel_content()

        pygame.display.flip()

    def _draw_panels(self) -> None:
        panel_bg = (22, 29, 40)
        alert_bg = (74, 22, 18)

        left_color = panel_bg
        right_color = alert_bg if (self.metrics.gas_alert or self.metrics.noise_alert) else panel_bg

        pygame.draw.rect(self.screen, left_color, self.left_panel_rect)
        pygame.draw.rect(self.screen, right_color, self.right_panel_rect)

        pygame.draw.line(self.screen, (70, 84, 104), (LEFT_PANEL_WIDTH, 0), (LEFT_PANEL_WIDTH, WINDOW_HEIGHT), 2)
        pygame.draw.line(
            self.screen,
            (70, 84, 104),
            (WINDOW_WIDTH - RIGHT_PANEL_WIDTH, 0),
            (WINDOW_WIDTH - RIGHT_PANEL_WIDTH, WINDOW_HEIGHT),
            2,
        )

    def _draw_city_scene(self) -> None:
        center = self.center_rect

        pygame.draw.rect(self.screen, (32, 37, 44), center)

        # Horizontal and vertical arterial roads.
        mid_x = LEFT_PANEL_WIDTH + CENTER_WIDTH // 2
        mid_y = WINDOW_HEIGHT // 2

        pygame.draw.rect(
            self.screen,
            (60, 64, 72),
            pygame.Rect(LEFT_PANEL_WIDTH, mid_y - 120, CENTER_WIDTH, ROAD_WIDTH),
        )
        pygame.draw.rect(
            self.screen,
            (60, 64, 72),
            pygame.Rect(LEFT_PANEL_WIDTH, mid_y + 60, CENTER_WIDTH, ROAD_WIDTH),
        )
        pygame.draw.rect(
            self.screen,
            (60, 64, 72),
            pygame.Rect(mid_x - 160, 0, ROAD_WIDTH, WINDOW_HEIGHT),
        )
        pygame.draw.rect(
            self.screen,
            (60, 64, 72),
            pygame.Rect(mid_x + 100, 0, ROAD_WIDTH, WINDOW_HEIGHT),
        )

        self._draw_lane_markings(mid_x, mid_y)

        for light in self.intersections:
            self._draw_intersection(light)

        self._draw_robot_camera_led()

        for pedestrian in self.pedestrians:
            self._draw_pedestrian(pedestrian)

        for vehicle in self.vehicles:
            self._draw_vehicle(vehicle)

        ambulance = self._get_ambulance()
        if ambulance is not None:
            self._draw_ambulance_locator(ambulance)

    def _draw_lane_markings(self, mid_x: int, mid_y: int) -> None:
        dash_color = (188, 188, 156)

        for x in range(LEFT_PANEL_WIDTH + 10, LEFT_PANEL_WIDTH + CENTER_WIDTH - 10, 26):
            pygame.draw.line(self.screen, dash_color, (x, mid_y - 93), (x + 14, mid_y - 93), 2)
            pygame.draw.line(self.screen, dash_color, (x, mid_y + 87), (x + 14, mid_y + 87), 2)

        for y in range(10, WINDOW_HEIGHT - 10, 26):
            pygame.draw.line(self.screen, dash_color, (mid_x - 133, y), (mid_x - 133, y + 14), 2)
            pygame.draw.line(self.screen, dash_color, (mid_x + 127, y), (mid_x + 127, y + 14), 2)

    def _draw_intersection(self, light: TrafficLight) -> None:
        half = INTERSECTION_SIZE // 2
        rect = pygame.Rect(int(light.x - half), int(light.y - half), INTERSECTION_SIZE, INTERSECTION_SIZE)
        pygame.draw.rect(self.screen, (74, 79, 88), rect)
        pygame.draw.rect(self.screen, (114, 118, 130), rect, 2)

        stripe_color = (214, 220, 228)
        for i in range(-3, 4):
            wx = int(light.x + i * 10)
            wy = int(light.y + i * 10)
            pygame.draw.line(
                self.screen,
                stripe_color,
                (wx, int(light.y - half - 10)),
                (wx, int(light.y - half + 10)),
                2,
            )
            pygame.draw.line(
                self.screen,
                stripe_color,
                (wx, int(light.y + half - 10)),
                (wx, int(light.y + half + 10)),
                2,
            )
            pygame.draw.line(
                self.screen,
                stripe_color,
                (int(light.x - half - 10), wy),
                (int(light.x - half + 10), wy),
                2,
            )
            pygame.draw.line(
                self.screen,
                stripe_color,
                (int(light.x + half - 10), wy),
                (int(light.x + half + 10), wy),
                2,
            )

        ew_color = self._light_color(light.state_ew)
        ns_color = self._light_color(light.state_ns)

        pygame.draw.circle(self.screen, ew_color, (int(light.x - 28), int(light.y)), 12)
        pygame.draw.circle(self.screen, ew_color, (int(light.x + 28), int(light.y)), 12)
        pygame.draw.circle(self.screen, ns_color, (int(light.x), int(light.y - 28)), 12)
        pygame.draw.circle(self.screen, ns_color, (int(light.x), int(light.y + 28)), 12)

        self._blit_text("EW", self.font_small, (223, 228, 236), int(light.x - 16), int(light.y + 40))
        self._blit_text("NS", self.font_small, (223, 228, 236), int(light.x - 10), int(light.y - 56))

    def _draw_robot_camera_led(self) -> None:
        x = int(LEFT_PANEL_WIDTH + CENTER_WIDTH / 2)
        y = int(WINDOW_HEIGHT / 2)

        alpha = 0
        radius = 0
        color = (255, 239, 176)
        if self.robot_led_mode == LedMode.DIM:
            alpha = 28
            radius = 92
        elif self.robot_led_mode == LedMode.BRIGHT:
            alpha = 42
            radius = 122
        elif self.robot_led_mode == LedMode.PULSE:
            pulse = 0.5 + 0.5 * math.sin(self.sim_time * 8.8)
            alpha = int(42 + 30 * pulse)
            radius = int(118 + 22 * pulse)
            color = (255, 213, 110)

        if alpha > 0 and radius > 0:
            glow = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                glow,
                (color[0], color[1], color[2], int(alpha * 0.28)),
                (radius, radius),
                radius,
            )
            pygame.draw.circle(
                glow,
                (color[0], color[1], color[2], int(alpha * 0.4)),
                (radius, radius),
                int(radius * 0.7),
            )
            pygame.draw.circle(
                glow,
                (color[0], color[1], color[2], int(alpha * 0.58)),
                (radius, radius),
                int(radius * 0.42),
            )
            self.screen.blit(glow, (x - radius, y - radius))

        body_rect = pygame.Rect(x - 14, y - 10, 28, 20)
        pygame.draw.rect(self.screen, (174, 189, 205), body_rect, border_radius=5)
        pygame.draw.rect(self.screen, (53, 69, 86), body_rect, 2, border_radius=5)
        pygame.draw.circle(self.screen, (40, 50, 64), (x - 6, y), 4)
        pygame.draw.circle(self.screen, (40, 50, 64), (x + 6, y), 4)

    def _draw_pedestrian(self, pedestrian: Pedestrian) -> None:
        px, py = self._pedestrian_position(pedestrian)
        cx = int(px)
        cy = int(py)

        if pedestrian.near_miss_latch > 0.0:
            color = (255, 130, 130)
        elif pedestrian.state == PedestrianState.CROSSING:
            color = (132, 255, 190)
        else:
            color = (255, 223, 150)

        pygame.draw.circle(self.screen, (18, 26, 35), (cx, cy), 8)
        pygame.draw.circle(self.screen, color, (cx, cy - 4), 3)
        pygame.draw.line(self.screen, color, (cx, cy - 1), (cx, cy + 5), 2)
        pygame.draw.line(self.screen, color, (cx - 3, cy + 2), (cx + 3, cy + 2), 2)
        pygame.draw.line(self.screen, color, (cx, cy + 5), (cx - 3, cy + 8), 2)
        pygame.draw.line(self.screen, color, (cx, cy + 5), (cx + 3, cy + 8), 2)

    def _light_color(self, state: LightState) -> Color:
        if state == LightState.GREEN:
            return (76, 200, 106)
        if state == LightState.YELLOW:
            return (235, 193, 82)
        return (208, 78, 78)

    def _draw_vehicle(self, vehicle: Vehicle) -> None:
        if vehicle.is_ambulance:
            base_color = (236, 238, 244)
            accent = (220, 30, 30)
        else:
            base_color = (70, 145, 255)
            accent = (46, 63, 84)

        length = AMBULANCE_LENGTH if vehicle.is_ambulance else CAR_LENGTH
        width = AMBULANCE_WIDTH if vehicle.is_ambulance else CAR_WIDTH

        if vehicle.direction in (Direction.EASTBOUND, Direction.WESTBOUND):
            rect = pygame.Rect(int(vehicle.x - length / 2), int(vehicle.y - width / 2), length, width)
        else:
            rect = pygame.Rect(int(vehicle.x - width / 2), int(vehicle.y - length / 2), width, length)

        pygame.draw.rect(self.screen, base_color, rect, border_radius=3)
        pygame.draw.rect(self.screen, accent, rect, 2, border_radius=3)

        if vehicle.is_ambulance:
            if rect.width >= rect.height:
                stripe_rect = pygame.Rect(rect.x + 3, rect.centery - 2, rect.width - 6, 4)
                lightbar = pygame.Rect(rect.centerx - 7, rect.y - 4, 14, 4)
            else:
                stripe_rect = pygame.Rect(rect.centerx - 2, rect.y + 3, 4, rect.height - 6)
                lightbar = pygame.Rect(rect.x - 4, rect.centery - 7, 4, 14)

            pygame.draw.rect(self.screen, (210, 46, 46), stripe_rect, border_radius=2)

            pulse = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(self.sim_time * 16.0))
            flash_red = (255, int(76 + 110 * pulse), int(76 + 110 * pulse))
            flash_blue = (int(70 + 90 * pulse), int(150 + 90 * pulse), 255)
            if (int(self.sim_time * 9.0) % 2) == 0:
                left_color = flash_red
                right_color = flash_blue
            else:
                left_color = flash_blue
                right_color = flash_red

            if rect.width >= rect.height:
                left_light = pygame.Rect(lightbar.x, lightbar.y, lightbar.width // 2, lightbar.height)
                right_light = pygame.Rect(
                    lightbar.x + lightbar.width // 2,
                    lightbar.y,
                    lightbar.width - lightbar.width // 2,
                    lightbar.height,
                )
            else:
                left_light = pygame.Rect(lightbar.x, lightbar.y, lightbar.width, lightbar.height // 2)
                right_light = pygame.Rect(
                    lightbar.x,
                    lightbar.y + lightbar.height // 2,
                    lightbar.width,
                    lightbar.height - lightbar.height // 2,
                )

            pygame.draw.rect(self.screen, left_color, left_light, border_radius=2)
            pygame.draw.rect(self.screen, right_color, right_light, border_radius=2)
            pygame.draw.rect(self.screen, (34, 34, 34), lightbar, 1, border_radius=2)

            ring_radius = max(rect.width, rect.height) // 2 + 5
            ring_color = (255, int(90 + 120 * pulse), int(90 + 120 * pulse))
            pygame.draw.circle(self.screen, ring_color, rect.center, ring_radius, 1)

            label = self.font_small.render("AMB", True, (24, 30, 38))
            label_rect = label.get_rect(center=rect.center)
            self.screen.blit(label, label_rect)

    def _draw_ambulance_locator(self, ambulance: Vehicle) -> None:
        x = int(ambulance.x)
        y = int(ambulance.y)
        pulse = 0.5 + 0.5 * math.sin(self.sim_time * 7.0)
        radius = int(14 + 4 * pulse)
        color = (255, int(190 + 60 * pulse), 92)
        pygame.draw.circle(self.screen, color, (x, y), radius, 2)

        tag = self.font_small.render("AMBULANCE", True, (255, 238, 184))
        tag_bg = pygame.Rect(x - 42, y - 24, 84, 12)
        pygame.draw.rect(self.screen, (35, 41, 51), tag_bg, border_radius=3)
        self.screen.blit(tag, tag.get_rect(center=tag_bg.center))

    def _draw_panel_content(self) -> None:
        self._draw_left_panel_content()
        self._draw_right_panel_content()

    def _draw_left_panel_content(self) -> None:
        x = 20
        y = 18

        self._blit_text("CITY CONTROL", self.font_title, (225, 232, 243), x, y)
        y += 42

        total_cars = len([v for v in self.vehicles if not v.is_ambulance])
        avg_speed = 0.0
        if total_cars > 0:
            avg_speed = sum(v.speed for v in self.vehicles if not v.is_ambulance) / total_cars

        waiting = len([v for v in self.vehicles if v.is_waiting and not v.is_ambulance])

        self._blit_text("Traffic", self.font_header, (154, 208, 255), x, y)
        y += 30
        self._blit_text(f"Time: {self.sim_time:5.1f} s", self.font_body, (220, 226, 233), x, y)
        y += 24
        self._blit_text(f"Vehicles: {total_cars:3d}", self.font_body, (220, 226, 233), x, y)
        y += 24
        self._blit_text(f"Avg speed: {avg_speed:5.1f} px/s", self.font_body, (220, 226, 233), x, y)
        y += 24
        self._blit_text(f"Queueing: {waiting:3d}", self.font_body, (220, 226, 233), x, y)
        y += 22
        self._blit_text(
            f"Cars freq: {self.car_spawn_rate:4.2f}/s",
            self.font_small,
            (198, 219, 244),
            x,
            y,
        )
        y += 18

        ped_waiting = sum(1 for p in self.pedestrians if p.state == PedestrianState.WAITING)
        ped_crossing = sum(1 for p in self.pedestrians if p.state == PedestrianState.CROSSING)
        self._blit_text("Pedestrians", self.font_header, (171, 238, 181), x, y)
        y += 28
        self._blit_text(f"Waiting:  {ped_waiting:3d}", self.font_small, (220, 226, 233), x, y)
        y += 20
        self._blit_text(f"Crossing: {ped_crossing:3d}", self.font_small, (220, 226, 233), x, y)
        y += 20
        self._blit_text(
            f"Peds freq: {self.pedestrian_spawn_rate:4.2f}/s",
            self.font_small,
            (198, 219, 244),
            x,
            y,
        )
        y += 18
        self._blit_text(f"Near miss: {self.near_miss_total:3d}", self.font_small, (232, 172, 156), x, y)
        y += 26

        self._blit_text("Intersections", self.font_header, (154, 208, 255), x, y)
        y += 28
        for light in self.intersections:
            state_txt = f"I{light.intersection_id + 1}: EW {light.state_ew.value[:1]} / NS {light.state_ns.value[:1]}"
            self._blit_text(state_txt, self.font_small, (217, 222, 232), x, y)
            y += 20

        y += 16
        ambulance_on = self.ambulance_event.active
        amb_color = (255, 97, 97) if ambulance_on else (130, 142, 158)
        self._blit_text("Ambulance", self.font_header, (255, 201, 132), x, y)
        y += 30
        status = "ACTIVE - PRIORITY MODE" if ambulance_on else "Idle"
        self._blit_text(status, self.font_body, amb_color, x, y)
        y += 24
        self._blit_text(
            f"Mode: {self.ambulance_mode.value.upper()}",
            self.font_small,
            (242, 208, 154),
            x,
            y,
        )
        y += 20
        if not ambulance_on:
            eta = max(0.0, self.ambulance_event.next_spawn_time - self.sim_time)
            self._blit_text(f"Next ETA: {eta:4.1f} s", self.font_small, (195, 201, 214), x, y)
            y += 20

        self._blit_text("Robot Camera", self.font_header, (168, 228, 250), x, y)
        y += 28
        self._blit_text(f"LED: {self.robot_led_mode.value.upper()}", self.font_small, (216, 224, 235), x, y)
        y += 20
        self._blit_text(f"Hour: {self.robot_hour:4.1f}", self.font_small, (216, 224, 235), x, y)
        y += 20
        mode_txt = "MANUAL" if self.manual_time_mode else "AUTO"
        self._blit_text(f"Clock mode: {mode_txt}", self.font_small, (216, 224, 235), x, y)
        y += 18
        self._blit_text(f"Day cycle: {self.day_cycle_seconds:4.0f}s", self.font_small, (216, 224, 235), x, y)

        y = WINDOW_HEIGHT - 144
        self._blit_text("Left/Right: spawn ambulance", self.font_small, (153, 166, 184), x, y)
        y += 16
        self._blit_text("Up/Down: vertical spawn", self.font_small, (153, 166, 184), x, y)
        y += 16
        self._blit_text("Q/W cars, E/R peds", self.font_small, (153, 166, 184), x, y)
        y += 16
        self._blit_text("[ ] hour, T mode, D/N", self.font_small, (153, 166, 184), x, y)
        y += 16
        self._blit_text("Z/X day speed, 0 reset", self.font_small, (153, 166, 184), x, y)
        y += 16
        self._blit_text("A any-lane, Esc quit", self.font_small, (153, 166, 184), x, y)

    def _draw_right_panel_content(self) -> None:
        x = WINDOW_WIDTH - RIGHT_PANEL_WIDTH + 20
        y = 18

        self._blit_text("ENVIRONMENT", self.font_title, (232, 236, 242), x, y)
        y += 42

        self._blit_text("Realtime Metrics", self.font_header, (152, 220, 174), x, y)
        y += 32

        gas_color = (255, 130, 88) if self.metrics.gas_alert else (220, 226, 233)
        noise_color = (255, 130, 88) if self.metrics.noise_alert else (220, 226, 233)

        self._blit_text(
            f"Gas:   {self.metrics.gas_smooth:5.1f} ppm",
            self.font_body,
            gas_color,
            x,
            y,
        )
        y += 24
        self._blit_text(
            f"Noise: {self.metrics.noise_smooth:5.1f} dB",
            self.font_body,
            noise_color,
            x,
            y,
        )
        y += 34

        self._blit_text("Thresholds", self.font_header, (152, 220, 174), x, y)
        y += 28
        self._blit_text(f"Gas alert > {self.gas_threshold:.1f}", self.font_small, (210, 216, 225), x, y)
        y += 20
        self._blit_text(f"Noise alert > {self.noise_threshold:.1f}", self.font_small, (210, 216, 225), x, y)
        y += 26

        self._blit_text("Edge Link", self.font_header, (138, 211, 255), x, y)
        y += 28
        self._blit_text(
            f"Queue: {self.edge_metrics.queue_depth:2d} (peak {self.edge_metrics.queue_peak:2d})",
            self.font_small,
            (218, 226, 236),
            x,
            y,
        )
        y += 20
        self._blit_text(
            f"RX: {self.edge_metrics.delivered:4d}  Drop: {self.edge_metrics.dropped:3d}",
            self.font_small,
            (218, 226, 236),
            x,
            y,
        )
        y += 20
        self._blit_text(
            f"Latency avg/last: {self.edge_metrics.avg_latency_ms:5.1f}/{self.edge_metrics.last_latency_ms:5.1f} ms",
            self.font_small,
            (218, 226, 236),
            x,
            y,
        )
        y += 14

        bar_bg = pygame.Rect(x, y + 8, RIGHT_PANEL_WIDTH - 40, 10)
        pygame.draw.rect(self.screen, (56, 68, 84), bar_bg, border_radius=5)
        q_ratio = clamp(self.edge_metrics.queue_depth / 12.0, 0.0, 1.0)
        q_w = int((RIGHT_PANEL_WIDTH - 40) * q_ratio)
        if q_w > 0:
            pygame.draw.rect(
                self.screen,
                (73, 191, 255),
                pygame.Rect(x, y + 8, q_w, 10),
                border_radius=5,
            )
        y += 34

        self._blit_text("Warnings", self.font_header, (255, 217, 123), x, y)
        y += 30
        gas_msg = f"Gas: {'HIGH' if self.metrics.gas_alert else 'OK  '} {self.metrics.gas_smooth:4.1f}/{self.gas_threshold:4.1f}"
        gas_msg_color = (255, 94, 94) if self.metrics.gas_alert else (132, 186, 153)
        self._blit_text(gas_msg, self.font_small, gas_msg_color, x, y)
        y += 22

        noise_msg = f"Noise: {'HIGH' if self.metrics.noise_alert else 'OK  '} {self.metrics.noise_smooth:4.1f}/{self.noise_threshold:4.1f}"
        noise_msg_color = (255, 94, 94) if self.metrics.noise_alert else (132, 186, 153)
        self._blit_text(noise_msg, self.font_small, noise_msg_color, x, y)
        y += 24

        if self.metrics.gas_alert or self.metrics.noise_alert:
            blink = (int(self.sim_time * 4.0) % 2) == 0
            banner_color = (255, 82, 82) if blink else (255, 178, 102)
            self._blit_text("ALERT ACTIVE", self.font_body, banner_color, x, y)
        else:
            self._blit_text("Status: Safe", self.font_body, (132, 186, 153), x, y)

        y += 28
        self._blit_text("Recent Events", self.font_header, (255, 219, 157), x, y)
        y += 28
        for event in list(self.events)[:5]:
            sev_color = (255, 130, 88) if event.severity == "warn" else (185, 203, 220)
            msg = f"[{event.time_s:4.1f}] {event.kind}: {event.message}"
            self._blit_text(msg[:34], self.font_small, sev_color, x, y)
            y += 18

        y = WINDOW_HEIGHT - 120
        if self.ambulance_event.active:
            pulse = (int(self.sim_time * 5.5) % 2) == 0
            siren_color = (255, 92, 92) if pulse else (248, 200, 86)
            self._blit_text("SIREN EVENT ACTIVE", self.font_body, siren_color, x, y)
        else:
            self._blit_text("No active siren event", self.font_body, (158, 171, 185), x, y)

    def _blit_text(self, text: str, font: pygame.font.Font, color: Color, x: int, y: int) -> None:
        surface = font.render(text, True, color)
        self.screen.blit(surface, (x, y))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small city traffic simulation")
    parser.add_argument("--gas-threshold", type=float, default=DEFAULT_GAS_THRESHOLD)
    parser.add_argument("--noise-threshold", type=float, default=DEFAULT_NOISE_THRESHOLD)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Use SDL dummy video driver for non-visual smoke tests.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Auto-stop after N seconds. 0 means run until closed.",
    )
    parser.add_argument(
        "--telemetry-file",
        type=str,
        default="",
        help="Optional JSONL file path for frame/event telemetry logging.",
    )
    parser.add_argument(
        "--no-pedestrians",
        action="store_true",
        help="Disable pedestrian simulation subsystem.",
    )
    parser.add_argument(
        "--no-edge-pipeline",
        action="store_true",
        help="Disable edge packet simulation subsystem.",
    )
    parser.add_argument(
        "--car-spawn-rate",
        type=float,
        default=SPAWN_PROBABILITY_PER_SECOND,
        help="Initial car spawn rate per second.",
    )
    parser.add_argument(
        "--pedestrian-spawn-rate",
        type=float,
        default=PEDESTRIAN_SPAWN_PROBABILITY_PER_SECOND,
        help="Initial pedestrian spawn rate per second.",
    )
    parser.add_argument(
        "--day-cycle-seconds",
        type=float,
        default=DAY_NIGHT_CYCLE_SECONDS,
        help="Seconds of simulation time for a full 24h day cycle in auto mode.",
    )
    parser.add_argument(
        "--start-hour",
        type=float,
        default=12.0,
        help="Initial hour shown in UI (0-24).",
    )
    parser.add_argument(
        "--manual-time-mode",
        action="store_true",
        help="Lock time-of-day to start-hour until changed via keyboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim = CitySimulation(
        gas_threshold=args.gas_threshold,
        noise_threshold=args.noise_threshold,
        seed=args.seed,
        fps=args.fps,
        headless=args.headless,
        max_seconds=args.max_seconds,
        telemetry_path=args.telemetry_file,
        pedestrians_enabled=not args.no_pedestrians,
        edge_pipeline_enabled=not args.no_edge_pipeline,
        car_spawn_rate=args.car_spawn_rate,
        pedestrian_spawn_rate=args.pedestrian_spawn_rate,
        day_cycle_seconds=args.day_cycle_seconds,
        start_hour=args.start_hour,
        manual_time_mode=args.manual_time_mode,
    )
    sim.run()


if __name__ == "__main__":
    main()
