import unittest

import pygame

from city_simulation import (
    AmbulanceMode,
    CitySimulation,
    Direction,
    Pedestrian,
    PedestrianAxis,
    PedestrianState,
    Vehicle,
    clamp,
)


class CitySimulationStabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = CitySimulation(
            gas_threshold=70.0,
            noise_threshold=80.0,
            seed=7,
            fps=60,
            headless=True,
            max_seconds=0.0,
        )

    def tearDown(self) -> None:
        self.sim.running = False
        pygame.quit()

    def test_clamp_handles_non_finite_values(self) -> None:
        self.assertEqual(clamp(float("nan"), 0.0, 10.0), 0.0)
        self.assertEqual(clamp(float("inf"), 0.0, 10.0), 0.0)

    def test_intersections_align_to_lane_corridors(self) -> None:
        xs = sorted(round(light.x, 2) for light in self.sim.intersections)
        ys = sorted(round(light.y, 2) for light in self.sim.intersections)

        self.assertEqual(len(set(xs)), 2)
        self.assertEqual(len(set(ys)), 2)

        east_top = self.sim.spawn_bases["eastbound_top"].y
        west_top = self.sim.spawn_bases["westbound_top"].y
        east_bottom = self.sim.spawn_bases["eastbound_bottom"].y
        west_bottom = self.sim.spawn_bases["westbound_bottom"].y
        south_left = self.sim.spawn_bases["southbound_left"].x
        north_left = self.sim.spawn_bases["northbound_left"].x
        south_right = self.sim.spawn_bases["southbound_right"].x
        north_right = self.sim.spawn_bases["northbound_right"].x

        # Opposing directions must stay on opposite sides of each road.
        self.assertGreater(east_top, west_top)
        self.assertGreater(east_bottom, west_bottom)
        self.assertGreater(north_left, south_left)
        self.assertGreater(north_right, south_right)

        # Intersection centers should stay between directional lane pairs.
        top_center = (east_top + west_top) / 2.0
        bottom_center = (east_bottom + west_bottom) / 2.0
        left_center = (south_left + north_left) / 2.0
        right_center = (south_right + north_right) / 2.0

        self.assertIn(round(top_center, 2), ys)
        self.assertIn(round(bottom_center, 2), ys)
        self.assertIn(round(left_center, 2), xs)
        self.assertIn(round(right_center, 2), xs)

    def test_ambulance_override_is_route_scoped(self) -> None:
        lane = self.sim.spawn_bases["eastbound_top"]
        ambulance = Vehicle(
            lane_key="eastbound_top",
            x=lane.x,
            y=lane.y,
            speed=110.0,
            desired_speed=132.0,
            direction=Direction.EASTBOUND,
            is_ambulance=True,
        )
        self.sim.vehicles = [ambulance]

        for light in self.sim.intersections:
            light.override_ew_green = False
            light.override_ns_green = False

        self.sim._apply_ambulance_override()

        ew_overrides = [light for light in self.sim.intersections if light.override_ew_green]
        ns_overrides = [light for light in self.sim.intersections if light.override_ns_green]

        self.assertGreaterEqual(len(ew_overrides), 1)
        self.assertEqual(len(ns_overrides), 0)

        for light in ew_overrides:
            self.assertLess(abs(light.y - lane.y), 80.0)

    def test_alert_hysteresis_releases_only_after_margin(self) -> None:
        self.sim.metrics.gas_alert = True
        self.sim.metrics.gas_smooth = 68.0
        self.sim._update_alerts()
        self.assertTrue(self.sim.metrics.gas_alert)

        self.sim.metrics.gas_smooth = 66.5
        self.sim._update_alerts()
        self.assertFalse(self.sim.metrics.gas_alert)

    def test_ambulance_mode_switches_from_idle(self) -> None:
        lane = self.sim.spawn_bases["eastbound_top"]
        ambulance = Vehicle(
            lane_key="eastbound_top",
            x=lane.x + 80.0,
            y=lane.y,
            speed=112.0,
            desired_speed=132.0,
            direction=Direction.EASTBOUND,
            is_ambulance=True,
        )
        self.sim.vehicles = [ambulance]

        self.sim._apply_ambulance_override()
        self.sim._update_ambulance_mode()

        self.assertIn(
            self.sim.ambulance_mode,
            (AmbulanceMode.PREEMPTING, AmbulanceMode.ACTIVE),
        )

    def test_edge_pipeline_delivers_or_drops_packets(self) -> None:
        for _ in range(150):
            self.sim.sim_time += 1.0 / 60.0
            self.sim._simulate_edge_pipeline(1.0 / 60.0)

        total_packets = self.sim.edge_metrics.delivered + self.sim.edge_metrics.dropped
        self.assertGreater(total_packets, 0)

    def test_crosswalk_blocks_conflicting_vehicle_direction(self) -> None:
        pedestrian = Pedestrian(
            ped_id=1,
            intersection_id=0,
            axis=PedestrianAxis.VERTICAL,
            side=-1,
            progress=0.5,
            speed=40.0,
            state=PedestrianState.CROSSING,
        )
        self.sim.pedestrians = [pedestrian]
        light = self.sim.intersections[0]

        lane = self.sim.spawn_bases["eastbound_top"]
        vehicle = Vehicle(
            lane_key="eastbound_top",
            x=lane.x,
            y=lane.y,
            speed=55.0,
            desired_speed=70.0,
            direction=Direction.EASTBOUND,
        )

        self.assertTrue(self.sim._crosswalk_blocked_for_vehicle(vehicle, light))

    def test_manual_spawn_on_lane_activates_ambulance(self) -> None:
        ok = self.sim._spawn_ambulance_on_lane("eastbound_top", source="manual-test")
        self.assertTrue(ok)
        self.assertTrue(self.sim.ambulance_event.active)
        self.assertEqual(self.sim.ambulance_event.lane_key, "eastbound_top")

    def test_manual_spawn_ignored_when_ambulance_active(self) -> None:
        self.sim._spawn_ambulance_on_lane("eastbound_top", source="manual-test")
        before = len([v for v in self.sim.vehicles if v.is_ambulance])
        self.sim._spawn_manual_ambulance(["westbound_top", "westbound_bottom"], "left")
        after = len([v for v in self.sim.vehicles if v.is_ambulance])
        self.assertEqual(before, 1)
        self.assertEqual(after, 1)

    def test_manual_spawn_forces_lane_when_blocked(self) -> None:
        lane = self.sim.spawn_bases["eastbound_top"]
        blocker = Vehicle(
            lane_key="eastbound_top",
            x=lane.x + 10.0,
            y=lane.y,
            speed=0.0,
            desired_speed=10.0,
            direction=Direction.EASTBOUND,
        )
        self.sim.vehicles = [blocker]

        self.sim._spawn_manual_ambulance(["eastbound_top"], "right")

        ambulances = [v for v in self.sim.vehicles if v.is_ambulance]
        self.assertEqual(len(ambulances), 1)
        self.assertEqual(ambulances[0].lane_key, "eastbound_top")

    def test_runtime_control_adjustments_update_values(self) -> None:
        old_car = self.sim.car_spawn_rate
        old_ped = self.sim.pedestrian_spawn_rate
        old_cycle = self.sim.day_cycle_seconds

        self.sim._adjust_car_spawn_rate(0.5)
        self.sim._adjust_pedestrian_spawn_rate(-0.2)
        self.sim._adjust_day_cycle_seconds(-20.0)
        self.sim._set_manual_hour(23.0)

        self.assertGreater(self.sim.car_spawn_rate, old_car)
        self.assertLess(self.sim.pedestrian_spawn_rate, old_ped)
        self.assertLess(self.sim.day_cycle_seconds, old_cycle)
        self.assertTrue(self.sim.manual_time_mode)
        self.assertAlmostEqual(self.sim.robot_hour, 23.0, places=2)


if __name__ == "__main__":
    unittest.main()
