"""S2: slow vehicles in every lane of the 3-lane highway.

When the scenario triggers (ego at S2_TRIGGER_S) the NPCs are spawned at FIXED route positions
(>= 105 m ahead of the trigger), already driving at their target speed. Nothing depends on the ego.
Every lane has a slower vehicle ahead, whatever lane the ego uses. NPCs keep their lane (no lane changes) and only brake for a vehicle ahead in their
own lane (including the ego, if it cuts in). They are removed at `despawn_s` so they never reach S3.
Events: s2_spawned, s2_spawn_skipped, s2_engaged (ego came within engage_dist of an NPC),
        s2_not_engaged (ego left S2 without ever doing so), s2_despawned, s2_done.
"""
import math

import carla
import py_trees

from agents.navigation.controller import VehiclePIDController
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior
from srunner.scenarios.basic_scenario import BasicScenario

from gym_carla.course import config as C
from gym_carla.course import events
from gym_carla.course.geometry import full_route_geometry, speed_of

P = C.S2
DT = 0.05


class _Npc:
    def __init__(self, actor, lane, speed_kmh):
        self.actor = actor
        self.lane = lane
        self.speed_kmh = speed_kmh
        self.hint = None
        self.controller = VehiclePIDController(
            actor,
            args_lateral={'K_P': 1.2, 'K_I': 0.05, 'K_D': 0.1, 'dt': DT},
            args_longitudinal={'K_P': 1.0, 'K_I': 0.1, 'K_D': 0.0, 'dt': DT},
            max_throttle=0.75, max_brake=1.0, max_steering=0.6)


class HighwayTrafficController(AtomicBehavior):

    def __init__(self, ego, geom, name="HighwayTrafficController"):
        super().__init__(name)
        self._ego = ego
        self._geom = geom
        self._map = CarlaDataProvider.get_map()
        self._npcs = []
        self._spawned = False
        self._ego_hint = None
        self._engaged = False

    def _spawn(self):
        ego_loc = CarlaDataProvider.get_location(self._ego)
        ego_s, self._ego_hint, _ = self._geom.project(ego_loc, self._ego_hint)
        ego_lane = self._geom.lane_index_of(ego_loc)
        others = [a for a in CarlaDataProvider.get_all_actors().filter('vehicle.*')]
        for model, lane, s, speed_kmh in P['vehicles']:
            wp = self._geom.lane_waypoint_at(s, lane)
            tf = carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
            gap_ego = tf.location.distance(ego_loc)
            # another vehicle in the same lane closer than the clearance, or overlapping in any lane
            near = []
            for a in others:
                aloc = CarlaDataProvider.get_location(a) or a.get_location()
                if a.id == self._ego.id or aloc is None:
                    continue
                d = aloc.distance(tf.location)
                if d < 5.0 or (d < P['min_spawn_clearance'] and self._geom.lane_index_of(aloc) == lane):
                    near.append(a)
            gap_route = s - ego_s
            if gap_route < P['min_spawn_gap'] or near:
                events.log('s2_spawn_skipped', model=model, lane=lane, s=s, gap_ego=round(gap_ego, 1))
                continue
            actor = CarlaDataProvider.request_new_actor(model, tf, rolename='scenario', tick=False)
            if actor is None:
                events.log('s2_spawn_skipped', model=model, lane=lane, s=s, reason='spawn failed')
                continue
            fwd = tf.get_forward_vector()
            v = speed_kmh / 3.6
            actor.set_target_velocity(carla.Vector3D(fwd.x * v, fwd.y * v, 0.0))
            others.append(actor)
            self._npcs.append(_Npc(actor, lane, speed_kmh))
            events.log('s2_spawned', model=model, lane=lane, s=round(s, 1), speed_kmh=speed_kmh,
                       gap_route=round(gap_route, 1), ego_s=round(ego_s, 1), ego_lane=ego_lane)

    def _leader_speed_limit(self, npc, all_vehicles):
        """Target speed [km/h] after simple car following on the NPC's own lane."""
        tf = CarlaDataProvider.get_transform(npc.actor)
        fwd, right = tf.get_forward_vector(), tf.get_right_vector()
        best = None
        for other in all_vehicles:
            if other.id == npc.actor.id:
                continue
            loc = CarlaDataProvider.get_location(other)
            if loc is None:
                continue
            dx, dy = loc.x - tf.location.x, loc.y - tf.location.y
            along = dx * fwd.x + dy * fwd.y
            lat = dx * right.x + dy * right.y
            if 0.0 < along < P['acc_gap_free'] and abs(lat) < 1.8:
                gap = along - npc.actor.bounding_box.extent.x - other.bounding_box.extent.x
                if best is None or gap < best[0]:
                    best = (gap, speed_of(other))
        if best is None:
            return npc.speed_kmh
        gap, lead_v = best
        if gap < P['acc_gap_stop']:
            return 0.0
        v = lead_v + 0.5 * (gap - 10.0)
        return max(0.0, min(npc.speed_kmh, v * 3.6))

    def _destroy(self, npc, reason):
        events.log('s2_despawned', model=npc.actor.type_id, lane=npc.lane, reason=reason)
        CarlaDataProvider.remove_actor_by_id(npc.actor.id)
        self._npcs.remove(npc)

    def update(self):
        if not self._spawned:
            self._spawned = True
            self._spawn()
            return py_trees.common.Status.RUNNING

        ego_loc = CarlaDataProvider.get_location(self._ego)
        ego_s, self._ego_hint, _ = self._geom.project(ego_loc, self._ego_hint)
        if not self._engaged:
            for npc in self._npcs:
                d = CarlaDataProvider.get_location(npc.actor).distance(ego_loc)
                if d <= P['engage_dist']:
                    self._engaged = True
                    events.log('s2_engaged', model=npc.actor.type_id, lane=npc.lane, dist=round(d, 1),
                               ego_s=round(ego_s, 1))
                    break
        if ego_s >= P['ego_end_s']:
            for npc in list(self._npcs):
                self._destroy(npc, 'ego passed S2')
            if not self._engaged:
                # the ego got through S2 without ever coming close to the traffic
                events.log('s2_not_engaged')
            events.log('s2_done')
            return py_trees.common.Status.SUCCESS

        vehicles = list(CarlaDataProvider.get_all_actors().filter('vehicle.*'))
        for npc in list(self._npcs):
            loc = CarlaDataProvider.get_location(npc.actor)
            s, npc.hint, _ = self._geom.project(loc, npc.hint)
            if s >= P['despawn_s']:
                self._destroy(npc, 'reached despawn line')
                continue
            wp = self._map.get_waypoint(loc)
            ahead = max(4.0, speed_of(npc.actor) * 0.8)
            nxt = wp.next(ahead)
            target = min(nxt, key=lambda w: abs(w.lane_id - wp.lane_id)) if nxt else wp
            target_speed = self._leader_speed_limit(npc, vehicles)
            npc.actor.apply_control(npc.controller.run_step(target_speed, target))
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        for npc in list(self._npcs):
            try:
                CarlaDataProvider.remove_actor_by_id(npc.actor.id)
            except Exception:  # pylint: disable=broad-except
                pass
        self._npcs = []
        super().terminate(new_status)


class SlowTraffic(BasicScenario):

    def __init__(self, world, ego_vehicles, config, debug_mode=False, criteria_enable=True, timeout=10000):
        self.timeout = timeout
        self._geom = full_route_geometry(CarlaDataProvider.get_map())
        super().__init__("SlowTraffic", ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        pass  # vehicles are spawned when the scenario triggers

    def _create_behavior(self):
        return HighwayTrafficController(self.ego_vehicles[0], self._geom, name="S2_HighwayTraffic")

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()
