# The racing drone.
#
# The keys ask for a velocity: a speed along the heading, a turn, a climb. From
# there it is flown the way a quadcopter is. The velocity it is missing becomes
# an acceleration, that and gravity become one thrust vector, and the hull is
# turned until its own up points along it. Nothing pushes it sideways: it goes
# forward because it leans forward, turns because it banks, and stops because it
# rears up.
#
# fixed_update runs once per physics step with a constant dt, so it flies the
# same on every machine.
import math

import threepp

editor = getattr(threepp, "editor", None)

GRAVITY = 9.81


def approach(value, target, step):
    return min(target, value + step) if value < target else max(target, value - step)


def clamp(value, low, high):
    return max(low, min(high, value))


class RacingDrone:

    top_speed = 18.0       # m/s
    boost_speed = 26.0     # m/s, with Shift
    back_speed = 6.0       # m/s
    side_speed = 8.0       # m/s
    climb_speed = 5.0      # m/s

    accelerate = 15.0      # m/s2 the asked-for speed rises by
    brake = 24.0           # m/s2, with S
    back_up = 8.0          # m/s2, with S once it has stopped
    coast = 6.0            # m/s2, with nothing held
    turn_rate = 2.5        # rad/s when slow
    turn_grip = 20.0       # m/s2 across the path: what limits the turn when fast
    foresight = 0.65       # how much of a turn it leans into before it drifts wide
    max_tilt = 66.0        # degrees

    drag = 0.0175          # 1/m: what the air takes, times the speed squared
    eagerness = 3.2        # 1/s from a missing velocity to an acceleration
    sharpness = 10.0       # 1/s from a wrong attitude to a turning rate
    grip = 28.0            # 1/s from a wrong turning rate to an angular acceleration

    width = 0.62           # m, the collider's box
    height = 0.16
    ground = "Ground"      # what the height is held over
    chase = "Chase Point"  # what the view follows

    # --- starting, and starting over -----------------------------------------
    def start(self, obj: threepp.Object3D):
        self.obj = obj
        # Absent from threepp.editor in a build without PhysX.
        body_of = getattr(editor, "rigid_body_from_object", None)
        self.body = body_of(obj) if body_of is not None else None
        if self.body is None:
            print("The drone needs the PhysX build to fly.", flush=True)
            return
        self.home = self.body.position
        self.home_rotation = self.body.rotation
        scene = editor.scene()
        self.eye = scene.get_object_by_name(self.chase)
        self.race = editor.script_from_object(scene.get_object_by_name("Race"))
        self.props = [obj.get_object_by_name("Prop %d" % (i + 1)) for i in range(4)]
        # None where there is nothing to hear them with.
        self.motor = editor.sound_from_object(scene.get_object_by_name("Motor"))
        self.thump = editor.sound_from_object(scene.get_object_by_name("Thump"))
        self.reset_held = False
        self.settle()

    def settle(self):
        here = self.body.position
        ahead = threepp.Vector3(0.0, 0.0, -1.0).apply_quaternion(self.body.rotation)
        self.heading = math.atan2(-ahead.x, -ahead.z)
        self.speed = self.side = self.turn = self.climb = self.turning = 0.0
        self.floor = self.floor_under(here) or 0.0
        self.hold = here.y - self.floor
        self.stunned = 0.0
        self.spin = 1.0        # of the motors: 1 is what hovers

    def restart(self):
        zero = threepp.Vector3(0.0, 0.0, 0.0)
        self.body.set_pose(self.home, self.home_rotation)
        self.body.velocity = zero
        self.body.angular_velocity = zero
        self.settle()
        if self.race is not None:
            self.race.restart()

    # --- one physics step -----------------------------------------------------
    def fixed_update(self, dt: float):
        if self.body is None:
            return

        reset = editor.is_key_down("R")
        if reset and not self.reset_held:
            self.restart()
        self.reset_held = reset

        body = self.body
        mass = body.mass
        velocity = body.velocity

        # The air, whether it is under control or not.
        air = velocity.clone().multiply_scalar(-self.drag * velocity.length())
        body.apply_force(air.clone().multiply_scalar(mass))

        if self.stunned > 0.0:
            self.rev(0.0, dt)
            self.stunned -= dt
            if self.stunned <= 0.0:
                height = self.hold
                self.settle()
                self.hold = height
            return

        wanted = self.read_keys(dt, velocity)

        # The thrust that gives the missing velocity, holds the weight and
        # answers the air, all per kilogram.
        push = wanted.sub(velocity).multiply_scalar(self.eagerness)
        across = self.foresight * self.turning * self.speed
        push.x -= across * math.cos(self.heading)
        push.z += across * math.sin(self.heading)
        rise = clamp(push.y, -0.7 * GRAVITY, 22.0) + GRAVITY - air.y
        x, z = push.x - air.x, push.z - air.z
        lean, limit = math.hypot(x, z), rise * math.tan(math.radians(self.max_tilt))
        if lean > limit:
            x, z = x * limit / lean, z * limit / lean
        thrust = threepp.Vector3(x, rise, z)

        # Along the hull's up as it is now: until the hull has turned, the thrust
        # goes the old way.
        rotation = body.rotation
        hull = [axis.apply_quaternion(rotation) for axis in (threepp.Vector3(1.0, 0.0, 0.0),
                                                             threepp.Vector3(0.0, 1.0, 0.0),
                                                             threepp.Vector3(0.0, 0.0, 1.0))]
        body.apply_force(hull[1].clone().multiply_scalar(thrust.length() * mass))
        self.rev(thrust.length() / GRAVITY, dt)
        self.point(thrust.normalize(), hull, mass)

    def rev(self, lift, dt):
        # Thrust goes with the square of the speed, which takes a moment to change.
        self.spin += (math.sqrt(lift) - self.spin) * min(1.0, dt / 0.07)

    def read_keys(self, dt, velocity):
        """What is held, as the velocity to fly at."""

        def held(plus, minus):
            return float(editor.is_key_down(plus)) - float(editor.is_key_down(minus))

        # A key is all or nothing. A thumb on a stick is not.
        self.turn = approach(self.turn, held("A", "D"), 6.0 * dt)
        self.side = approach(self.side, held("E", "Q"), 5.0 * dt)
        self.climb = approach(self.climb, held("SPACE", "C"), 4.0 * dt)

        pace = math.hypot(velocity.x, velocity.z)
        self.turning = self.turn * min(self.turn_rate, self.turn_grip / max(pace, 1.0))
        self.heading += self.turning * dt
        ahead = threepp.Vector3(-math.sin(self.heading), 0.0, -math.cos(self.heading))
        right = threepp.Vector3(math.cos(self.heading), 0.0, -math.sin(self.heading))

        top = self.boost_speed if editor.is_key_down("SHIFT") else self.top_speed
        drive = held("W", "S")
        if drive < 0.0:
            # To a stop first, and from there backwards at an easier pace.
            target, pace = (0.0, self.brake) if self.speed > 0.0 else (-self.back_speed, self.back_up)
            self.speed = approach(self.speed, target, pace * dt)
        elif drive > 0.0 and self.speed < top:
            self.speed = approach(self.speed, top, self.accelerate * dt)
        else:
            self.speed = approach(self.speed, top if drive > 0.0 else 0.0, self.coast * dt)
        # Never far from the speed it has: after a hit it starts from there.
        now = velocity.dot(ahead)
        self.speed = clamp(self.speed, now - 8.0, now + 8.0)

        wanted = ahead.multiply_scalar(self.speed)
        wanted.add(right.multiply_scalar(self.side * self.side_speed))
        wanted.y = self.rising(velocity)
        return wanted

    def rising(self, velocity):
        """How fast to go up or down. With no key held, to the height it had."""
        here = self.body.position
        soon = threepp.Vector3(here.x + 0.45 * velocity.x, here.y, here.z + 0.45 * velocity.z)
        floors = [f for f in (self.floor_under(here), self.floor_under(soon)) if f is not None]
        if floors:
            self.floor = max(floors)
        if abs(self.climb) > 0.04:
            # Where it will have stopped, not where it is.
            stopping = (0.45 if velocity.y > 0.0 else 0.3) * velocity.y
            self.hold = clamp(here.y + stopping - self.floor, 0.8, 40.0)
            if self.climb > 0.0 or self.hold > 0.8:
                return self.climb * self.climb_speed
        return clamp((self.floor + self.hold - here.y) * 2.2, -self.climb_speed, 1.3 * self.climb_speed)

    def floor_under(self, point):
        # Only the ground counts: a gate passing underneath is no reason to jump.
        hit = editor.raycast(point, threepp.Vector3(0.0, -1.0, 0.0), 80.0, ignore=self.obj)
        if hit is None or hit.object is None or hit.object.name != self.ground:
            return None
        return hit.point.y

    def point(self, up, hull, mass):
        """Turns the hull so that its up is `up` and its nose is on the heading."""
        ahead = threepp.Vector3(-math.sin(self.heading), 0.0, -math.cos(self.heading))
        right = ahead.cross(up).normalize()
        target = (right, up, right.clone().cross(up))

        # The rotation still missing: its axis, as long as its sine.
        missing = threepp.Vector3(0.0, 0.0, 0.0)
        cosine = -0.5
        for now, then in zip(hull, target):
            missing.add(now.clone().cross(then).multiply_scalar(0.5))
            cosine += 0.5 * now.dot(then)
        sine = missing.length()
        if sine > 1e-6:
            angle = math.atan2(sine, cosine)
            missing.multiply_scalar(min(angle * self.sharpness, 12.0) / sine)

        # As a torque, about each of the box's axes with that axis's inertia.
        wrong = missing.sub(self.body.angular_velocity).multiply_scalar(self.grip)
        flat = mass / 12.0 * (self.width ** 2 + self.height ** 2)
        around = mass / 6.0 * self.width ** 2
        torque = threepp.Vector3(0.0, 0.0, 0.0)
        for axis, inertia in zip(hull, (flat, around, flat)):
            torque.add(axis.clone().multiply_scalar(wrong.dot(axis) * inertia))
        self.body.apply_torque(torque)

    # --- what is seen and heard -------------------------------------------------
    def update(self, dt: float):
        if self.body is None:
            return
        for i, prop in enumerate(self.props):
            prop.rotation.y += (1.0 if i in (0, 3) else -1.0) * 48.0 * self.spin * dt
        if self.motor is not None:
            self.motor.rate = 0.45 + 0.6 * self.spin
            self.motor.volume = 0.10 + 0.16 * self.spin
        # Not the drone itself: its nose points well off its heading when it
        # leans. A little ahead of it, so that it sits under what is coming.
        here = self.obj.position
        self.eye.position.set(here.x - 0.8 * math.sin(self.heading), here.y + 0.25,
                              here.z - 0.8 * math.cos(self.heading))
        self.eye.rotation.y = self.heading

    # --- hitting things ---------------------------------------------------------
    def on_collision_enter(self, contact):
        if self.body is None:
            return
        # The change of speed the hit gave. A hard one stops the motors for a moment.
        knock = contact.impulse.length() / self.body.mass
        if self.thump is not None and knock > 1.0:
            self.thump.play_one_shot(min(1.0, 0.1 * knock), 1.0)
        if knock > 4.0:
            self.stunned = min(0.7, 0.07 * knock)
