# Buggy

A 4x4 for rough ground, to drop into a scene. It needs no files: the body, the cage, the suspension, the engine
and the cockpit are all computed. It drives over the meshes of the scene, or in a `PhysxWorld`, and the
[android](character.md) gets in and drives it.

![The buggy on a track in the hills, with the android at the wheel](screenshots/buggy.jpg)

```cpp
#include "threepp/extras/vehicle/BuggyDrive.hpp"

auto car = vehicle::Buggy::create();
scene->add(car);

vehicle::BuggyDrive drive(*car);
drive.addCollider(*terrain);                 // every mesh under it
drive.place({4.f, 0.f, 0.f});                // on the ground there

// every frame
drive.input.throttle = 1.f;                  // 1 to -1: below 0 it brakes, then backs away
drive.input.steer = 0.2f;                    // 1 to -1: left to right
drive.update(dt);
```

`examples/extras/vehicle/buggy.cpp` is a whole program: a track in the hills, with whoops, rocks and a jump, to
walk and drive around in. `--tour` lets the android do it all, and `--plain` leaves PhysX out.

## The car

It stands with the ground under its middle at its origin and faces +z. The driver sits on the left, at +x.

| `Buggy::Params` | default | |
| --- | --- | --- |
| `paint`, `frame`, `accent`, `springs` | orange, black, gold, yellow | colours of the panels, the tubes, the anodised parts and the springs |
| `roof` | `true` | with a bar of lamps on its front edge |
| `spareWheel` | `true` | strapped to the back of the cage |
| `flag` | `true` | on a whip |

The front wheels hang on double wishbones and the rear wheels on trailing arms. `pose()` takes the lift, the steering
and the turn of each wheel, and the arms, coil-overs, drive shafts, tie rods, steering wheel, pedals, dials and
lamps follow. The two classes below call it; call it yourself to move the car some other way.

`setHeadlights(true)` switches on the lamps and their beams.

## With PhysX and without

`BuggyDrive` takes triangles of its own from the meshes it is given. They stay where they are and give way to
nothing: after moving one, remove it and add it again. `addCollider(mesh, grip)` says how much hold the tyres
find on it: 1 is rock or dry soil, 0.6 loose gravel, 0.15 ice.

`BuggyPhysics` drives in a `PhysxWorld`, over everything that has a body there. It pushes loose things aside, and
what it stands on feels its weight.

```cpp
#include "threepp/extras/vehicle/BuggyPhysics.hpp"

vehicle::BuggyPhysics drive(world, *car);

// every frame
drive.input = {throttle, steer, handbrake};
world.step(dt);
drive.update();
```

Its grip is the friction of the material it drives on, next to that of the world's default material. A body lighter
than 60 kg is not something to drive on, but something in the way.

Both have the same springs, tyres and driver's hands, `BuggyDynamics`, so the car drives alike. Code that does not care
which one it has takes a `DrivenBuggy`:

- `place(position, heading)` stands the car on the ground there, and `recover()` puts it back on its wheels
  where it is. `overturned()` is true when it lies on its side or its roof and has come to rest.
- `dynamics()` has the speed, the revs, and for each wheel whether it is on the ground, its load and how fast it slides.
- `dynamics().steerTo(point)` is what to steer with to drive through a point, for a car that follows a way.

## How it drives

`dynamics().settings` may change at any time.

| setting | default | |
| --- | --- | --- |
| `pull` | 4 m/s² | what full throttle speeds it up by, as long as the power lasts |
| `power`, `topSpeed` | 65 kW, 28 m/s | |
| `grip` | 1.15 | of the tyres |
| `ride` | 1.2 Hz | how fast the body rises and falls on its springs: lower is softer |
| `damping`, `antiRoll` | 1, 1 | a share of what suits the car |
| `rearDrive` | 0.6 | the rear wheels' share of the drive |
| `help` | 0.6 | how much the car helps, 0 to 1: holds its tail, eases off the gas in a bend and lands a jump on four wheels |

The steering wheel goes where `steer` says and nowhere else. The handbrake with some steering brings the tail out by up to
about 45 degrees, and it comes back when the handbrake is let go. With `help` at 0 nothing holds it.

## The driver

```cpp
controller.addVehicle(drive);                // a CharacterController, with the android

// every frame
input.use = canvas.isKeyDown(Key::E);
controller.update(dt, input);
drive.update(dt);                            // with PhysX: world.step(dt), drive.update()
controller.place(*model);
animator->update(dt, controller.motion());
```

With `use` beside the car he walks round to its left side, takes hold of the cage, climbs in and puts his hands on the
wheel. Then `forward` is the throttle and the brake, `strafe` the steering and `jump` the handbrake. His hands turn
the wheel, his feet work the pedals, and he leans with the bends and bumps. `use` again stops the car and he
climbs out, if there is room to stand beside it. `run` hurries both.

`vehicleInReach()` is the car that `use` would take him to, for a hint on the screen, and `driving()` is true at the
wheel. `takeWheel(drive)` puts him there at once.

## Dust

```cpp
auto dust = vehicle::BuggyDust::create();
dust->params.color = Color(0xcdc0ab);        // of the ground, dry
scene->add(dust);

// every frame, after the car
dust->update(dt, drive.dynamics());
```

`params.ground` is a function of a place, from 0 to 1, for ground that is not dusty everywhere.

## The ground under it

`GLRenderer` lights the ground under a car as it does the ground beside it, and the car seems to float. Give the car
what the ground is made of, and it is darker there by as much of the sky as the car hides:

```cpp
car->shade(terrain->material());             // after terrain::addGrain(), if it has any
```

`VulkanRenderer` traces that and takes no notice.

## In Python

```python
car = tp.Buggy(paint=0x1F7F86)
scene.add(car)

drive = tp.BuggyDrive(car)                   # or tp.BuggyPhysics(world, car)
drive.add_collider(terrain, grip=0.8)
controller.add_vehicle(drive)

# every frame
controller.update(dt, forward=1.0, strafe=0.0, use=pressed)
drive.update(dt)                             # with PhysX: world.step(dt), drive.update()
controller.place(model)
animator.update(dt, controller.motion())
```

Without a character, `drive.input = tp.BuggyInput(throttle=1.0, steer=0.2)` drives it.
[`buggy_dunes.py`](../python/examples/buggy_dunes.py) is a whole program.
