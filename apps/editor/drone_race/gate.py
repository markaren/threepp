# One gate of the race: on the trigger volume across its opening, which bodies pass
# through and which says who did. What that means is the race's business.
import math

import threepp

editor = getattr(threepp, "editor", None)


class Gate:

    index = 0        # 0 is the start
    heading = 0.0    # radians: the way through it

    def start(self, obj: threepp.Object3D):
        self.race = editor.script_from_object(editor.scene().get_object_by_name("Race"))

    def on_trigger_enter(self, other: threepp.Object3D):
        if self.race is None or other is None or other.name != "Drone":
            return
        # Backwards does not count.
        speed = editor.rigid_body_from_object(other).velocity
        if -speed.x * math.sin(self.heading) - speed.z * math.cos(self.heading) > 0.0:
            self.race.taken(self.index)
