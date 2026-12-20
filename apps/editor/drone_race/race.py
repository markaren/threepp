# The race: the gates in their order, the clock, and the best lap to fly against.
#
# The gates call taken() and the drone calls restart(), both through
# threepp.editor.script_from_object. What there is to say goes over the picture
# with threepp.editor.show_text.
import threepp

editor = getattr(threepp, "editor", None)

NEXT, AFTER, OTHER = 0xff5a0a, 0xffb81c, 0x2b62c4
KEYS = "W/S speed   A/D turn   Space/C up and down   Shift faster   R restart"


def clock(seconds, digits=2):
    minutes, rest = divmod(max(0.0, seconds), 60.0)
    return "%d:%0*.*f" % (minutes, 3 + digits, digits, rest)


class Race:

    gates = 9

    def start(self, obj: threepp.Object3D):
        scene = editor.scene()
        self.drone = scene.get_object_by_name("Drone")
        self.ghost = scene.get_object_by_name("Ghost")
        # Every gate's padding has a material of its own, to be lit by.
        self.pads = []
        for i in range(self.gates):
            pads = scene.get_object_by_name("Gate %d Pads" % (i + 1))
            self.pads.append(pads.material if pads is not None else None)
        self.chime = editor.sound_from_object(scene.get_object_by_name("Chime"))
        self.best = None
        self.best_path = []
        self.restart()

    def restart(self):
        self.next = 0
        self.lap = 0
        self.running = False
        self.began = 0.0
        self.path = []
        self.at = 0
        self.news = ""
        self.news_until = 0.0
        self.shown = None
        self.fanfare = []
        self.ghost.visible = False
        self.light()

    # --- what the gates say ---------------------------------------------------
    def taken(self, index):
        now = editor.time.sim_time
        if index != self.next:
            # Flying back through the last one is no mistake worth a word.
            if self.running and index != (self.next - 1) % self.gates:
                self.say("Missed gate %d" % (self.next + 1), now, 1.6)
            return
        if index == 0:
            if self.running:
                self.finish(now - self.began, now)
            else:
                self.ring(1.0)
            self.running = True
            self.began = now
            self.lap += 1
            self.path = []
            self.at = 0
        else:
            # A note higher for each, so that the ear knows how far it is.
            self.ring(2.0 ** (index / 12.0))
        self.next = (index + 1) % self.gates
        self.light()

    def finish(self, seconds, now):
        if self.best is None or seconds < self.best:
            gain = "" if self.best is None else "   -%.2f" % (self.best - seconds)
            self.say("%s   best lap%s" % (clock(seconds), gain), now, 3.0)
            self.best, self.best_path = seconds, self.path
            self.fanfare = [(now, 1.0), (now + 0.13, 1.26), (now + 0.26, 1.5), (now + 0.39, 2.0)]
        else:
            self.say("%s   +%.2f" % (clock(seconds), seconds - self.best), now, 3.0)
            self.ring(1.0)

    def ring(self, rate):
        if self.chime is not None:
            self.chime.play_one_shot(0.5, rate)

    def say(self, text, now, seconds):
        self.news, self.news_until = text, now + seconds

    def light(self):
        for i, pads in enumerate(self.pads):
            if pads is None:
                continue
            ahead = (i - self.next) % self.gates
            pads.color = threepp.Color((NEXT, AFTER)[ahead] if ahead < 2 else OTHER)
            pads.emissive = threepp.Color(NEXT if ahead == 0 else 0x000000)
            pads.emissive_intensity = 0.9

    # --- every frame ------------------------------------------------------------
    def update(self, dt: float):
        now = editor.time.sim_time
        while self.fanfare and now >= self.fanfare[0][0]:
            self.ring(self.fanfare.pop(0)[1])
        if self.running:
            here, way = self.drone.position, self.drone.quaternion
            self.path.append((now - self.began, here.x, here.y, here.z, way.x, way.y, way.z, way.w))
            self.follow_best(now - self.began)
        self.show(now)

    def follow_best(self, t):
        """The ghost is where the drone was, this long into the best lap."""
        path = self.best_path
        self.ghost.visible = bool(path) and t < path[-1][0]
        if not self.ghost.visible:
            return
        while self.at + 1 < len(path) and path[self.at + 1][0] <= t:
            self.at += 1
        a, b = path[self.at], path[min(self.at + 1, len(path) - 1)]
        part = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
        self.ghost.position.set(*(p + part * (q - p) for p, q in zip(a[1:4], b[1:4])))
        self.ghost.quaternion.set(*a[4:8])
        self.ghost.quaternion.slerp(threepp.Quaternion(*b[4:8]), part)

    def show(self, now):
        if not self.running:
            said = ("Fly through the start gate", KEYS)
        else:
            text = self.news if now < self.news_until else clock(now - self.began, 1)
            note = "Lap %d     gate %d of %d" % (self.lap, (self.next - 1) % self.gates + 1, self.gates)
            if self.best is not None:
                note += "     best %s" % clock(self.best)
            said = (text, note)
        if said != self.shown:
            self.shown = said
            editor.show_text(*said)
