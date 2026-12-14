
import pytest

import threepp as tp


def test_animation_clip_construction():
    track = tp.VectorKeyframeTrack(".position", [0.0, 2.0], [0, 0, 0, 0, 5, 0])
    clip = tp.AnimationClip("bounce", 2.0, [track])
    assert clip.name == "bounce"
    assert clip.duration == 2.0
    assert clip.uuid  # non-empty
    # find_by_name resolves out of a list, three.js-style
    assert tp.AnimationClip.find_by_name([clip], "bounce") is not None
    assert tp.AnimationClip.find_by_name([clip], "nope") is None


def test_none_where_a_clip_is_needed_raises():
    _, clip, mixer = _bounce_setup()
    action = mixer.clip_action(clip)
    with pytest.raises(TypeError):
        mixer.clip_action(tp.AnimationClip.find_by_name([clip], "nope"))
    with pytest.raises(TypeError):
        action.cross_fade_to(None, 0.5)
    with pytest.raises(ValueError):
        tp.AnimationClip.find_by_name([None], "bounce")
    with pytest.raises(ValueError):
        tp.AnimationClip("empty", 1.0, [None])


def _bounce_setup():
    """A cube whose .position.y is keyed 0 -> 5 -> 0 over 2 seconds."""
    cube = tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())
    track = tp.VectorKeyframeTrack(".position", [0.0, 1.0, 2.0],
                                   [0, 0, 0, 0, 5, 0, 0, 0, 0])
    clip = tp.AnimationClip("bounce", 2.0, [track])
    mixer = tp.AnimationMixer(cube)
    return cube, clip, mixer


def test_mixer_drives_position_over_time():
    cube, clip, mixer = _bounce_setup()
    action = mixer.clip_action(clip)
    action.play()
    assert action.is_running()

    # t=0 -> y≈0
    mixer.update(0.0)
    assert abs(cube.position.y) < 1e-3

    # advance to t=1.0 -> y≈5 (mid keyframe)
    mixer.update(1.0)
    assert cube.position.y > 4.5

    # advance to t=2.0 -> back to y≈0
    mixer.update(1.0)
    assert cube.position.y < 0.5


def test_mixer_outlives_root_reference():
    # keep_alive must pin the root: with the last Python name gone the mixer still
    # drives it, and it dies with the mixer, so the weakref could have failed.
    import gc
    import weakref
    cube, clip, mixer = _bounce_setup()
    root = weakref.ref(cube)
    action = mixer.clip_action(clip)
    action.play()
    del cube
    gc.collect()
    assert root() is not None, "the mixer let its root die"
    mixer.update(1.0)  # must not crash on a freed root
    assert action.is_running()
    assert root().position.y > 4.5
    del action, mixer
    gc.collect()
    assert root() is None


def _rise_action():
    """A cube whose .position.y is keyed 0 -> 5 over 1 second, played once."""
    cube = tp.Mesh(tp.BoxGeometry(), tp.MeshStandardMaterial())
    track = tp.VectorKeyframeTrack(".position", [0.0, 1.0], [0, 0, 0, 0, 5, 0])
    clip = tp.AnimationClip("rise", 1.0, [track])
    mixer = tp.AnimationMixer(cube)
    action = mixer.clip_action(clip).set_loop(tp.Loop.ONCE, 1)
    return cube, mixer, action


def test_clamp_when_finished_keeps_feeding_last_frame():
    cube, mixer, action = _rise_action()
    assert action.clamp_when_finished is False
    action.clamp_when_finished = True
    assert action.clamp_when_finished is True
    action.play()
    mixer.update(0.0)
    mixer.update(1.5)  # past the clip's end
    assert action.paused
    assert action.enabled
    assert abs(action.time - 1.0) < 1e-5
    assert abs(cube.position.y - 5.0) < 1e-3
    # Still feeding: full weight on the last frame, frame after frame.
    for _ in range(3):
        mixer.update(0.1)
        assert abs(cube.position.y - 5.0) < 1e-3
    assert action.get_effective_weight() == 1.0


def test_action_state_fields_round_trip():
    cube, mixer, action = _rise_action()
    action.play()
    action.time_scale = 0.5
    assert action.time_scale == 0.5
    mixer.update(0.0)
    mixer.update(1.0)  # half speed: clip time 0.5 -> y = 2.5
    assert abs(action.time - 0.5) < 1e-5
    assert 2.0 < cube.position.y < 3.0
    action.paused = True
    mixer.update(1.0)
    assert abs(action.time - 0.5) < 1e-5
    action.paused = False
    action.time = 0.0
    action.enabled = False
    assert not action.enabled
