"""Sounds from memory. What comes out of the mixer is checked in tests/audio."""
import numpy as np
import pytest

import threepp as tp

pytestmark = pytest.mark.skipif(not getattr(tp, "HAS_AUDIO", False), reason="built without audio")


def test_buffer_takes_one_channel_or_more():
    mono = tp.AudioBuffer(np.zeros(22050), 22050)  # float64 is converted
    assert (mono.channels, mono.sample_rate) == (1, 22050)
    assert mono.duration == pytest.approx(1.0)

    stereo = tp.AudioBuffer(np.zeros((441, 2), dtype=np.float32))
    assert (stereo.channels, stereo.sample_rate) == (2, 44100)
    assert stereo.duration == pytest.approx(0.01)

    assert tp.AudioBuffer([0.0, 0.5, 0.0]).channels == 1


def test_buffer_refuses_what_it_cannot_play():
    with pytest.raises(ValueError):
        tp.AudioBuffer([])
    with pytest.raises(ValueError):
        tp.AudioBuffer([0.0], 0)
    with pytest.raises(ValueError):
        tp.AudioBuffer(np.zeros((2, 2, 2)))


def test_audio_plays_a_buffer():
    silence = tp.AudioBuffer(np.zeros(44100))
    try:
        listener = tp.AudioListener()
    except RuntimeError as e:
        pytest.skip(f"no audio device: {e}")
    flat, placed = tp.Audio(listener, silence), tp.PositionalAudio(listener, silence)
    del silence  # they keep it
    placed.position.set(1, 2, 3)
    for sound in (flat, placed):
        assert not sound.is_playing
        sound.play_one_shot()
        sound.play_one_shot(volume=0.5, rate=1.5)
        assert sound.is_playing
        sound.stop()
        assert not sound.is_playing
