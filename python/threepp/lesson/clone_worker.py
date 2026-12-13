"""The cloned-voice worker: reads lines aloud in a voice cloned from a short recording, with
VoxCPM2 (OpenBMB, Apache-2.0). `Narration` starts it under the Python named in a voice
profile, since VoxCPM needs its own environment (Python 3.10 to 3.12), and keeps it alive
for the whole render so the model loads once. It imports nothing from threepp but its neighbour
intonation.py, which needs only numpy.

    python clone_worker.py <profile.json>

One job per line on stdin, {"say": text, "wav": path, "rate": Hz}; one reply per line on
stdout, prefixed @@. Every clip is transcribed back (whisper-small.en): a clip that does
not say its line is tried again with another seed, and the transcript's word times are
laid onto the line's own words and written beside the WAV as .words.json. So is a clip where a
statement ends like a question (intonation.py); if every take does, the one that rises least is
kept, and the reply's "rises" names the sentences.
"""
import difflib
import json
import re
import sys
import traceback
import zlib

_out = sys.stdout
sys.stdout = sys.stderr                     # the libraries print; only replies go to stdout


def reply(obj):
    _out.write("@@" + json.dumps(obj) + "\n")
    _out.flush()


def norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def lay_words(say, heard, length):
    """[(word, start, end)] for the words of `say`, from the transcript's [(word, start, end)]:
    matched words take their heard times, the rest are spread between their neighbours."""
    want = [w.strip(".,;:!?\"'()") for w in say.split() if any(ch.isalnum() for ch in w)]
    times = [None] * len(want)
    sm = difflib.SequenceMatcher(None, [norm(w) for w in want], [norm(h[0]) for h in heard], autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for i in range(n):
            times[a + i] = (heard[b + i][1], heard[b + i][2])
    i = 0
    while i < len(want):
        if times[i] is None:
            j = i
            while j < len(want) and times[j] is None:
                j += 1
            t0 = times[i - 1][1] if i else 0.0
            t1 = times[j][0] if j < len(want) else length
            step = (t1 - t0) / (j - i)
            for k in range(i, j):
                times[k] = (t0 + (k - i) * step, t0 + (k - i + 1) * step)
            i = j
        else:
            i += 1
    return [[w, round(a, 3), round(b, 3)] for w, (a, b) in zip(want, times)], sm.ratio()


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        profile = json.load(f)
    # The transcriber gets its audio as an array and needs no decoder; a torchcodec that does
    # not match the installed torch fails to load its DLLs, so it is kept out of the way.
    sys.modules["torchcodec"] = None
    import intonation                       # (the file beside this one)
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    from voxcpm import VoxCPM

    denoise = bool(profile.get("denoise", True))
    model = VoxCPM.from_pretrained(profile.get("model", "openbmb/VoxCPM2"), load_denoiser=denoise, optimize=False)
    native = model.tts_model.sample_rate
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en",
                   device=0 if torch.cuda.is_available() else -1)
    voice = {k: profile[p] for k, p in (("prompt_wav_path", "prompt_wav"), ("prompt_text", "prompt_text"),
                                        ("reference_wav_path", "reference_wav")) if profile.get(p)}
    sample, rate = sf.read(profile.get("prompt_wav") or profile["reference_wav"], dtype="float32", always_2d=True)
    usual = intonation.usual_pitch(resample_poly(sample.mean(1), intonation.RATE, rate))
    reply({"ready": True})

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            job = json.loads(line)
            say, best = job["say"], None
            for attempt in range(5):
                seed = (zlib.crc32(say.encode("utf-8")) + attempt) % (2 ** 31)
                torch.manual_seed(seed)
                np.random.seed(seed % (2 ** 32))
                wav = np.asarray(model.generate(text=say, cfg_value=float(profile.get("cfg_value", 2.0)),
                                                inference_timesteps=int(profile.get("inference_timesteps", 10)),
                                                denoise=denoise, **voice), np.float32)
                w16 = resample_poly(wav, 16000, native).astype(np.float32)
                got = asr({"raw": w16, "sampling_rate": 16000}, return_timestamps="word")
                heard = [(c["text"], c["timestamp"][0], c["timestamp"][1] or len(wav) / native)
                         for c in got["chunks"] if c["timestamp"][0] is not None]
                words, ratio = lay_words(say, heard, len(wav) / native)
                rises = intonation.rising(w16, say, words, usual)
                right = ratio >= 0.9
                # the right words come first, then how they are said. (The transcript writes "eight
                # hundred" as 800: such a line never matches, and is still judged by its ending.)
                score = (right, 0.0 if right else ratio, -max((h for _, h in rises), default=0.0))
                print(f"take {attempt + 1}: match {ratio:.2f}, ends high {rises}: {say!r}", flush=True)
                if best is None or score > best[0]:
                    best = (score, ratio, wav, words, got["text"].strip(), rises)
                if not rises and (right or attempt >= 2):
                    break
            _, ratio, wav, words, text, rises = best
            rate = int(job.get("rate", native))
            if rate != native:
                wav = resample_poly(wav, rate, native).astype(np.float32)
            wav = wav * (0.7 / max(1e-6, float(np.abs(wav).max())))
            sf.write(job["wav"], wav, rate, subtype="PCM_16")
            with open(job["wav"][:-4] + ".words.json", "w", encoding="utf-8") as f:
                json.dump(words, f)
            reply({"ok": True, "match": round(ratio, 3), "heard": text, "rises": [s for s, _ in rises]})
        except Exception as e:  # noqa: BLE001  (the reply carries it to Narration)
            reply({"ok": False, "error": repr(e), "trace": traceback.format_exc()})


if __name__ == "__main__":
    main()
