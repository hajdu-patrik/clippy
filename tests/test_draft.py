from clippy import highlights, pipeline
from clippy.highlights import find_highlights, respeak
from clippy.pipeline import Options, Project
from clippy.storage import Storage
from clippy.transcribe import all_words, draft_model, fill, holes, merge_spans, missing, snap, splice


def seg(text, start, end):
    words = text.split()
    step = (end - start) / len(words)
    return {"start": start, "end": end, "text": text,
            "words": [{"word": w, "start": round(start + k * step, 3), "end": round(start + (k + 1) * step - 0.05, 3),
                       "p": 0.9} for k, w in enumerate(words)]}


SEGMENTS = [seg("Egy kettő.", 0.0, 2.0), seg("Három négy.", 3.0, 5.0), seg("Öt hat.", 7.0, 9.0)]


def test_only_the_parts_not_heard_again_yet_are_missing():
    assert missing([[10.0, 20.0]], 5.0, 25.0) == [(5.0, 10.0), (20.0, 25.0)]
    assert missing([[10.0, 20.0]], 12.0, 18.0) == []
    assert missing([], 1.0, 4.0) == [(1.0, 4.0)]
    assert missing([[0.0, 3.8]], 0.0, 4.0) == []


def test_a_stretch_widens_to_the_silences_around_its_lines():
    assert snap(SEGMENTS, 3.5, 4.0, 10.0) == (2.0, 7.0)
    assert snap(SEGMENTS, 0.5, 1.0, 10.0) == (0.0, 3.0)
    assert snap(SEGMENTS, 8.0, 8.5, 10.0) == (5.0, 10.0)
    assert snap(SEGMENTS, 5.5, 6.5, 10.0) is None


def test_the_second_take_replaces_only_the_lines_inside():
    fresh = [seg("Három, négy!", 3.1, 4.9)]
    out = splice(SEGMENTS, fresh, 2.0, 7.0)
    assert [s["text"] for s in out] == ["Egy kettő.", "Három, négy!", "Öt hat."]


def test_touching_stretches_merge():
    assert merge_spans([(5.0, 7.0), (0.0, 3.0), (2.0, 4.0)]) == [(0.0, 4.0), (5.0, 7.0)]


def test_sentences_of_the_second_take_keep_their_speakers():
    old = [{"start": 0.0, "end": 4.0, "speaker": "A"}, {"start": 4.0, "end": 9.0, "speaker": "B"}]
    fresh = [{"start": 0.1, "end": 2.0}, {"start": 2.1, "end": 3.9}, {"start": 4.2, "end": 8.8}]
    assert [s["speaker"] for s in respeak(fresh, old)] == ["A", "A", "B"]
    assert respeak(fresh, [{"start": 0.0, "end": 9.0}]) == fresh


class Picker:
    backend, parallel = "ollama", 1

    def describe(self):
        return "picker"

    def chat_json(self, system, user, think=False, schema=None):
        if schema is highlights.CLIPS_SCHEMA:
            return {"clips": [{"start": 20.0, "end": 45.0, "score": 90, "title": "t", "description": "d"}]}
        return {"clips": []}


def talk(shift=0.0):
    words, t = [], 0.0
    for n in range(40):
        for k, w in enumerate(f"Ez a {n}. mondat itt.".split()):
            words.append({"word": w, "start": round(t + shift, 3), "end": round(t + shift + 0.3, 3), "p": 1.0})
            t += 0.4
        t += 0.6
    return words


def test_the_chosen_clips_are_settled_on_the_second_take():
    draft = talk()
    transcript = {"language": "hu", "segments": [{"words": draft}], "duration": draft[-1]["end"] + 1}
    plain = find_highlights(transcript, Picker(), max_clips=1, min_len=15, max_len=40)
    asked = []
    better = talk(0.25)

    def refine(spans):
        asked.append(spans)
        return better

    [clip] = find_highlights(transcript, Picker(), max_clips=1, min_len=15, max_len=40, refine=refine)
    assert len(asked) == 2 and asked[0][0][0] <= clip.start - 29 and asked[0][0][1] >= clip.end
    assert asked[1] == [(clip.start, clip.end)]
    assert abs(clip.start - plain[0].start - 0.25) < 0.01 and abs(clip.end - plain[0].end - 0.25) < 0.01


def test_without_a_draft_nothing_is_heard_again(tmp_path):
    project = Project("video.mp4", Options(align=False), Storage(tmp_path / "data", tmp_path / "lib"))
    assert project.refine([(0.0, 5.0)]) is None


def test_each_stretch_of_a_draft_is_heard_again_once(tmp_path, monkeypatch):
    storage = Storage(tmp_path / "data", tmp_path / "lib")
    project = Project("video.mp4", Options(align=False), storage)
    project._stem = "video"
    project.transcript = {"language": "hu", "duration": 10.0, "segments": SEGMENTS}
    project.words = all_words(project.transcript)
    path = storage.cache("transcripts") / "video.x.large-v3.json"
    project._second = {"path": path, "src": tmp_path / "voice.flac", "model": "large-v3", "device": "cuda",
                       "language": "hu", "vocab": "", "done": []}
    heard = []

    def retake(src, spans, model, device, language, vocab, gpu, reference):
        assert [w["word"] for w in reference] == ["Egy", "kettő.", "Három", "négy.", "Öt", "hat."]
        heard.extend(spans)
        return [[seg("Három, négy!", 3.1, 4.9)] for _ in spans]

    monkeypatch.setattr(pipeline, "retake", retake)
    words = project.refine([(3.2, 4.0)])
    assert heard == [(2.0, 7.0)]
    assert [w["word"] for w in words] == ["Egy", "kettő.", "Három,", "négy!", "Öt", "hat."]
    assert project.refine([(3.0, 6.0)]) == words and len(heard) == 1
    again = Project("video.mp4", Options(align=False), storage)
    again._stem, again.transcript = "video", project.transcript
    again._second = {**project._second, "done": []}
    assert [w["word"] for w in again.refine([(3.4, 4.5)])] == [w["word"] for w in words] and len(heard) == 1


def test_a_second_take_that_left_words_out_gets_them_from_the_first():
    first = [w for s in [seg("a b c d e f g h", 10.0, 18.0)] for w in s["words"]]
    second = [seg("A b.", 10.0, 12.0), seg("H.", 17.0, 18.0)]
    assert holes([w for s in second for w in s["words"]], first, 9.0, 19.0) == [(11.5, 17.45)]
    filled = fill(second, first, 9.0, 19.0)
    assert [w["word"] for s in filled for w in s["words"]] == ["A", "b.", "c", "d", "e", "f", "g", "H."]
    assert holes([w for s in filled for w in s["words"]], first, 9.0, 19.0) == []


def test_a_hole_inside_one_line_splits_it():
    first = [w for s in [seg("a b c d e f g h i j", 0.0, 10.0)] for w in s["words"]]
    line = seg("A b.", 0.0, 2.0)
    line["words"] += [{"word": "J.", "start": 9.0, "end": 9.9, "p": 0.9}]
    filled = fill([line], first, 0.0, 10.0)
    assert [w["word"] for s in filled for w in s["words"]] == ["A", "b.", "c", "d", "e", "f", "g", "h", "i", "J."]
    starts = [w["start"] for s in filled for w in s["words"]]
    assert starts == sorted(starts)


def test_a_few_missing_words_are_no_hole():
    first = [w for s in [seg("a b c d", 0.0, 4.0)] for w in s["words"]]
    assert holes([], first, 0.0, 5.0) == []


def test_the_draft_model_setting(monkeypatch):
    monkeypatch.delenv("CLIPPY_WHISPER_DRAFT", raising=False)
    assert draft_model() == "large-v3-turbo"
    for value in ("off", "0", "", "None"):
        monkeypatch.setenv("CLIPPY_WHISPER_DRAFT", value)
        assert draft_model() == ""
    monkeypatch.setenv("CLIPPY_WHISPER_DRAFT", "large-v3-turbo")
    assert draft_model() == "large-v3-turbo"


def prepared(tmp_path, monkeypatch, device):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"x")
    used = []

    def fake_transcribe(key, cache, model_name, **kw):
        used.append(model_name)
        return {"language": "hu", "duration": 10.0, "segments": SEGMENTS}

    monkeypatch.delenv("CLIPPY_WHISPER_DRAFT", raising=False)
    monkeypatch.setattr(pipeline, "fetch", lambda source, downloads: (video, "Talk"))
    monkeypatch.setattr(pipeline, "probe_media", lambda path: {"audio": True})
    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "resolve_model", lambda name, dev: ("large-v3", device))
    project = Project(str(video), Options(isolate="off", align=False), Storage(tmp_path / "data", tmp_path / "lib"))
    return project.prepare(), used


def test_on_the_gpu_the_whole_video_is_heard_with_the_draft_model(tmp_path, monkeypatch):
    project, used = prepared(tmp_path, monkeypatch, "cuda")
    assert used == ["large-v3-turbo"] and project._second["model"] == "large-v3"


def test_on_the_cpu_there_is_no_draft(tmp_path, monkeypatch):
    project, used = prepared(tmp_path, monkeypatch, "cpu")
    assert used == ["auto"] and project.refine([(0.0, 5.0)]) is None


def test_a_clip_that_moved_past_the_second_take_is_settled_on_the_words_heard_last():
    draft = talk()
    transcript = {"language": "hu", "segments": [{"words": draft}], "duration": draft[-1]["end"] + 1}
    plain = find_highlights(transcript, Picker(), max_clips=1, min_len=15, max_len=40)
    takes = iter([talk(0.25), talk(0.5)])
    [clip] = find_highlights(transcript, Picker(), max_clips=1, min_len=15, max_len=40, refine=lambda spans: next(takes))
    assert abs(clip.start - plain[0].start - 0.5) < 0.01 and abs(clip.end - plain[0].end - 0.5) < 0.01
