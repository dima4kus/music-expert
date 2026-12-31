"""Пилот построения интервала и доминантсептаккорда в тесном расположении."""
import re
from music21 import interval, key, pitch, roman

NOTES = dict(zip("до ре ми фа соль ля си".split(), "CDEFGAB"))
INTERVALS = {
    "малую терцию": "m3", "большую терцию": "M3",
    "чистую кварту": "P4", "чистую квинту": "P5",
    "м3": "m3", "б3": "M3", "ч4": "P4", "ч5": "P5",
}
CHORDS = {"7": 0, "65": 1, "43": 2, "2": 3}
NOTE = r"(до|ре|ми|фа|соль|ля|си)(?:[- ]?(диез|бемоль))?"


def parse(text):
    text = " ".join(text.lower().strip(" .!?").split())
    text = re.sub(r"^построй(?:те)? ", "", text)
    text = text.replace("доминантовый квинтсекстаккорд", "d65")
    match = re.fullmatch(r"([dvд])(65|43|7|2) в " + NOTE + r" (мажоре|миноре)", text)
    if match:
        _, figure, note, accidental, mode = match.groups()
        return dict(intent="build_chord", key=note_name(note, accidental),
                    mode="minor" if mode == "миноре" else "major",
                    chord="dominant_seventh", inversion=CHORDS[figure])
    match = re.fullmatch(r"(.+?) (вверх|вниз) от (?:ноты )?" + NOTE, text)
    if match:
        label, direction, note, accidental = match.groups()
        size = INTERVALS.get(label.replace(".", ""))
        if size:
            return dict(intent="build_interval", note=note_name(note, accidental),
                        interval=size, direction="up" if direction == "вверх" else "down")
    raise ValueError("Уточните задание. Примеры: «м3 вверх от ре», «D65 в ля миноре».")


def note_name(note, accidental):
    return NOTES[note] + {None: "", "диез": "#", "бемоль": "b"}[accidental]


def solve(command):
    if command["intent"] == "build_chord" and command["chord"] == "dominant_seventh":
        figure = next(k for k, v in CHORDS.items() if v == command["inversion"])
        tonality = key.Key(command["key"].replace("b", "-"), command["mode"])
        names = roman.RomanNumeral("V" + figure, tonality).pitchNames
    elif command["intent"] == "build_interval":
        start = pitch.Pitch(command["note"].replace("b", "-"))
        size = command["interval"]
        sign = {"up": "", "down": "-"}[command["direction"]]
        end = interval.Interval(size[0] + sign + size[1:]).transposePitch(start)
        names = [start.name, end.name]
    else:
        raise ValueError("Неизвестная команда")
    return [name.replace("-", "b") for name in names]
