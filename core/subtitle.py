def format_time(t):

    t = max(float(t), 0.0)

    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))

    if ms == 1000:
        s += 1
        ms = 0

    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def generate_srt(segments):

    srt = ""
    index = 1
    last_end = 0.0

    for seg in segments:

        text = (seg.get("text") or "").strip()

        if not text:
            continue

        # Players drop the rest of the file when cues go backwards, so clamp
        # rather than trust the caller.
        start = max(float(seg["start"]), last_end)
        end = max(float(seg["end"]), start)
        last_end = end

        srt += f"{index}\n"
        srt += f"{format_time(start)} --> {format_time(end)}\n"
        srt += f"{text}\n\n"

        index += 1

    return srt
