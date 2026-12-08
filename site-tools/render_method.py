"""Render sequence-first GIFs and matching seekable MP4s for the IRMA website."""

from functools import lru_cache
from pathlib import Path
import math
import subprocess

from PIL import Image, ImageDraw, ImageFont

DESTINATION = Path(__file__).resolve().parents[1] / "docs" / "assets"
SIZES = {"forecast": (720, 576), "classification": (720, 496)}
FPS = 20
DURATIONS = {"forecast": 21.5, "classification": 10}
INK, MUTED, BLUE, RED = "#172536", "#576779", "#245ad2", "#b43343"
FIELDS = {
    "time": ("#e8f0ff", "#315cb0"),
    "horizon": ("#f0eaff", "#7450ab"),
    "value": ("#fff1df", "#94601c"),
    "channel": ("#e2f4ef", "#227463"),
}
OBSERVATIONS = [(1, 2.1, 1), (2, 0.4, 2), (4, 1.7, 1)]
REQUESTS = [(8, None, 1), (13, None, 2)]  # Forecast origin t_f = 5 h.
SUBSCRIPTS = "₁₂₃₄₅"
MODEL_TOP = {"forecast": 285, "classification": 220}
MODEL_HEIGHT = 94
TOKEN_TOP = {"forecast": (245, 416), "classification": (210, 351)}
FORECAST_INTRO = 5.6
ARROW_START, OUTPUT_START = 4.35, 5.9
STAGES = {
    "forecast": [(0, "Start with observation tokens"),
                 (2, "v₄ in 3 hours?"),
                 (5, "v₅ in 8 hours?"),
                 (8, "One shared Transformer"),
                 (11.5, "One distribution per request"),
                 (15, "From distributions to forecast values")],
    "classification": [(0, "One sequence per record"),
                       (5.9, "Class probabilities per record")],
}
STAGE_TIMES = {"forecast": [0, 8.75, 14.8, 20], "classification": [0, 3.7, 5.25, 8.5]}
# Illustrative distributions, not outputs from an experimental run.
BIN_CENTERS = [0.3 * i for i in range(13)]
# Roughly bell-shaped, with slightly uneven shoulders and asymmetric tails.
BIN_WEIGHTS = [[.3, .9, 2.5, 5, 8.8, 12.2, 14, 11.4, 8.6, 5.8, 2.9, 1.2, .4],
               [.2, 1.1, 3.9, 8.5, 12.7, 14.2, 10.5, 6.4, 3.2, 1.3, .5, .2, 0]]
PROBABILITIES = [[w / sum(weights) for w in weights] for weights in BIN_WEIGHTS]
PREDICTIONS = [sum(p * v for p, v in zip(probs, BIN_CENTERS)) for probs in PROBABILITIES]
CLASS_PROBABILITIES = [.12, .65, .23]


def smooth(time, start, end):
    u = max(0, min(1, (time - start) / (end - start)))
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


@lru_cache(None)
def font(size, bold=False):
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf", max(1, round(size * 2)))


class Canvas:
    """Draw at 2× resolution for smooth labels and motion."""

    def __init__(self, task):
        self.size = SIZES[task]
        self.image = Image.new("RGB", (self.size[0] * 2, self.size[1] * 2), "white")
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, text, size=24, color=INK, bold=False, anchor="mm"):
        self.draw.text((x * 2, y * 2), text, fill=color, font=font(size, bold), anchor=anchor)

    def subscript_text(self, x, y, base, subscript, suffix, size=24, color=INK):
        # Lower a smaller glyph: Unicode has no subscript letter f.
        parts = [(base, size, 0), (subscript, size*.68, size*.22), (suffix, size, 0)]
        widths = [font(part_size).getlength(text)/2 for text, part_size, _ in parts]
        x -= sum(widths)/2
        for (text, part_size, offset), width in zip(parts, widths):
            self.text(x+width/2, y+offset, text, part_size, color)
            x += width

    def box(self, x, y, w, h, fill, outline=None, radius=8):
        self.draw.rounded_rectangle((x * 2, y * 2, (x + w) * 2, (y + h) * 2),
                                    radius=radius * 2, fill=fill, outline=outline, width=2)

    def line(self, x1, y1, x2, y2, color="#aab7c7", width=2):
        self.draw.line((x1 * 2, y1 * 2, x2 * 2, y2 * 2), fill=color, width=max(1, round(width * 2)))

    def arrow(self, x1, y1, x2, y2, color="#8a9aad"):
        self.line(x1, y1, x2, y2, color)
        angle = math.atan2(y2 - y1, x2 - x1)
        for delta in [-0.5, 0.5]:
            self.line(x2, y2, x2 - 10 * math.cos(angle + delta), y2 - 10 * math.sin(angle + delta), color)

    def dot(self, x, y, radius=7, color=RED):
        self.draw.ellipse(((x-radius)*2, (y-radius)*2, (x+radius)*2, (y+radius)*2), fill=color)

    def brace(self, left, right, y, label):
        """A shallow underbrace, with its label centered below the cusp."""
        middle = (left+right)/2
        segments = [
            [(left,y), (left,y+6), (left+3,y+6), (left+8,y+6)],
            [(left+8,y+6), (middle-12,y+6), (middle,y+6), (middle,y+12)],
            [(middle,y+12), (middle,y+6), (middle+12,y+6), (right-8,y+6)],
            [(right-8,y+6), (right-3,y+6), (right,y+6), (right,y)],
        ]
        points = []
        for controls in segments:
            for step in range(21):
                u = step/20
                weights = [(1-u)**3, 3*(1-u)**2*u, 3*(1-u)*u*u, u**3]
                points.append(tuple(2*sum(w*p[axis] for w,p in zip(weights,controls)) for axis in (0,1)))
        self.draw.line(points, fill=MUTED, width=3, joint="curve")
        self.text(middle, y+23, label, 17, MUTED)

    def reveal(self, previous, amount):
        self.image = Image.blend(previous, self.image, amount)
        self.draw = ImageDraw.Draw(self.image)

    def finish(self):
        return self.image.resize(self.size, Image.Resampling.LANCZOS)


def fields_for(task):
    return ["time", "horizon", "value", "channel"] if task == "forecast" else ["time", "value", "channel"]


def values_for(task, i):
    events = OBSERVATIONS + (REQUESTS if task == "forecast" else [])
    t, value, channel = events[i]
    sub = SUBSCRIPTS[i]
    values = {"time": f"t{sub}={t}", "value": f"v{sub}={value}", "channel": f"c{sub}={channel}"}
    if task == "forecast":
        values["horizon"] = "∅"
    if i >= 3:
        values.update(time="t_f=5", horizon=f"h{sub}={t-5}", value="∅")
    return values


def layout(task):
    # Equal-width fields and 12 px gaps keep all five forecasting tokens aligned.
    if task == "forecast":
        return [136, 248, 360, 472, 584], [100]*5, 32
    return [220, 360, 500], [112, 112, 112], 40


def model_time(task, time):
    return time-FORECAST_INTRO if task == "forecast" else time


def sequence_geometry(task, time):
    """Introduce requests in empty space, shifting the four-token sequence first."""
    centers, widths, height = layout(task)
    horizon, visibility = 0, [1, 1, 1]
    if task == "forecast":
        horizon = smooth(time, 2.9, 3.65)
        shift = smooth(time, 3.95, 4.7)
        align = smooth(time, 6.8, 7.6)
        # The first prompt is to the right of all observations. After it becomes
        # a token, shift the four columns left to open space for the next prompt.
        first = [220, 344, 468, 616]
        shifted = [140, 264, 388, 510]
        centers = [lerp(lerp(x, shifted[i], shift), centers[i], align) for i, x in enumerate(first)] + [
            lerp(640, centers[4], align)]
        widths = [lerp(112, width, horizon) for width in widths]
        height = lerp(40, height, horizon)
        visibility += [smooth(time, 3.15, 3.85), smooth(time, 5.8, 6.6)]
    # Make a little room for the underbraces when the sequence moves below the model.
    height -= (2 if task == "forecast" else 5)*smooth(model_time(task,time), 2.4, 3.2)
    return centers, widths, height, horizon, visibility


def sequence(c, task, time):
    local = model_time(task, time)
    centers, widths, height, horizon, visibility = sequence_geometry(task, time)
    top = lerp(*TOKEN_TOP[task], smooth(local, 2.4, 3.2))
    # Value and channel slide down as the new horizon row opens between time/value.
    slots = {"time": 0, "horizon": 1, "value": 1+horizon, "channel": 2+horizon}
    labels = c.image.copy()
    for field in fields_for(task):
        previous = c.image.copy()
        c.text(centers[0]-widths[0]/2-10, top+(slots[field]+.5)*height, field, 17, MUTED, anchor="rm")
        if field == "horizon":
            c.reveal(previous, horizon)
    c.reveal(labels, 1-smooth(local, 2.4, 2.85))
    brace_y = top+(3+horizon)*height+4
    c.brace(centers[0]-widths[0]/2, centers[2]+widths[2]/2, brace_y, "observations")
    if task == "forecast":
        previous = c.image.copy()
        # Do not recenter the label as the fifth token fades in. Expand the brace
        # and move its label only during the full-sequence alignment afterward.
        request_right = lerp(centers[3]+widths[3]/2, centers[4]+widths[4]/2, smooth(time,6.8,7.6))
        c.brace(centers[3]-widths[3]/2, request_right, brace_y, "requests")
        c.reveal(previous, visibility[3])
    for i, center in enumerate(centers):
        if visibility[i] == 0:
            continue
        # Keep every token readable below the model through the final output.
        previous = c.image.copy()
        for field in fields_for(task):
            fill, color = FIELDS[field]
            expansion = horizon if field == "horizon" else 1
            if expansion < .01:
                continue
            row = c.image.copy()
            c.box(center-widths[i]/2, top+slots[field]*height,
                  widths[i], max(.1, height*expansion-2), fill, color, radius=5)
            label = values_for(task, i)[field]
            label_y = top+(slots[field]+expansion/2)*height
            if field == "time" and i >= 3:
                c.subscript_text(center, label_y, "t", "f", label.split("f", 1)[1], 19, color)
            else:
                c.text(center, label_y, label, 19, color)
            if field == "horizon":
                c.reveal(row, smooth(expansion, .25, 1))
        c.reveal(previous, visibility[i])


def transformer(c, task, time):
    centers, widths, _ = layout(task)
    left, width = (centers[0]-widths[0]/2, centers[-1]+widths[-1]/2-centers[0]+widths[0]/2) if task == "forecast" else (164, 392)
    top = MODEL_TOP[task]
    previous = c.image.copy()
    # After a short pause, connect each stationary token to the Transformer.
    for i, center in enumerate(centers):
        progress = smooth(time, ARROW_START+i*.08, ARROW_START+.50+i*.08)
        if progress > 0:
            before_arrow = c.image.copy()
            start = TOKEN_TOP[task][1]-7
            c.arrow(center, start, center, top+MODEL_HEIGHT+5)
            c.reveal(before_arrow, progress)
    c.box(left, top, width, MODEL_HEIGHT, "#edf3ff", "#a4bbe4", 14)
    c.text(360, top+47, "Transformer", 28, BLUE, True)
    c.reveal(previous, smooth(time, 2.65, 3.2))


def distribution(c, index, cx, cy, scale, time):
    """Collapse to the expectation, then carry its x-axis number into the readout."""
    collapse = smooth(time, 9.4, 10.7)
    finish = smooth(time, 10.7, 11.6)
    width, height = 104*scale, lerp(175, 108, smooth(time, 11.6, 11.95))*scale
    left, top = cx-width/2, cy-height/2
    c.box(left, top, width, height, "#fff7f6", "#d68e97", 12*scale)
    previous = c.image.copy()
    sub, horizon = SUBSCRIPTS[index+3], REQUESTS[index][0]-5
    plot_top = cy-87.5*scale
    c.text(cx, plot_top+18*scale, f"v̂{sub}", 20*scale, RED, True)
    c.text(cx, plot_top+41*scale, f"in {horizon} hours", 14*scale, RED)
    plot_left, plot_right = left+13*scale, left+width-13*scale
    axis_y = plot_top+133*scale
    mean_x = lerp(plot_left, plot_right, PREDICTIONS[index]/BIN_CENTERS[-1])
    c.line(plot_left-7*scale, axis_y, plot_right+7*scale, axis_y, "#ba8d94")
    ticks = c.image.copy()
    for value in [0, 1.8, 3.6]:
        x = lerp(plot_left, plot_right, value/BIN_CENTERS[-1])
        c.line(x, axis_y, x, axis_y+4*scale, "#ba8d94")
        c.text(x, axis_y+15*scale, f"{value:g}", 12*scale, MUTED)
    c.reveal(ticks, 1-smooth(collapse, 0, .3))
    bars = c.image.copy()
    probs = PROBABILITIES[index]
    for value, probability in zip(BIN_CENTERS, probs):
        if probability == 0:
            continue
        x = lerp(lerp(plot_left, plot_right, value/BIN_CENTERS[-1]), mean_x, collapse)
        bar_width = lerp(4, 1.5, collapse)*scale
        bar_height = probability/max(probs)*62*scale*smooth(time, OUTPUT_START+.35, OUTPUT_START+1.15)
        c.box(x-bar_width/2, axis_y-bar_height, bar_width, max(.1, bar_height), RED, radius=1*scale)
    c.reveal(bars, 1-smooth(collapse, .65, 1))
    point = c.image.copy()
    c.line(mean_x, axis_y-67*scale, mean_x, axis_y, RED, 1)
    c.dot(mean_x, axis_y, 5*scale)
    c.reveal(point, smooth(collapse, 0, .3))
    c.reveal(previous, 1-finish)
    # Keep the same number visible throughout its journey off the x-axis.
    number, prefix = f"{PREDICTIONS[index]:.1f}", f"v̂{sub} = "
    final_size = 19*scale
    prefix_width = font(final_size, True).getlength(prefix)/2
    number_width = font(final_size, True).getlength(number)/2
    number_x = lerp(mean_x, cx+prefix_width/2, finish)
    number_y = lerp(axis_y+15*scale, cy-9*scale, finish)
    previous = c.image.copy()
    c.text(number_x, number_y, number, lerp(15, 19, finish)*scale, RED, True)
    c.reveal(previous, smooth(collapse, .1, .5))
    previous = c.image.copy()
    c.text(cx-number_width/2, cy-9*scale, prefix, final_size, RED, True)
    c.text(cx, cy+25*scale, f"in {horizon} hours", 15*scale, MUTED)
    c.reveal(previous, smooth(finish, .6, 1))


def class_distribution(c, cx, cy, scale, time):
    """Illustrate a three-class readout with normalized, labeled probabilities."""
    c.box(cx-130*scale, cy-69*scale, 260*scale, 138*scale,
          "#edf3ff", "#a4bbe4", 12*scale)
    axis_y = cy+38*scale
    c.line(cx-110*scale, axis_y, cx+110*scale, axis_y, "#a4bbe4")
    growth = smooth(time, OUTPUT_START+.35, OUTPUT_START+1.15)
    for i, probability in enumerate(CLASS_PROBABILITIES):
        x = cx+(i-1)*80*scale
        height = probability/max(CLASS_PROBABILITIES)*70*scale*growth
        c.box(x-20*scale, axis_y-height, 40*scale, max(.1, height), BLUE, radius=3*scale)
        c.text(x, axis_y-height-12*scale, f"{probability:.2f}", 19*scale, BLUE, True)
        c.text(x, axis_y+18*scale, f"Class {i+1}", 15*scale, MUTED)


def outputs(c, task, time):
    emerge = smooth(time, OUTPUT_START, OUTPUT_START+.8)
    if emerge == 0:
        return
    previous = c.image.copy()
    centers = layout(task)[0][3:] if task == "forecast" else [360]
    model_top = MODEL_TOP[task]
    for i, final_x in enumerate(centers):
        cx = final_x-(4*emerge if task == "forecast" and i == 1 else 0)
        cy = lerp(model_top+45, 165 if task == "forecast" else 125, emerge)
        scale = lerp(.12, 1, emerge)
        half_height = (lerp(175, 108, smooth(time, 11.6, 11.95)) if task == "forecast" else 138)*scale/2
        if cy+half_height < model_top-8:
            c.arrow(cx, model_top, cx, cy+half_height+7, RED if task == "forecast" else BLUE)
        if task == "forecast":
            distribution(c, i, cx, cy, scale, time)
        else:
            class_distribution(c, cx, cy, scale, time)
    c.reveal(previous, emerge)


def heading(c, task, time):
    if task == "forecast" and 2 <= time < 8:
        previous = c.image.copy()
        c.text(360, 33, "Request for future values", 23, INK, True)
        c.reveal(previous, smooth(time, 2, 2.18)*(1-smooth(time, 7.82, 8)))
    stages = STAGES[task]
    active = max(i for i, (start, _) in enumerate(stages) if time >= start)
    start, title = stages[active]
    opacity = smooth(time, start, start+.18) if active else 1
    if active+1 < len(stages):
        end = stages[active+1][0]
        opacity *= 1-smooth(time, end-.18, end)
    previous = c.image.copy()
    if task == "forecast" and active in (1, 2):
        # Requests are introduced right above their own columns, not at the top.
        centers, _, _, _, _ = sequence_geometry(task, time)
        c.text(centers[active+2], TOKEN_TOP[task][0]-62, title, 19, RED, True)
    else:
        c.text(360, 33, title, 23, INK, True)
    c.reveal(previous, opacity)


def animation_time(task, time):
    """Lengthen only the request introduction, from 6 to 7.5 seconds."""
    if task == "forecast" and time > 2:
        return 2+(time-2)/1.25 if time < 9.5 else time-1.5
    return time


def frame(task, time):
    time = animation_time(task, time)
    c = Canvas(task)
    local = model_time(task, time)
    sequence(c, task, time)
    outputs(c, task, local)
    # Draw last so emerging outputs start behind the Transformer.
    transformer(c, task, local)
    heading(c, task, time)
    return c.finish()


def render(task):
    duration = DURATIONS[task]
    size = SIZES[task]
    contact = Image.new("RGB", (size[0]*4, size[1]), "white")
    for i, time in enumerate(STAGE_TIMES[task]):
        image = frame(task, time)
        image.save(DESTINATION / f"{task}-step-{i}.png")
        contact.paste(image, (size[0]*i, 0))
    palette = contact.quantize(colors=128)
    # The browser uses MP4 for real seeking; downloads remain genuine GIFs.
    video = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(DESTINATION / f"{task}.mp4")
    ], stdin=subprocess.PIPE)
    frames = []
    for n in range(round(FPS*duration)):
        image = frame(task, n/FPS)
        video.stdin.write(image.tobytes())
        frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    video.stdin.close()
    if video.wait():
        raise RuntimeError("Video rendering failed")
    frames[0].save(DESTINATION / f"{task}.gif", save_all=True, append_images=frames[1:],
                   duration=1000//FPS, loop=0, optimize=True, disposal=1)
    print(f"{task}: GIF + MP4, {duration} s, {FPS} fps", flush=True)


if __name__ == "__main__":
    DESTINATION.mkdir(exist_ok=True)
    for task in ["forecast", "classification"]:
        render(task)
