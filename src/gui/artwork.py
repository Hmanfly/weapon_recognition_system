"""Scalable, animated covers and dashboard banners for the three audio skins."""

from math import asin, atan2, cos, degrees, pi, radians, sin, tan

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor, QConicalGradient, QLinearGradient, QPainter, QPainterPath, QPen,
    QPolygonF, QRadialGradient,
)

from .skins import skin_for


def polygon(p, points, brush, edge=None):
    p.setBrush(brush)
    p.setPen(QPen(QColor(edge), 1.25) if edge else Qt.PenStyle.NoPen)
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))


def linear(x1, y1, x2, y2, stops):
    gradient = QLinearGradient(x1, y1, x2, y2)
    for pos, color in stops:
        gradient.setColorAt(pos, QColor(color))
    return gradient


def ray_facet_hit(origin, angle, apex, base):
    """Intersect a rightward ray with the sloping front edge of the prism."""
    slope = tan(angle)
    dx, dy = base[0] - apex[0], base[1] - apex[1]
    along = (origin.y() - apex[1] + slope * (apex[0] - origin.x())) / (dy - slope * dx)
    return QPointF(apex[0] + along * dx, apex[1] + along * dy)


def prism(p, phase):
    apex, left, right = (-26, -156), (-156, 97), (140, 78)
    back_apex, back_left, back_right = [(x + 42, y - 26) for x, y in (apex, left, right)]
    side = linear(0, -160, 125, 75, [(0, "#c9d6ee"), (.23, "#7183a7"),
                                        (.7, "#373d60"), (1, "#67668f")])
    polygon(p, [apex, back_apex, back_right, right], side, "#8998ba")
    polygon(p, [left, right, back_right, back_left], QColor(93, 99, 137, 132))

    face = QPainterPath(QPointF(*apex))
    face.lineTo(QPointF(*left))
    face.lineTo(QPointF(*right))
    face.closeSubpath()
    sheen = .54 + .15 * sin(phase)
    glass = linear(-145, 65, 68, -65, [(0, "#354262"), (.22, "#26324e"),
                                        (sheen, "#40506f"), (sheen + .09, "#515e7c"),
                                        (sheen + .17, "#353e60"), (1, "#242e49")])
    p.fillPath(face, glass)
    p.setPen(QPen(QColor(205, 218, 237, 184), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(face)

    # Angles use the screen's positive-down y axis. The two normals point
    # downstream, first into the glass and then out into air.
    source = QPointF(-278, 32)
    incident = radians(-16 + 6 * sin(phase))
    entry_normal = atan2(apex[0] - left[0], left[1] - apex[1])
    exit_normal = atan2(apex[0] - right[0], right[1] - apex[1])
    glass_index = 1.46
    inside = entry_normal + asin(sin(incident - entry_normal) / glass_index)
    outgoing = exit_normal + asin(glass_index * sin(inside - exit_normal))
    entry = ray_facet_hit(source, incident, apex, left)
    outlet = ray_facet_hit(entry, inside, apex, right)
    for width, alpha in ((5.5, 18), (1.35, 178)):
        p.setPen(QPen(QColor(202, 225, 246, alpha), width))
        p.drawLine(source, entry)
        p.drawLine(entry, outlet)
    p.setPen(QPen(QColor(155, 185, 215, 152), .85))
    p.setBrush(QColor(36, 49, 70))
    p.drawEllipse(source, 3.7, 3.7)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(211, 232, 248))
    p.drawEllipse(source, 1.45, 1.45)

    # Polar interpolation produces continuous dispersion across the fan.
    # Local coordinates keep the white core anchored to the exit facet.
    p.save()
    p.translate(outlet)
    p.rotate(degrees(outgoing))
    spectrum = QConicalGradient(QPointF(), 180)
    for stop, color in ((.467, (148, 138, 215, 0)), (.474, (146, 137, 217, 128)),
                        (.485, (122, 163, 222, 173)), (.495, (126, 195, 198, 166)),
                        (.504, (176, 205, 178, 167)), (.515, (226, 197, 153, 185)),
                        (.525, (215, 157, 147, 152)), (.533, (210, 142, 144, 0))):
        spectrum.setColorAt(stop, QColor(*color))
    polygon(p, [(0, 0), (1600, -346), (1600, 346)], spectrum)
    core = QRadialGradient(QPointF(), 38)
    core.setColorAt(0, QColor(245, 239, 228, 215))
    core.setColorAt(.46, QColor(222, 227, 233, 70))
    core.setColorAt(1, QColor(204, 217, 240, 0))
    polygon(p, [(0, -1), (40, -9), (40, 9), (0, 1)], core)
    p.restore()


def scope(p, phase):
    glass = QRadialGradient(-38, -42, 257)
    glass.setColorAt(0, QColor(68, 109, 95, 52))
    glass.setColorAt(.73, QColor(26, 58, 48, 82))
    glass.setColorAt(1, QColor(4, 20, 19, 165))
    p.setBrush(glass)
    p.setPen(QPen(QColor(127, 169, 150, 94), .9))
    p.drawEllipse(QPointF(), 202, 202)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for radius, alpha in ((170, 51), (193, 85)):
        p.setPen(QPen(QColor(118, 161, 138, alpha), .8))
        p.drawEllipse(QPointF(), radius, radius)
    for i in range(60):
        theta = i * pi / 30
        major = i % 5 == 0
        inner = 176 if major else 182
        p.setPen(QPen(QColor(158, 187, 164, 112 if major else 53), .9))
        p.drawLine(QPointF(inner * cos(theta), inner * sin(theta)),
                   QPointF(186 * cos(theta), 186 * sin(theta)))

    def beam_position(angle):
        return QPointF(139 * sin(3 * angle + .54), 124 * sin(2 * angle))

    def beam_level(angle):
        # Briefly blank the beam once per sweep. Already-lit points decay
        # independently because each segment samples its own exposure time.
        level = min(1., max(0., (cos(angle) + .90) * 8))
        return level * level * (3 - 2 * level)

    trace = QPainterPath(beam_position(0))
    for i in range(1, 241):
        trace.lineTo(beam_position(i * pi / 120))
    p.setPen(QPen(QColor(133, 194, 161, 93), 1.1))
    p.drawPath(trace)

    samples = 32
    persistence = .32
    start = beam_position(phase - persistence)
    for i in range(1, samples + 1):
        fraction = i / samples
        when = phase - (1 - fraction) * persistence
        end = beam_position(when)
        strength = fraction * fraction * beam_level(when)
        p.setPen(QPen(QColor(182, 228, 192, round(211 * strength)), 1.6,
                      Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawLine(start, end)
        start = end
    spot = QRadialGradient(start, 4.5)
    level = beam_level(phase)
    spot.setColorAt(0, QColor(221, 248, 219, round(224 * level)))
    spot.setColorAt(.32, QColor(179, 232, 184, round(105 * level)))
    spot.setColorAt(1, QColor(150, 218, 162, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(spot)
    p.drawEllipse(start, 4.5, 4.5)


def record(p, phase):
    center = QPointF()
    radius = 228
    # A low grazing light catches the raised rim and spreads across the grooves.
    # Both reflections stay in room coordinates as the vinyl turns underneath.
    shadow = QRadialGradient(QPointF(3, 7), radius + 10)
    shadow.setColorAt(.92, QColor(40, 21, 17, 58))
    shadow.setColorAt(1, QColor(40, 21, 17, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(shadow)
    p.drawEllipse(shadow.center(), shadow.radius(), shadow.radius())

    surface = QConicalGradient(center, 26)
    for stop, color in ((0, "#222322"), (.13, "#1b1c1c"), (.23, "#353a39"),
                        (.28, "#525553"), (.32, "#434746"), (.42, "#242726"),
                        (.59, "#1c1c1c"), (.69, "#343330"), (.76, "#46443e"),
                        (.84, "#32322f"), (.95, "#222322"), (1, "#222322")):
        surface.setColorAt(stop, QColor(color))
    p.setPen(QPen(QColor("#282622"), 1.5))
    p.setBrush(surface)
    p.drawEllipse(center, radius, radius)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(224, 221, 198, 92), .9))
    p.drawEllipse(center, 225.5, 225.5)

    # Quiet spaces between tracks break up long runs of parallel grooves.
    for inner, outer in ((84, 106), (112, 139), (146, 180), (186, 219)):
        for r in range(inner, outer, 4):
            p.setPen(QPen(QColor(216, 212, 191, 26 + (r % 3) * 6), .8))
            p.drawEllipse(center, r, r)

    p.save()
    p.rotate(phase * 180 / pi)
    # Short local changes of groove depth turn with the disc. They are most
    # visible as they pass through either of the two stationary light lobes.
    for r, start, span in ((93, 72, 39), (118, 205, 32), (153, 18, 51),
                           (169, 249, 38), (196, 122, 41), (211, 313, 29)):
        angle = phase - (start + span / 2) * pi / 180
        light = cos(angle + 2.15) ** 6
        ink = QColor(225, 219, 194, round(21 + 88 * light))
        for offset, width in ((0, 1.05), (2.1, .65)):
            groove = r + offset
            p.setPen(QPen(ink, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(QRectF(-groove, -groove, 2 * groove, 2 * groove), start * 16, span * 16)

    # Two offset ink plates and an embossed pressing ring on matte label stock.
    label = QRectF(-68, -68, 136, 136)
    p.setPen(QPen(QColor("#211f1c"), 2))
    p.setBrush(QColor("#d8ba8d"))
    p.drawEllipse(label)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#b74c36"))
    p.drawChord(label, 13 * 16, 218 * 16)
    p.setBrush(QColor("#722f2a"))
    p.drawChord(label, 24 * 16, 103 * 16)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 237, 195, 102), .85))
    p.drawArc(QRectF(-60, -60, 120, 120), 24 * 16, 154 * 16)
    p.setPen(QPen(QColor(63, 43, 28, 75), .9))
    p.drawEllipse(center, 22, 22)
    p.restore()

    # A small domed spindle provides a stationary reference at the centre.
    pin = QRadialGradient(QPointF(-1.6, -2), 7)
    pin.setColorAt(0, QColor("#f1e1be"))
    pin.setColorAt(.48, QColor("#a69473"))
    pin.setColorAt(1, QColor("#4a443c"))
    p.setBrush(pin)
    p.setPen(QPen(QColor("#302c25"), 1.4))
    p.drawEllipse(center, 5.5, 5.5)


def draw_cover(widget, *, full):
    skin = skin_for(widget)
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    w,h = widget.width(),widget.height()
    bounds = QRectF(widget.rect())
    if not full:
        clip = QPainterPath()
        clip.addRoundedRect(bounds, skin.radius, skin.radius)
        p.setClipPath(clip)
    if skin.key == "prism":
        p.fillRect(bounds, linear(0, 0, w, h, [(0, "#11192b"), (.53, "#212d46"), (1, "#36364e")]))
        falloff = QRadialGradient(w * .72, h * .62, w * .59)
        falloff.setColorAt(0, QColor(110, 128, 168, 56))
        falloff.setColorAt(1, QColor(102, 116, 158, 0))
        p.fillRect(bounds, falloff)
    elif skin.key == "phosphor":
        p.fillRect(bounds,linear(0,0,w,h,[(0,"#0b1914"),(.58,"#123027"),(1,"#15271a")]))
        for i in range(0,max(w,h)+1,24):
            p.setPen(QPen(QColor(132,206,158,17 if i%120 else 34),1))
            p.drawLine(i,0,i,h)
            p.drawLine(0,i,w,i)
    else:
        p.fillRect(bounds, linear(0, 0, w, h, [(0, "#e4a07b"), (.56, "#d88564"), (1, "#c06a52")]))
        polygon(p, [(0,h*.89),(w*.89,h*.12),(w*1.08,h*.24),(w*.2,h),(0,h)], QColor(248, 209, 164, 98))
    if full:
        x = w * {"prism": .57, "phosphor": .69, "vinyl": .77}[skin.key]
        y = h * (.72 if skin.key == "vinyl" else .67)
    else:
        x, y = w*.76, h*.54
    scale = min(w/570,h/600) if full else min(w/760,h/242)
    p.translate(x,y)
    p.scale(scale,scale)
    {"prism":prism,"phosphor":scope,"vinyl":record}[skin.key](p,widget.phase)
    p.end()

def draw_pane(widget):
    """Continue the sleeve edges across the form, keeping its reading area quiet."""
    skin = skin_for(widget)
    w, h = widget.width(), widget.height()
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if skin.key == "prism":
        wash = QRadialGradient(w*.95, h*.02, w*.82)
        wash.setColorAt(0, QColor(105,104,184,45))
        wash.setColorAt(1, QColor(79,82,151,0))
        p.fillRect(widget.rect(), wash)
        p.setPen(QPen(QColor(177,182,236,38), 1))
        for i in range(6):
            p.drawLine(QPointF(w*(.64+i*.038),0), QPointF(w,h*(.15-i*.014)))
            p.drawLine(QPointF(0,h*(.89+i*.009)), QPointF(w*(.47-i*.045),h))
    elif skin.key == "phosphor":
        p.setPen(QPen(skin.color("hot",65),1))
        for x in range(16,w-15,10):
            tick = 8 if (x-16)%50==0 else 3
            p.drawLine(x,17,x,17+tick)
            p.drawLine(x,h-17,x,h-17-tick)
    else:
        p.setPen(QPen(skin.color("entryRule",135),1))
        for y in (17,21,h-22,h-18):
            p.drawLine(20,y,w-20,y)
        p.fillRect(QRectF(w-52,h-27,32,11),skin.color("primary"))
    p.end()
