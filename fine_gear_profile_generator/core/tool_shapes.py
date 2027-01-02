"""Shapes of the tools that cut the gears FGPG draws: hob / rack, shaper cutter, ball end mill.

Each tool is the one the drawn gear comes from, so that tool and gear cannot disagree:

* **Hob / rack** (``rack_trochoid``, external gears): the tooth of the rack tool in its normal
  plane, which is the normal section of the hob's thread (ISO 21771-1, 9.2), with the tip
  round, the protuberance and its flank (9.2.1) and the secondary flank of a tip chamfer
  (8.2.2).  The tooth has the nominal thickness ``pi m_n / 2`` on its datum line: backlash and
  machining allowance are made by where the hob stands (9.3, 9.5), which
  :class:`ToolShape` gives as the distance of the datum line from the gear's axis.
* **Shaper cutter** (``shaper_trochoid``): the transverse section of the pinion-type cutter
  (clause 11), the gear whose teeth cut the spaces, with the same tip round, protuberance and
  generating centre distance as :mod:`.shaper_fillet` and :mod:`.internal_shaper_fillet`.
* **Ball end mill** (``mating_optimized``): that fillet is not cut by a generating tool.  Given
  is the largest ball that reaches every point of the root: the smallest radius of curvature of
  the concave root *surface*, or less where the ball would touch the other flank.

A gear with a modified flank (relief, slope, crowning) needs a tool whose flank carries the
counterpart: the tool flank is then the curve conjugate to the drawn one, and the tool fits
that gear only.

The part of the tool that cuts nothing is FGPG's choice: the bottom of the tool's tooth space
stands :data:`ROOT_CLEARANCE` x m_n off the gear's tip circle (the tip itself and its round are
not cut by the tool).

Lengths in mm.  Frames: a rack tooth is centred on x = 0, its datum line is y = 0 and its tip
points to +y; a cutter's axis is the origin and a tooth is centred on +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from . import segmentation, shaper_fillet, tool_curves
from .gear_math import involute as _inv
from .gear_space import FLANK_POINTS, RUN_ON, FlankPart, GearSpace, gear_space
from .models import Arc, GearPairParameters, GearPairResult, ShaperCutterParameters, Spline
from .tool_curves import ToolCurve

# Distance (x m_n) of the bottom of the tool's tooth space from the gear's tip circle.
ROOT_CLEARANCE = 0.25
# Least half width (x m_n) of the gap between two teeth of the rack tool at its bottom.
LEAST_GAP = 0.02
# Teeth of the rack tool that are drawn.
RACK_TEETH = 5
# Length (x m_n) of a tool's solid for a gear without a face width.
DEFAULT_LENGTH = 10.0

TOOL_NAMES = {"hob": "hob / rack", "shaper": "shaper cutter", "ball": "ball end mill",
              "skiving": "skiving cutter"}


@dataclass(frozen=True)
class ToolDimension:
    """One main dimension of a tool: key (for files), what it is, value and unit."""

    key: str
    text: str
    value: object
    unit: str = ""

    def line(self) -> str:
        value = self.value
        if isinstance(value, float):
            value = f"{value:.6f}" if self.unit == "mm" else f"{value:.5f}" if self.unit == "deg" else f"{value:.6g}"
        return f"{self.text} = {value}{' ' + self.unit if self.unit else ''}"


@dataclass
class ToolShape:
    """A tool and its main dimensions (see the module for the frames).

    ``half_tooth`` runs from the middle of the tool's tip along one flank to the middle of its
    tooth space.  ``teeth`` is 0 for a rack.  ``screw``: turn of the cutter's section per mm of
    its axis (+z), 0 for a straight one and for the rack, whose section is the normal one.
    """

    kind: str
    gear: GearSpace
    half_tooth: List[ToolCurve] = field(default_factory=list)
    teeth: int = 0
    pitch: float = 0.0
    screw: float = 0.0
    length: float = 0.0
    dimensions: List[ToolDimension] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # The cutting edge and body of a skiving cutter (skiving.SkivingCutter), else None.
    cutter: Optional[object] = None

    @property
    def name(self) -> str:
        return TOOL_NAMES[self.kind]

    def value(self, key: str):
        return next(d.value for d in self.dimensions if d.key == key)

    def lines(self) -> List[str]:
        return [f"{self.name}: {d.line()}" for d in self.dimensions]

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {"tool": self.name}
        out.update({d.key: d.value for d in self.dimensions})
        out["notes"] = list(self.notes)
        return out

    def outline(self) -> List[ToolCurve]:
        """The rack's teeth, or the whole cutter (closed), as one chain.

        Of a ball end mill: nothing (the drawing shows it in the tooth space); of a skiving cutter: one tooth.
        """

        half = self.half_tooth
        if not half:
            return []
        if self.kind == "hob":
            tooth = [c.mirrored("y") for c in reversed(half)] + list(half)
            first = -(RACK_TEETH // 2)
            return [c.moved(shift=((first + k) * self.pitch, 0.0)) for k in range(RACK_TEETH) for c in tooth]
        tooth = [c.mirrored("x") for c in reversed(half)] + list(half)
        return [c.moved(turn=2 * np.pi * k / self.teeth) for k in range(max(self.teeth, 1)) for c in tooth]


# --- Conjugate points -----------------------------------------------------------

def _roll_to_contact(points: np.ndarray, normals: np.ndarray, pitch_radius: float, internal: bool = False):
    """Gear turn at which each point's normal passes through the pitch point ``(pitch_radius, 0)``.

    Returns the turns and the points so turned.  There are two such turns; the one of the mesh is
    where the normal into the space leads away from the gear's axis (of a ring: towards it).
    """

    lever = (points[:, 0] * normals[:, 1] - points[:, 1] * normals[:, 0]) / pitch_radius
    if np.any(np.abs(lever) > 1):
        raise ValueError("a part of the flank cannot be generated by this tool")
    angle = np.pi - np.arcsin(lever) if internal else np.arcsin(lever)
    turn = (angle - np.arctan2(normals[:, 1], normals[:, 0]) + np.pi) % (2 * np.pi) - np.pi
    c, s = np.cos(turn), np.sin(turn)
    return turn, np.column_stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]])


def _conjugate_parts(space: GearSpace, parts: Sequence[FlankPart], to_tool) -> List[np.ndarray]:
    """The tool curves conjugate to the parts of a modified flank, each run on past its corners
    (but not past the start of a flank that the fillet runs into)."""

    out = []
    for k, part in enumerate(parts):
        run = RUN_ON * space.normal_module
        if space.internal:  # from the root inwards to the tip
            lo = part.start + (0.0 if k == 0 and space.joint is not None else run)
            hi = part.end if k == len(parts) - 1 else max(part.end - run, 0.5 * part.end)
        else:
            lo = part.start if k == 0 and space.joint is not None else max(part.start - run, 0.5 * part.start)
            hi = part.end if k == len(parts) - 1 else part.end + run
        points, normals = space.flank(np.linspace(lo, hi, FLANK_POINTS), part)
        out.append(to_tool(points, normals))
    return out


def _joined_to_tip(tip: ToolCurve, plain: np.ndarray, flank: np.ndarray) -> Tuple[ToolCurve, List[np.ndarray]]:
    """Join the tool's tip to the first part of a modified flank.

    ``tip`` is the tip round (or the protuberance flank), ``plain`` the unmodified flank from
    its end on, ``flank`` the modified one, run on past its start.  They meet on the plain
    flank; where the modified flank starts inside the tip curve, that curve ends there.
    """

    found = tool_curves.crossing(plain, flank)
    if found is not None:
        return tip, [plain]
    points = tip.sample(FLANK_POINTS)
    if tip.kind == "line":
        points = points[[0, -1]]
    found = tool_curves.crossing(points, flank)
    if found is None:
        raise ValueError("the modified flank does not meet the tool's tip")
    end = found[0]
    if tip.arc is not None:
        cx, cy, r, a0, a1 = tip.arc
        angle = float(np.arctan2(end[1] - cy, end[0] - cx))
        angle += 2 * np.pi * round((0.5 * (a0 + a1) - angle) / (2 * np.pi))
        cut = tool_curves.arc(tip.role, (cx, cy), r, a0, angle)
    elif tip.kind == "line":
        cut = tool_curves.line(tip.role, tip.start, end)
    else:
        cut = ToolCurve(tip.role, tool_curves.trimmed([points, flank], "tip")[0])
    return cut, []


def _straight_flank(space: GearSpace, to_tool, found: List[np.ndarray]) -> List[ToolCurve]:
    """The piece of the tool's flank between its round and the first of the curved parts ``found``,
    which is set to start at its end: nothing, or the plain flank next to a base circle."""

    points = to_tool(*space.joint_points(41))
    if len(points) > 1:
        found[0][0] = points[-1]
        return [ToolCurve("flank", points)]
    return []


def top_of_round(space: GearSpace) -> float:
    """Where the tool's tip round starts (the parameter of its curve, from its outermost point):
    past it where the rounds of both flanks of the tool's tooth meet."""

    joint = space.joint
    return 0.0 if joint is None else float(joint.first - joint.envelope.start)


def _from_crossing(flank: np.ndarray, start: np.ndarray) -> np.ndarray:
    """The part of ``flank`` (many points) from its point ``start`` on."""

    k = int(np.argmin(np.hypot(*(flank - start).T)))
    ahead = flank[k + 1] - flank[k] if k + 1 < len(flank) else flank[k] - flank[k - 1]
    k += 1 if (start - flank[k]) @ ahead >= 0 else 0
    if k < len(flank) and np.hypot(*(flank[k] - start)) < 1e-9:
        k += 1
    return np.vstack([start, flank[k:]])


# --- Hob / rack -----------------------------------------------------------------

def _hob(space: GearSpace) -> ToolShape:
    p, tooth = space.params, space.tooth
    m, alpha, beta = space.normal_module, space.normal_pressure_angle, space.helix_angle
    section_m = space.section.module
    rho = float(tooth.hob_edge * section_m)
    pr, pr_angle, q = p.protuberance(space.gear_type)
    alpha_pr = float(np.deg2rad(pr_angle))
    raise_q = float(tooth.allowance_raise * section_m)   # the hob stands this much higher (9.3)
    datum = space.reference_radius + space.generating_shift + raise_q
    h_tip = float(datum - (space.reference_radius + section_m * (tooth.shift - tooth.dedendum)))
    tan_a = np.tan(alpha)
    shift = float(space.reference_radius * space.root_turn * np.cos(beta))
    label = f"{space.label}: hob"

    def width(y):  # half thickness of the hob's tooth, main flank
        return 0.25 * np.pi * m - y * tan_a + shift

    y_c = h_tip - rho
    x_c = float(width(y_c) - (rho - pr) / np.cos(alpha))
    if abs(x_c) < 1e-9 * m:
        x_c = 0.0  # a full round tip
    if x_c < 0 and top_of_round(space) == 0:
        raise ValueError(f"{label}: the tip round does not fit on the tooth.")
    # Tip round from its top down to the main or the protuberance flank.
    end = alpha_pr if pr > 0 else alpha
    psi = 0.5 * np.pi - end
    first = 0.0
    if space.joint is not None:  # the round runs to the modified flank, tangent to it
        psi, first = space.joint.touch, space.joint.first
    top = np.array([x_c + rho * np.sin(first), y_c + rho * np.cos(first)])
    tangent = np.array([x_c + rho * np.sin(psi), y_c + rho * np.cos(psi)])
    curves = [tool_curves.line("tip", (0.0, top[1]), top)]
    if rho > 0:
        curves.append(tool_curves.arc("tip_round", (x_c, y_c), rho, 0.5 * np.pi - first, 0.5 * np.pi - psi))
    corner = tangent
    if pr > 0:
        # The protuberance flank runs from the round to the main flank.
        drop = (tangent[0] - width(tangent[1])) / (tan_a - np.tan(alpha_pr))
        if not drop > 0:
            raise ValueError(f"{label}: the protuberance does not stand out of the main flank.")
        corner = np.array([tangent[0] + drop * np.tan(alpha_pr), tangent[1] - drop])
        curves.append(tool_curves.line("protuberance", tangent, corner))

    # Bottom of the hob's tooth space, off the gear's tip circle.
    tip_height = space.tip_radius - datum
    bottom = -(tip_height + ROOT_CLEARANCE * m)
    notes: List[str] = []
    allowance_x = raise_q * tan_a  # the allowance q along the datum line

    def to_hob(points, normals):
        turn, placed = _roll_to_contact(points, normals, space.reference_radius)
        across = (placed[:, 1] - space.reference_radius * turn) * np.cos(beta) - allowance_x
        return np.column_stack([across, datum - placed[:, 0]])

    # Main flank, as curves that run on past the corners between them.
    tip_roll = float(np.sqrt(space.tip_radius ** 2 - space.base_radius ** 2))
    parts = space.flank_parts(tip_roll + RUN_ON * m)
    low = bottom - m
    pieces, roles = [], []
    if parts:
        found = _conjugate_parts(space, parts, to_hob)
        if space.joint is not None:
            curves += _straight_flank(space, to_hob, found)
        else:
            begin = to_hob(*space.flank(np.array([parts[0].start]), parts[0]))[0]
            y_past = min(begin[1], corner[1]) - RUN_ON * m
            plain = np.linspace(corner, [width(y_past), y_past], 41)
            curves[-1], pieces = _joined_to_tip(curves[-1], plain, found[0])
            if not pieces:
                found[0] = _from_crossing(found[0], curves[-1].end)
        pieces += found
        roles += ["flank"] * len(pieces)
        last = pieces[-1]
        slope = (last[-1, 0] - last[-2, 0]) / (last[-2, 1] - last[-1, 1])
        if last[-1, 1] > low:
            extra = np.linspace(0.0, last[-1, 1] - low, 41)[1:, None]
            pieces[-1] = np.vstack([last, last[-1] + extra * np.array([slope, -1.0])])
    else:
        pieces.append(np.array([corner, [width(low), low]]))
        roles.append("flank")
    chamfer = tooth.chamfer
    if chamfer is not None:
        # Secondary flank at alpha_KP0, the straight line that generates the drawn chamfer
        # (an involute of d_bK); the finished chamfer, so without the allowance.
        secondary = _chamfer_tool_flank(space, to_hob)
        secondary[:, 0] += allowance_x
        ends = secondary[[0, -1]]
        step = (ends[1] - ends[0]) / (ends[0, 1] - ends[1, 1])
        pieces.append(np.array([ends[0] - m * step, ends[1] + max(ends[1, 1] - low, 0.0) * step]))
        roles.append("chamfer_flank")
    flank = tool_curves.trimmed(pieces, label) if len(pieces) > 1 else pieces
    bottom = _cut_rack_bottom(flank, 0.5 * np.pi * m - LEAST_GAP * m, bottom, -tip_height, label)
    chamfer_corner = float(flank[-1][0, 1])
    for role, points in zip(roles, flank, strict=True):
        kept = _above(points, bottom)
        if kept is not None:
            curves.append(ToolCurve(role, kept))
    edge = curves[-1].end
    curves.append(tool_curves.line("root", edge, (0.5 * np.pi * m, edge[1])))

    dims = [
        ToolDimension("module_mm", "normal module m_n", m, "mm"),
        ToolDimension("pressure_angle_deg", "normal pressure angle alpha_n", float(np.rad2deg(alpha)), "deg"),
        ToolDimension("pitch_mm", "normal pitch p_n", float(np.pi * m), "mm"),
        ToolDimension("tooth_thickness_mm", "tooth thickness on the datum line s_P0",
                      float(0.5 * np.pi * m + 2 * shift), "mm"),
        ToolDimension("addendum_mm", "tool addendum h_aP0 (datum line to tip)", h_tip, "mm"),
        ToolDimension("tip_radius_mm", "tip radius rho_aP0", rho, "mm"),
        ToolDimension("tip_land_mm", "width of the flat tip", float(2 * x_c), "mm"),
        ToolDimension("tooth_depth_mm", "tooth depth h_P0 (tip to bottom)", float(h_tip - edge[1]), "mm"),
        ToolDimension("datum_radius_mm", "datum line from the gear axis when cutting", float(datum), "mm"),
        ToolDimension("setting_angle_deg", "gear helix angle beta", float(np.rad2deg(beta)), "deg"),
    ]
    if pr > 0:
        dims += [
            ToolDimension("protuberance_mm", "protuberance pr_P0", float(pr), "mm"),
            ToolDimension("protuberance_angle_deg", "protuberance angle alpha_pr", float(pr_angle), "deg"),
            ToolDimension("protuberance_height_mm", "height of the protuberance flank's end over the datum line",
                          float(corner[1]), "mm"),
            ToolDimension("allowance_mm", "machining allowance q", float(q), "mm"),
        ]
    if chamfer is not None:
        dims += [
            ToolDimension("chamfer_angle_deg", "pressure angle alpha_KP0 of the chamfering flank",
                          float(p.tip_chamfer(space.gear_type)[1]), "deg"),
            ToolDimension("chamfer_corner_mm", "depth of the corner of main and chamfering flank below the datum line",
                          float(-chamfer_corner), "mm"),
            ToolDimension("chamfer_height_mm", "form height h_FfP0 (Formula 241; the point that generates d_Fa)",
                          float(chamfer.tool_form_height), "mm"),
        ]
    if parts:
        notes.append(_MODIFIED_NOTE)
    return ToolShape("hob", space, tool_curves.chain(curves), pitch=float(np.pi * m), length=_length(space),
                     dimensions=dims, notes=notes)


_MODIFIED_NOTE = ("the tool's flank carries the counterpart of this gear's profile modification, so the "
                  "tool fits this gear only.")


def _cut_rack_bottom(flank, widest: float, bottom: float, highest: float, label: str) -> float:
    """The height of the bottom: ``bottom``, or where the teeth of the rack would meet."""

    points = np.vstack(flank)
    beyond = points[points[:, 0] > widest]
    if not len(beyond) or beyond[:, 1].max() <= bottom:
        return bottom
    top = float(beyond[:, 1].max())
    k = int(np.argmax(points[:, 0] > widest))
    a, b = points[k - 1], points[k]
    top = float(a[1] + (widest - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
    if top > highest:
        raise ValueError(f"{label}: two teeth of the tool meet before the tip circle of the gear.")
    return top


def _above(points: np.ndarray, bottom: float) -> Optional[np.ndarray]:
    """The part of a falling curve above ``bottom`` (cut exactly there)."""

    if points[-1, 1] >= bottom:
        return points
    if points[0, 1] <= bottom:
        return None
    k = int(np.argmax(points[:, 1] < bottom))
    a, b = points[k - 1], points[k]
    cut = a + (bottom - a[1]) / (b[1] - a[1]) * (b - a)
    return np.vstack([points[:k], cut]) if len(points) > 2 else np.array([points[0], cut])


def _length(space: GearSpace) -> float:
    """Length of the tool's solid: the gear's face width, or ``DEFAULT_LENGTH`` x m_n."""

    width = float(space.params.gear_face_width(space.gear_type))
    return width if width > 0 else DEFAULT_LENGTH * space.normal_module


# --- Shaper cutter ----------------------------------------------------------------

def _shaper(space: GearSpace) -> ToolShape:
    section, tooth = space.section, space.tooth
    given = section.shaper_cutter or ShaperCutterParameters()
    m_t, m, alpha_t = section.module, space.normal_module, tooth.base_angle
    beta = space.helix_angle
    beta_b = float(np.arctan(np.tan(beta) * np.cos(alpha_t)))
    default_tip = section.rack_factors(space.gear_type)[2] * m_t
    rho = float(default_tip if given.tip_radius_factor is None else given.tip_radius_factor * m)
    delta_n = float(given.protuberance_factor * m)
    delta = delta_n / np.cos(beta_b)
    n0 = given.teeth
    r0 = 0.5 * m_t * n0
    rb0 = r0 * np.cos(alpha_t)
    z, rb = space.teeth, space.base_radius
    half = ((0.5 * np.pi + 2 * given.profile_shift * np.cos(beta) * np.tan(alpha_t)) / n0 + _inv(alpha_t))
    used_teeth, d_a0 = space.profile.shaper_cutter
    if used_teeth != n0:
        raise ValueError(f"{space.label}: the cutter's tooth number has changed since the gear was drawn.")
    ra0 = 0.5 * d_a0
    sign = -1.0 if space.internal else 1.0
    nominal_root = (section.module * (z / 2 + tooth.shift + tooth.addendum) if space.internal
                    else section.module * (z / 2 - tooth.dedendum + tooth.shift))
    centre = float(nominal_root - ra0 if space.internal else nominal_root + ra0)
    alpha_w = float(np.arccos((rb + sign * rb0) / centre))
    # Turn of the tip with the root fillet of a modified flank: the cutter turns z / n0 as much.
    extra = space.root_turn * z / n0
    label = f"{space.label}: shaper cutter"

    def to_cutter(points, normals):
        turn, placed = _roll_to_contact(points, normals, space.operating_radius(centre, n0), space.internal)
        back = (1.0 if not space.internal else -1.0) * turn * z / n0
        x, y = placed[:, 0] - centre, placed[:, 1]
        c, s_ = np.cos(back), np.sin(back)
        x, y = c * x - s_ * y, s_ * x + c * y
        return np.column_stack([-x if not space.internal else x, y])

    def flank(r, h=half, base=rb0):
        psi = h - _inv(np.arccos(np.clip(base / np.asarray(r, dtype=float), -1.0, 1.0)))
        return np.stack([r * np.cos(psi), r * np.sin(psi)], axis=-1)

    rs0 = ra0 - rho
    stretch = float(1.0 / np.cos(np.arctan(np.tan(beta) * rs0 / r0)))
    curves: List[ToolCurve] = []
    if rho > 0:
        if beta != 0:
            gamma = shaper_fillet._elliptical_tip_angle(rs0, rho, stretch, rb0, half, delta)
        else:
            gamma = half - _inv(np.arccos(rb0 / rs0)) - (rho - delta) / rb0
        s = rs0 * np.array([np.cos(np.pi - gamma), np.sin(np.pi - gamma)])  # the frame of shaper_fillet

        def round_(t):
            return shaper_fillet._ellipse(s, rho, stretch, t)[0] * np.array([-1.0, 1.0])

        t_first, t_end = 0.0, shaper_fillet._ellipse_flank_contact(rs0, rho, stretch, rb0, half, delta, gamma)[1]
        secondary = None
        if delta > 0 and given.protuberance_angle_deg is not None:
            alpha_pr = float(np.arctan(np.tan(np.deg2rad(given.protuberance_angle_deg)) / np.cos(beta)))
            rbp = r0 * np.cos(alpha_pr)

            def excess(h):
                return shaper_fillet._ellipse_flank_contact(rs0, rho, stretch, rbp, h, 0.0, gamma)[0]

            guess = gamma + _inv(np.arccos(rbp / rs0)) + rho / rbp
            half_p = float(brentq(excess, guess - 2 * rho * stretch / rbp, guess + 2 * rho * stretch / rbp,
                                  xtol=1e-15))
            t_end = shaper_fillet._ellipse_flank_contact(rs0, rho, stretch, rbp, half_p, 0.0, gamma)[1]
            r_t = float(np.hypot(*round_(t_end)))

            def corner_gap(r):
                return (half_p - _inv(np.arccos(rbp / r))) - (half - _inv(np.arccos(rb0 / r)))

            r_k = float(brentq(corner_gap, max(rbp, rb0) * (1 + 1e-12), r_t, xtol=1e-14 * r0))
            secondary = flank(np.linspace(r_t, r_k, FLANK_POINTS), half_p, rbp)
            r_start = r_k
        elif delta > 0:
            # The round stands out of the flank and runs on until it meets it again.
            def out(t):
                return float(shaper_fillet._flank_excess(round_(t) * np.array([-1.0, 1.0]), rb0, half, 0.0))

            grid = np.linspace(t_end, -np.pi, 2001)
            inside = np.array([out(t) <= 0 for t in grid])
            if not inside.any():
                raise ValueError(f"{label}: the tip round does not run back into the flank.")
            k = int(np.argmax(inside))
            t_end = float(brentq(out, grid[k - 1], grid[k], xtol=1e-15))
            r_start = float(np.hypot(*round_(t_end)))
        else:
            if space.joint is not None:  # the round runs to the modified flank, tangent to it

                def on_round(u):
                    """The round's parameter where it cuts the fillet's point at ``u``."""
                    x, y = tool_curves.turned(to_cutter(*space.fillet_contact(u)), -extra)[0] - s * np.array([-1.0, 1.0])
                    c, s_ = np.cos(gamma), np.sin(gamma)
                    return float(np.arctan2((c * -y + s_ * x) / stretch, c * x + s_ * y))

                t_end = on_round(space.joint.touch)
                if top_of_round(space) != 0:
                    t_first = on_round(space.joint.first)
            r_start = float(np.hypot(*round_(t_end)))
        curves.append(tool_curves.arc("tip", (0.0, 0.0), ra0, 0.0, gamma))
        if beta != 0:
            curves.append(ToolCurve("tip_round", round_(np.linspace(t_first, t_end, FLANK_POINTS))))
        else:
            # In this frame the round's normal at parameter t has the polar angle gamma - t.
            centre_xy = rs0 * np.array([np.cos(gamma), np.sin(gamma)])
            curves.append(tool_curves.arc("tip_round", centre_xy, rho, gamma - t_first, gamma - t_end))
        if secondary is not None:
            curves.append(ToolCurve("protuberance", secondary))
    else:
        gamma = float(half - _inv(np.arccos(rb0 / ra0)))
        curves.append(tool_curves.arc("tip", (0.0, 0.0), ra0, 0.0, gamma))
        r_start = ra0
    land = gamma
    if extra:
        land += extra
        curves = [None if land < 0 else tool_curves.arc("tip", (0.0, 0.0), ra0, 0.0, land),
                  *(c.moved(turn=extra) for c in curves[1:])]
        land = max(land, 0.0)

    # Bottom of the cutter's tooth space, off the gear's tip circle.
    reach = float(space.tip_radius - centre) if space.internal else float(centre - space.tip_radius)
    bottom = reach - ROOT_CLEARANCE * m
    if not bottom > 0:
        raise ValueError(f"{label}: no cutter body is left below its teeth; use more cutter teeth.")
    notes: List[str] = []

    def main(r):
        points = flank(r)
        c, s_ = np.cos(extra), np.sin(extra)
        return np.column_stack([c * points[:, 0] - s_ * points[:, 1], s_ * points[:, 0] + c * points[:, 1]])

    lowest = max(rb0 * (1 + 1e-12), bottom)
    tip_roll = float(np.sqrt(max(space.tip_radius ** 2 - rb * rb, 0.0)))
    limit = centre * np.sin(alpha_w)  # the gear roll at the cutter's base circle
    parts = space.flank_parts(max(tip_roll - RUN_ON * m, limit) if space.internal
                              else min(tip_roll + RUN_ON * m, limit))
    pieces: List[np.ndarray] = []
    roles: List[str] = []
    if parts:
        found = _conjugate_parts(space, parts, to_cutter)
        if space.joint is not None:
            curves += _straight_flank(space, to_cutter, found)
        else:
            r_first = float(np.hypot(*to_cutter(*space.flank(np.array([parts[0].start]), parts[0]))[0]))
            plain = main(np.linspace(r_start, max(min(r_first, r_start) - RUN_ON * m, lowest), FLANK_POINTS))
            curves[-1], pieces = _joined_to_tip(curves[-1], plain, found[0])
            if not pieces:
                found[0] = _from_crossing(found[0], curves[-1].end)
        pieces += found
        roles += ["flank"] * len(pieces)
    else:
        pieces.append(main(np.linspace(r_start, lowest, FLANK_POINTS)))
        roles.append("flank")
    if tooth.chamfer is not None:
        end = pieces[-1][-1]
        if bottom < np.hypot(*end) < rb0 * (1 + 1e-3):
            # The chamfering flank may start below the base circle, where the main flank has no
            # involute: a radial line, which cuts nothing.
            pieces[-1] = np.vstack([pieces[-1], end * np.linspace(1.0, bottom / np.hypot(*end), 41)[1:, None]])
        pieces.append(_chamfer_tool_flank(space, to_cutter))
        roles.append("chamfer_flank")
    cut = tool_curves.trimmed(pieces, label) if len(pieces) > 1 else pieces
    for role, points in zip(roles, cut, strict=True):
        radii = np.hypot(points[:, 0], points[:, 1])
        if radii[0] <= bottom:
            continue
        if radii[-1] < bottom:
            k = int(np.argmax(radii < bottom))
            w = (radii[k - 1] - bottom) / (radii[k - 1] - radii[k])
            points = np.vstack([points[:k], points[k - 1] + w * (points[k] - points[k - 1])])
        curves.append(ToolCurve(role, points))
    edge = curves[-1].end
    angle = float(np.arctan2(edge[1], edge[0]))
    if float(np.hypot(*edge)) > bottom + 1e-9 * m:
        # Below the base circle there is no involute: a radial line, which cuts nothing.
        curves.append(tool_curves.line("root_flank", edge, bottom * np.array([np.cos(angle), np.sin(angle)])))
    if angle >= np.pi / n0:
        raise ValueError(f"{label}: two teeth of the cutter meet above the bottom of their space.")
    curves.append(tool_curves.arc("root", (0.0, 0.0), bottom, angle, np.pi / n0))
    if not space.internal and tip_roll > limit:
        notes.append("the gear's tip passes the point where the line of action touches the cutter's base "
                     "circle: the cutter does not generate the flank above d = "
                     f"{2 * np.hypot(rb, limit):.4f} mm.")

    hand = None
    if space.hand is not None:
        hand = space.hand if space.internal else ("left" if space.hand == "right" else "right")
    thickness = 2 * r0 * (half - _inv(alpha_t) + extra)
    dims = [
        ToolDimension("teeth", "number of teeth z_0", int(n0)),
        ToolDimension("module_mm", "normal module m_n", m, "mm"),
        ToolDimension("pressure_angle_deg", "normal pressure angle alpha_n",
                      float(np.rad2deg(space.normal_pressure_angle)), "deg"),
        ToolDimension("helix_angle_deg", "helix angle beta_0", float(np.rad2deg(beta)), "deg"),
        *([ToolDimension("hand", "hand of helix", hand)] if hand else []),
        ToolDimension("profile_shift", "profile shift coefficient x_0", float(given.profile_shift)),
        ToolDimension("outside_diameter_mm", "outside diameter d_a0", float(d_a0), "mm"),
        ToolDimension("reference_diameter_mm", "reference diameter d_0", float(2 * r0), "mm"),
        ToolDimension("base_diameter_mm", "base diameter d_b0", float(2 * rb0), "mm"),
        ToolDimension("root_diameter_mm", "diameter of the bottom of the tooth spaces d_f0", float(2 * bottom), "mm"),
        ToolDimension("addendum_mm", "tool addendum (d_a0 - d_0) / 2", float(ra0 - r0), "mm"),
        ToolDimension("tooth_thickness_mm", "transverse tooth thickness on the reference circle s_t0",
                      float(thickness), "mm"),
        ToolDimension("tip_radius_mm", "tip radius rho_a0 (normal)", rho, "mm"),
        ToolDimension("tip_land_mm", "width of the tip land on d_a0 (transverse)", float(2 * ra0 * land), "mm"),
        ToolDimension("centre_distance_mm", "generating centre distance", centre, "mm"),
        ToolDimension("working_pressure_angle_deg", "generating transverse pressure angle",
                      float(np.rad2deg(alpha_w)), "deg"),
    ]
    if delta > 0:
        dims.append(ToolDimension("protuberance_mm", "protuberance pr_0 (normal to the flank)", delta_n, "mm"))
        if given.protuberance_angle_deg is not None:
            dims.append(ToolDimension("protuberance_angle_deg", "pressure angle alpha_pr0 of the protuberance flank",
                                      float(given.protuberance_angle_deg), "deg"))
    if parts:
        notes.append(_MODIFIED_NOTE)
    notes.append("generating section: a real cutter with rake and clearance angles has this outline as the "
                 "projection of its cutting edge along its axis.")
    screw = space.screw * (1.0 if space.internal else -1.0) * z / n0
    return ToolShape("shaper", space, tool_curves.chain(curves), teeth=int(n0), pitch=float(2 * np.pi / n0),
                     screw=float(screw), length=_length(space), dimensions=dims, notes=notes)


def _chamfer_tool_flank(space: GearSpace, to_tool) -> np.ndarray:
    """The tool's flank conjugate to the tip chamfer (an involute of ``d_bK``), run on both ways."""

    chamfer = space.tooth.chamfer
    least = chamfer.base_radius * (1 + 1e-9)
    m = space.normal_module
    outwards = -1.0 if space.internal else 1.0  # from the flank to the tip
    ends = (chamfer.form_radius - outwards * 2 * RUN_ON * m, space.tip_radius + outwards * ROOT_CLEARANCE * m)
    return to_tool(*space.chamfer_points(np.linspace(max(ends[0], least), max(ends[1], least), FLANK_POINTS)))


# --- Ball end mill ------------------------------------------------------------------

def root_curve(space: GearSpace, count: int = 1501) -> Tuple[np.ndarray, np.ndarray]:
    """The drawn mating-optimised root (+y side: bottom land and fillet arc) and its normals into the space."""

    found: List[Tuple[np.ndarray, np.ndarray]] = []
    for seg in space.profile.segments:
        if seg.role not in ("root_fillet", "bottom_land"):
            continue
        arc = seg.curve
        t = np.linspace(arc.start_angle, arc.end_angle, count)
        e = np.column_stack([np.cos(t), np.sin(t)])
        points = np.asarray(arc.center) + arc.radius * e
        if space.internal:  # drawn with the ring tooth on +x: turn a space onto +x
            points = points[points[:, 1] > 0] if np.any(points[:, 1] > 0) else points[:0]
            e = e[-len(points):] if len(points) else e[:0]
            a = -np.pi / space.teeth
            rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            points, e = points @ rot, e @ rot
            points, e = points * np.array([1.0, -1.0]), e * np.array([1.0, -1.0])
        keep = points[:, 1] >= -1e-12
        # The fillet is hollow: its centre lies in the space.  The bottom land of an external
        # gear is the root circle itself, with its centre in the gear.
        sign = -1.0 if seg.role == "root_fillet" or space.internal else 1.0
        found.append((points[keep], sign * e[keep]))
    points = np.vstack([f[0] for f in found])
    normals = np.vstack([f[1] for f in found])
    order = np.argsort(points[:, 1])
    return points[order], normals[order]


def largest_ball(space: GearSpace) -> Dict[str, float]:
    """The largest ball (mm) that touches every point of the mating-optimised root without cutting deeper.

    The ball that touches the surface at ``p`` and passes through another point ``q`` of the
    space has the radius ``|q - p|^2 / (2 n . (q - p))`` (``n`` the unit normal into the
    space); the largest ball that cuts nothing at ``p`` is the smallest of these over the
    surface, which tends to the smallest radius of curvature of the surface as ``q`` comes to
    ``p``.  The surface is the drawn section moved along the helix, so one section is enough
    for ``p``.

    Returns ``radius``, ``curvature`` (the smallest principal radius of curvature of the
    fillet surface alone), and ``section`` (the fillet's radius in the transverse section).
    """

    info = space.profile.fillet_info
    section = float(info.fillet_radius)
    points, normals = root_curve(space)
    omega = space.screw
    fillet = np.hypot(points[:, 0], points[:, 1])
    lever = normals[:, 1] * points[:, 0] - normals[:, 0] * points[:, 1]  # n . (J p)
    nz = -omega * lever
    scale = np.sqrt(1.0 + nz ** 2)
    n3 = np.column_stack([normals, nz]) / scale[:, None]

    # Principal curvatures of x(s, h) = (R(omega h) p(s), h) at h = 0 on the fillet arc.
    if omega == 0:
        curvature = section
    else:
        tangent = np.column_stack([-normals[:, 1], normals[:, 0]])
        x_h = np.column_stack([-omega * points[:, 1], omega * points[:, 0], np.ones(len(points))])
        # The arc curves towards its normal (1/rho_f); the bottom land of an external gear away from it.
        on_arc = _on_fillet(space, points)
        bend = np.where(on_arc, 1.0 / section, (1.0 if space.internal else -1.0) / fillet)
        e_, f_ = np.ones(len(points)), tangent[:, 0] * x_h[:, 0] + tangent[:, 1] * x_h[:, 1]
        g_ = np.sum(x_h ** 2, axis=1)
        l_ = bend * np.sum(normals * n3[:, :2], axis=1)
        x_sh = np.column_stack([-omega * tangent[:, 1], omega * tangent[:, 0]])
        m_ = np.sum(x_sh * n3[:, :2], axis=1)
        n_ = -omega ** 2 * np.sum(points * n3[:, :2], axis=1)
        a = e_ * g_ - f_ ** 2
        b = e_ * n_ - 2 * f_ * m_ + g_ * l_
        c = l_ * n_ - m_ ** 2
        largest = (b + np.sqrt(np.maximum(b * b - 4 * a * c, 0.0))) / (2 * a)
        curvature = float(1.0 / largest.max())

    # The same over the whole space: both flanks and the root, at the heights the ball can reach.
    side, _ = space_side(space, 400)
    outline = np.vstack([side[::-1] * np.array([1.0, -1.0]), side])
    reach = 1.05 * min(curvature, section)
    heights = np.array([0.0]) if omega == 0 else np.linspace(-reach, reach, 121)
    best = min(curvature, section) if omega == 0 else curvature
    probe = np.linspace(0, len(points) - 1, 120).astype(int)
    for h in heights:
        c, s = np.cos(omega * h), np.sin(omega * h)
        q = np.column_stack([outline @ np.array([[c, s], [-s, c]]), np.full(len(outline), h)])
        for i in probe:
            d = q - np.array([points[i, 0], points[i, 1], 0.0])
            along = d @ n3[i]
            square = np.einsum("ij,ij->i", d, d)
            # Neighbouring points give the curvature, found exactly above: left out here.
            far = (along > 0) & (square > (0.2 * section) ** 2)
            if np.any(far):
                best = min(best, float(np.min(square[far] / (2 * along[far]))))
    return {"radius": float(best), "curvature": float(curvature), "section": section}


def _on_fillet(space: GearSpace, points: np.ndarray) -> np.ndarray:
    """Which points of :func:`root_curve` lie on the fillet arc (not on the bottom land)."""

    radius = np.hypot(points[:, 0], points[:, 1])
    return np.abs(radius - space.root_radius) > 1e-9 * space.root_radius


def space_curves(space: GearSpace, count: int = 400) -> List[Tuple[str, np.ndarray]]:
    """The curves of the +y side of the drawn space from its middle to the tip: role and points of each.

    Each curve of the drawing stays one of its own: where a relief starts, two curves of the
    same flank meet at a corner."""

    found: List[Tuple[str, np.ndarray]] = []
    for seg in space.profile.segments:
        points = seg.points(count)
        if isinstance(seg.curve, Spline) and seg.start_tangent is not None and seg.end_tangent is not None:
            points = segmentation.step_reading(points, seg.start_tangent, seg.end_tangent)
            points = points[np.unique(np.linspace(0, len(points) - 1, count).astype(int))]
        if space.internal:
            # The chain is centred on the ring tooth (+x); its space is centred at pi/z.
            a = -np.pi / space.teeth
            points = points @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            points = points * np.array([1.0, -1.0])
            polar = np.arctan2(points[:, 1], points[:, 0])
            points = points[(polar >= -1e-12) & (polar <= np.pi / space.teeth + 1e-12)]
        else:
            if isinstance(seg.curve, Arc) and points[0, 1] < 0 < points[-1, 1]:
                points = _from_axis(seg.curve, count)
            points = points[points[:, 1] >= -1e-12]
        if len(points) > 1:
            found.append((seg.role, points))
    if space.internal:
        # The ring's chain may run towards the middle of the space: outwards like the rest.
        def polar_of(points):
            return np.arctan2(points[:, 1], points[:, 0])

        found = [(role, points[np.argsort(polar_of(points), kind="stable")]) for role, points in found]
        found.sort(key=lambda curve: float(polar_of(curve[1]).mean()))
    return found


def _from_axis(arc: Arc, count: int) -> np.ndarray:
    """``count`` points of an arc that passes the x axis upwards, from the axis to its upper end."""

    (x, y), r = arc.center, arc.radius
    low, high = sorted((arc.start_angle, arc.end_angle))
    crossings = [np.arcsin(-y / r), np.pi - np.arcsin(-y / r)]
    crossings = [a + 2 * np.pi * k for a in crossings for k in (-1, 0, 1)]
    at = next(a for a in crossings if low < a < high)
    upper = high if y + r * np.sin(high) > 0 else low
    t = np.linspace(at, upper, count)
    points = np.column_stack([x + r * np.cos(t), y + r * np.sin(t)])
    points[0, 1] = 0.0
    return points


def space_side(space: GearSpace, count: int = 400) -> Tuple[np.ndarray, List[str]]:
    """:func:`space_curves` as one row of points (and their roles)."""

    curves = space_curves(space, count)
    return (np.vstack([points for _, points in curves]),
            [role for role, points in curves for _ in range(len(points))])


def _ball(space: GearSpace) -> ToolShape:
    found = largest_ball(space)
    radius = found["radius"]
    dims = [
        ToolDimension("largest_radius_mm", "largest ball end mill radius R that cuts the whole root", radius, "mm"),
        ToolDimension("largest_diameter_mm", "the same as a cutter diameter 2 R", 2 * radius, "mm"),
        ToolDimension("curvature_radius_mm", "smallest radius of curvature of the concave root surface",
                      found["curvature"], "mm"),
        ToolDimension("fillet_radius_mm", "fillet radius rho_f in the transverse section", found["section"], "mm"),
        ToolDimension("root_diameter_mm", "root diameter of the drawn space", float(2 * space.root_radius), "mm"),
    ]
    notes = ["a ball end mill with this radius or a smaller one reaches every point of the root; a larger one "
             "leaves material in the fillet."]
    if radius < found["curvature"] * (1 - 1e-6):
        notes.append("the ball is limited by the other flank, not by the curvature of the root.")
    return ToolShape("ball", space, dimensions=dims, notes=notes)


# --- Both gears ----------------------------------------------------------------------

def gear_tool(space: GearSpace) -> Tuple[Optional[ToolShape], Optional[str]]:
    """The tool that cuts this gear's drawn root and flank, or ``None`` and the reason."""

    try:
        if space.method == "shaper_trochoid":
            return _shaper(space), None
        if space.method == "mating_optimized":
            return _ball(space), None
        if space.internal:
            return None, (f"{space.label}: no hob or rack can cut an internal gear, and the root drawn with "
                          "rack_trochoid is an approximation: choose shaper_trochoid for its cutter or "
                          "mating_optimized for the ball end mill.")
        return _hob(space), None
    except ValueError as error:
        return None, f"{error}"


def pair_tools(params: GearPairParameters, result: GearPairResult,
               gears: Sequence[str] = ("driver", "driven")) -> Tuple[List[ToolShape], List[str]]:
    """The tools of both gears (or those in ``gears``) and the reasons for those that do not exist.

    ``params`` are the inputs the ``result`` was generated from (centre distance resolved).
    """

    tools, problems = [], []
    for gear_type in gears:
        tool, problem = gear_tool(gear_space(params, result, gear_type))
        if tool is not None:
            tools.append(tool)
        else:
            problems.append(problem)
    return tools, problems
