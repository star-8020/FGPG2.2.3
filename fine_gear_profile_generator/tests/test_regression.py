"""Regression tests: pin the outputs of a few representative gear pairs.

Each case in ``CASES`` is generated and summarised (tooth outline, tip and root
radii, involute range, contact ratios, warnings, inspection dimensions, the
root strength estimate Y_F, Y_S of every fillet method and, for the
mating-optimised fillet, the fillet report).  The summary
is compared with ``data/regression_baseline.json``.

Any change to these numbers is a change in what FGPG draws or reports, so it
must be deliberate.  After checking that a change is intended, rewrite the
baseline with::

    python -m fine_gear_profile_generator.tests.test_regression --update

and commit the new JSON file together with the change that caused it.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from typing import Dict, List

from fine_gear_profile_generator.core import gear_core, inspection
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    Spline,
)

BASELINE = Path(__file__).with_name("data") / "regression_baseline.json"

# Lengths are in mm (module 1 to 3), so 1e-7 is well below anything that can be
# drawn or measured, yet far above floating point noise between platforms.
ABS_TOL = 1e-7
REL_TOL = 1e-9
# Significant digits kept in the baseline file.
DIGITS = 13


def _pair(z1, x1, z2, x2, module=1.0, alpha=20.0, backlash=0.05, addendum=1.0, dedendum=1.25,
          hob_edge=0.2, tooth_edge=0.1, method="rack_trochoid", method2=None,
          tip_shortening=False, allowance=0.05, seg=(12, 8, 12), helix_angle=0.0,
          helix_hand="right", face_width=0.0, **extra) -> GearPairParameters:
    return GearPairParameters(
        module=module, pressure_angle_deg=alpha, backlash_factor=backlash,
        addendum_factor=addendum, dedendum_factor=dedendum, hob_edge_radius=hob_edge,
        tooth_edge_radius=tooth_edge, driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(*seg), root_fillet_method=method,
        driven_fillet_method=method2, tip_shortening=tip_shortening, mating_allowance=allowance,
        helix_angle_deg=helix_angle, helix_hand=helix_hand, face_width=face_width, **extra,
    )


CASES: Dict[str, GearPairParameters] = {
    # The defaults of config.json.
    "default_pair": _pair(18, 0.2, 36, 0.0),
    # Undercut by the rack (issue #8: the flank must start on its own involute branch).
    "undercut_z8": _pair(8, 0.0, 36, 0.0),
    "undercut_z12_negative_shift": _pair(12, -0.5, 30, 0.5),
    # Mating-optimised root fillet (issue #21, PR #24).
    "mating_optimized_default_pair": _pair(18, 0.2, 36, 0.0, method="mating_optimized"),
    # No arc fits: falls back to the rack fillet with a note.
    "mating_optimized_rack_fallback": _pair(18, 0.0, 36, 0.0, method="mating_optimized"),
    # Shaper-cut root fillet, and different methods per gear.
    "shaper_default_pair": _pair(18, 0.2, 36, 0.0, method="shaper_trochoid"),
    "mixed_shaper_and_mating": _pair(20, 0.3, 40, 0.0, method="shaper_trochoid",
                                     method2="mating_optimized"),
    # Internal pairs (signed teeth).
    "internal_m3_z16_z-24": _pair(16, 0.0, -24, -0.516, module=3.0, backlash=0.0),
    "internal_z28_z-85": _pair(28, 0.4098, -85, -0.6678, backlash=0.065),
    # Mating-optimised fillet on an internal pair: the ring gets an arc fillet, the
    # unshifted 20-tooth pinion has no room for one and keeps the rack fillet with a note.
    "internal_mating_optimized": _pair(20, 0.0, -60, 0.0, method="mating_optimized"),
    # Shaper-cut ring (default 50-tooth cutter): flagged for trimming interference.
    "internal_shaper": _pair(20, 0.0, -60, 0.0, method="shaper_trochoid"),
    # Other pressure angle, no tip round, tip shortening.
    "alpha25_tip_shortening": _pair(14, 0.4, 21, 0.3, alpha=25.0, tooth_edge=0.0,
                                    tip_shortening=True),
    # Helical pairs (transverse section drawn; normal inputs as on the hob).
    "helical_default_rack": _pair(18, 0.2, 36, 0.0, helix_angle=20.0, face_width=20.0),
    "helical_shaper": _pair(18, 0.2, 36, 0.0, method="shaper_trochoid", helix_angle=20.0,
                            face_width=20.0),
    "helical_mating_optimized": _pair(18, 0.2, 36, 0.0, method="mating_optimized",
                                      helix_angle=20.0, face_width=20.0),
    "helical_internal_mixed": _pair(28, 0.4098, -85, -0.6678, backlash=0.065,
                                    method="mating_optimized", method2="shaper_trochoid",
                                    helix_angle=20.0, helix_hand="left", face_width=20.0),
    # Transverse profile modifications (ISO 21771-1, 8.2.2, 8.3.2 to 8.3.4): gear 1 with
    # tip and root relief, profile slope and crowning; gear 2 with a tip chamfer, root
    # relief and a negative slope (a chamfer cannot be combined with a tip relief,
    # a positive slope or crowning).
    "spur_profile_modifications": _pair(
        18, 0.2, 36, 0.0,
        tip_relief=0.01, tip_relief_diameter=19.8, root_relief=0.008, root_relief_diameter=17.6,
        profile_slope=-0.005, profile_crowning=0.004,
        driven_tip_chamfer_height=0.15, driven_tip_chamfer_angle_deg=35.0,
        driven_root_relief=0.006, driven_root_relief_diameter=34.8, driven_profile_slope=-0.005),
    # Protuberance hob (ISO 21771-1, 8.2.1): pr, alpha_pr and grinding allowance q.
    "spur_protuberance_hob": _pair(24, 0.2, 48, 0.0, module=2.0, hob_protuberance=0.12,
                                   hob_protuberance_angle_deg=10.0, hob_allowance=0.08),
    # Hertz contact stress from a torque (issue #40): spur, helical with a bronze gear 2,
    # and an internal pair.
    "spur_contact_stress": _pair(18, 0.2, 36, 0.0, face_width=10.0, torque_t1=2.0),
    "helical_contact_stress": _pair(18, 0.2, 36, 0.0, helix_angle=20.0, face_width=20.0, torque_t1=5.0,
                                    driven_elastic_modulus=110000.0, driven_poisson_ratio=0.34),
    "internal_contact_stress": _pair(28, 0.4098, -85, -0.6678, backlash=0.065, face_width=20.0,
                                     torque_t1=5.0),
    # ISO 6336 load capacity (issue #44, reference values): spur with K_H_beta and K_H_alpha
    # worked out from F_beta_y and f_pb, helical with given factors, a wider gear 2 and its
    # own limits, and an internal pair (contact only for the ring).
    "spur_load_capacity": _pair(18, 0.2, 36, 0.0, face_width=10.0, torque_t1=2.0,
                                application_factor=1.25, mesh_misalignment=10.0,
                                base_pitch_deviation=8.0, running_in_allowance=1.0,
                                contact_limit=1500.0, bending_limit=430.0, contact_life_factor=1.1,
                                driven_bending_life_factor=0.95, min_safety_contact=1.0,
                                min_safety_bending=1.4),
    "helical_load_capacity": _pair(18, 0.2, 36, 0.0, helix_angle=20.0, face_width=20.0,
                                   driven_face_width=26.0, torque_t1=5.0, application_factor=1.5,
                                   dynamic_factor=1.1, face_load_factor=1.3, transverse_load_factor=1.1,
                                   contact_limit=1300.0, driven_contact_limit=600.0, bending_limit=350.0,
                                   driven_bending_limit=150.0, contact_other_factors=0.95,
                                   bending_other_factors=0.98, min_safety_contact=1.0,
                                   min_safety_bending=1.4),
    "internal_load_capacity": _pair(28, 0.4098, -85, -0.6678, backlash=0.065, face_width=20.0,
                                    torque_t1=5.0, contact_limit=1200.0, bending_limit=400.0),
}


def _num(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return float(f"{float(value):.{DIGITS}g}")


def _list(values) -> List:
    return [_num(v) for v in values]


def _elements(profile) -> List[Dict[str, object]]:
    out = []
    for element in profile.elements:
        if isinstance(element, Arc):
            out.append({"arc": _list([*element.center, element.radius,
                                      element.start_angle, element.end_angle])})
        elif isinstance(element, Spline):
            out.append({"spline": [_list(p) for p in element.vertices]})
        else:  # pragma: no cover - only Arc and Spline exist
            raise TypeError(type(element))
    return out


def _fillet(info) -> Dict[str, object]:
    if info is None:
        return None
    return {
        "fillet_radius": _num(info.fillet_radius),
        "full_root_radius": info.full_root_radius,
        "form_diameter": _num(info.form_diameter),
        "sap_diameter": _num(info.sap_diameter),
        "sap_diameter_min": _num(info.sap_diameter_min),
        "root_diameter": _num(info.root_diameter),
        "nominal_root_diameter": _num(info.nominal_root_diameter),
        "allowance": _num(info.allowance),
        "min_clearance": _num(info.min_clearance),
        "YF_YS": _num(info.strength),
        "YF_YS_rack": _num(info.rack_strength),
        "tip_clearance": _num(info.tip_clearance),
    }


def _strength(report) -> Dict[str, object]:
    if report is None:
        return None
    return {key: _num(value) for key, value in report.to_dict().items()}


def _gear(gear, dims) -> Dict[str, object]:
    profile = gear.profile
    inspection_values = {key: _num(value) if not isinstance(value, list) else value
                         for key, value in dims.to_dict().items()}
    return {
        "teeth": gear.teeth,
        "pitch_angle": _num(gear.pitch_angle),
        "alignment_angle": _num(gear.alignment_angle),
        "undercut_status": gear.undercut_status,
        "notes": list(gear.notes),
        "tip_radius": _num(profile.tip_radius),
        "root_radius": _num(profile.root_radius),
        "involute_radii": _list(profile.involute_radii),
        "fillet": _fillet(gear.fillet_info),
        "root_strength": _strength(gear.root_strength),
        "inspection": inspection_values,
        "outline": _elements(profile),
    }


def summarise(params: GearPairParameters) -> Dict[str, object]:
    """Everything FGPG reports for one gear pair, as plain JSON values."""

    result = gear_core.generate_gear_pair(params)
    dims1, dims2 = inspection.inspect_gear_pair(params, result)
    a = result.analysis
    summary = {
        "analysis": {
            "contact_ratio": _num(a.contact_ratio),
            "contact_ratio_drawn": _num(a.contact_ratio_drawn),
            "center_distance": _num(a.center_distance),
            "tip_shortening": _num(a.tip_shortening),
            "mesh_warnings": list(a.mesh_warnings),
            "contact_warnings": list(a.contact_warnings),
            "assembly_warnings": list(a.assembly_warnings),
        },
        "gear1": _gear(result.gear1, dims1),
        "gear2": _gear(result.gear2, dims2),
    }
    if params.helix_angle_deg:  # spur cases keep their original keys
        summary["helical"] = {
            "helix_angle_deg": _num(a.helix_angle_deg),
            "overlap_ratio": _num(a.overlap_ratio),
            "total_contact_ratio": _num(a.total_contact_ratio),
            "transverse_module": _num(result.section.module),
            "transverse_pressure_angle_deg": _num(result.section.pressure_angle_deg),
        }
    if result.contact is not None:  # only with a torque; other cases keep their keys
        contact = result.contact.to_dict()
        contact.pop("curve_d1_d2_sigma_H")
        summary["contact_stress"] = json.loads(json.dumps(contact), parse_float=lambda text: _num(float(text)))
    if result.rating is not None:  # only with an ISO 6336 input; other cases keep their keys
        summary["load_capacity"] = json.loads(json.dumps(result.rating.to_dict()),
                                              parse_float=lambda text: _num(float(text)))
    return summary


def compare(expected, actual, path: str = "") -> List[str]:
    """Differences between two summaries, as readable lines."""

    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{path}.{key}" if path else key
            if key not in actual:
                diffs.append(f"{where}: missing")
            elif key not in expected:
                diffs.append(f"{where}: not in the baseline")
            else:
                diffs += compare(expected[key], actual[key], where)
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(actual)}, expected {len(expected)}"]
        diffs = []
        for i, (e, v) in enumerate(zip(expected, actual, strict=True)):
            diffs += compare(e, v, f"{path}[{i}]")
        return diffs
    if (isinstance(expected, float) or isinstance(actual, float)) and \
            not isinstance(expected, bool) and not isinstance(actual, bool) and \
            expected is not None and actual is not None:
        if math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            return []
        return [f"{path}: {actual!r}, expected {expected!r} (diff {actual - expected:.3g})"]
    return [] if expected == actual else [f"{path}: {actual!r}, expected {expected!r}"]


class RegressionBaselineTest(unittest.TestCase):
    """Representative gear pairs still give exactly the recorded results."""

    @classmethod
    def setUpClass(cls):
        with open(BASELINE, encoding="utf-8") as fh:
            cls.baseline = json.load(fh)

    def test_baseline_covers_every_case(self):
        self.assertEqual(sorted(self.baseline), sorted(CASES))

    def test_cases_match_baseline(self):
        for name, params in CASES.items():
            with self.subTest(case=name):
                diffs = compare(self.baseline[name], summarise(params))
                if diffs:
                    shown = "\n  ".join(diffs[:20])
                    more = f"\n  ... and {len(diffs) - 20} more" if len(diffs) > 20 else ""
                    self.fail(f"{name}: {len(diffs)} value(s) changed\n  {shown}{more}\n"
                              "If the change is intended, update the baseline "
                              "(see the docstring of this module).")

    def test_cases_cover_the_intended_features(self):
        """Guard the purpose of the cases, so a baseline update cannot quietly drop it."""
        b = self.baseline
        self.assertTrue(b["undercut_z8"]["gear1"]["undercut_status"].startswith("Undercut"))
        self.assertTrue(b["undercut_z12_negative_shift"]["gear1"]["undercut_status"]
                        .startswith("Undercut"))
        fillet = b["mating_optimized_default_pair"]["gear1"]["fillet"]
        self.assertIsNotNone(fillet)
        self.assertLess(fillet["YF_YS"], fillet["YF_YS_rack"])
        self.assertIsNone(b["mating_optimized_rack_fallback"]["gear1"]["fillet"])
        self.assertIsNotNone(b["mixed_shaper_and_mating"]["gear2"]["fillet"])
        self.assertIsNone(b["mixed_shaper_and_mating"]["gear1"]["fillet"])
        for name in ("internal_m3_z16_z-24", "internal_z28_z-85", "internal_mating_optimized",
                     "internal_shaper"):
            self.assertLess(CASES[name].driven.teeth, 0, name)
            self.assertIsNotNone(b[name]["gear2"]["inspection"]["span_note"], name)
            self.assertLess(b[name]["analysis"]["center_distance"], 0, name)
        self.assertGreater(b["alpha25_tip_shortening"]["analysis"]["tip_shortening"], 0)
        # Helical cases: every fillet method, and an internal helical pair.
        for name in ("helical_default_rack", "helical_shaper", "helical_mating_optimized",
                     "helical_internal_mixed"):
            self.assertGreater(CASES[name].helix_angle_deg, 0, name)
            self.assertIsNotNone(b[name]["helical"]["overlap_ratio"], name)
        self.assertNotIn("helical", b["default_pair"])
        self.assertEqual(b["helical_shaper"]["gear1"]["root_strength"]["fillet_method"],
                         "shaper_trochoid")
        self.assertIsNotNone(b["helical_mating_optimized"]["gear1"]["fillet"])
        self.assertLess(b["helical_internal_mixed"]["analysis"]["center_distance"], 0)
        # Y_F*Y_S is given for every fillet method of an external gear.
        for name, gear, method in (("default_pair", "gear1", "rack_trochoid"),
                                   ("undercut_z8", "gear1", "rack_trochoid"),
                                   ("shaper_default_pair", "gear1", "shaper_trochoid"),
                                   ("mating_optimized_default_pair", "gear1", "mating_optimized"),
                                   ("mating_optimized_rack_fallback", "gear1", "rack_trochoid"),
                                   ("internal_shaper", "gear1", "shaper_trochoid")):
            strength = b[name][gear]["root_strength"]
            self.assertEqual(strength["fillet_method"], method, name)
            self.assertIsNotNone(strength["YF_YS"], name)
        shaper = b["shaper_default_pair"]["gear1"]["root_strength"]
        self.assertLess(shaper["YF_YS"], shaper["YF_YS_rack_fillet"])
        mating = b["mating_optimized_default_pair"]["gear1"]
        self.assertEqual(mating["root_strength"]["YF_YS"], mating["fillet"]["YF_YS"])
        self.assertIsNone(b["internal_z28_z-85"]["gear2"]["root_strength"]["YF_YS"])
        ring = b["internal_shaper"]["gear2"]
        self.assertEqual(ring["root_strength"]["fillet_method"], "shaper_trochoid")
        self.assertTrue(ring["notes"][0].startswith("Cutter trimming interference"), ring["notes"])
        # The modification cases really carry their modifications.
        mods = b["spur_profile_modifications"]
        notes1, notes2 = " ".join(mods["gear1"]["notes"]), " ".join(mods["gear2"]["notes"])
        for text in ("tip relief", "root relief", "profile slope", "profile crowning"):
            self.assertIn(text, notes1)
        for text in ("tip chamfer", "root relief", "profile slope"):
            self.assertIn(text, notes2)
        # Contact stress only where a torque is given.
        self.assertNotIn("contact_stress", b["default_pair"])
        for name in ("spur_contact_stress", "helical_contact_stress", "internal_contact_stress"):
            self.assertGreater(b[name]["contact_stress"]["sigma_H_max_MPa"], 0, name)
            self.assertGreater(b[name]["contact_stress"]["relief_recommendation"]["deflection_one_pair_mm"], 0)
        # ISO 6336 rating only where one of its inputs is given; the ring has no root rating.
        for name in CASES:
            if not name.endswith("_load_capacity"):
                self.assertNotIn("load_capacity", b[name], name)
        for name in ("spur_load_capacity", "helical_load_capacity", "internal_load_capacity"):
            gears = b[name]["load_capacity"]["gears"]
            self.assertGreater(gears[0]["S_H"], 0, name)
            self.assertGreater(gears[0]["S_F"], 0, name)
            self.assertIn("not yet checked", b[name]["load_capacity"]["reference_only"])
        self.assertIsNone(b["internal_load_capacity"]["load_capacity"]["gears"][1]["S_F"])
        for gear in ("gear1", "gear2"):
            hob = b["spur_protuberance_hob"][gear]
            self.assertIn("protuberance hob undercut", " ".join(hob["notes"]))


def write_baseline() -> None:
    data = {name: summarise(params) for name, params in CASES.items()}
    BASELINE.parent.mkdir(exist_ok=True)
    with open(BASELINE, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"Wrote {BASELINE} ({len(data)} cases)")


if __name__ == "__main__":
    if "--update" in sys.argv:
        write_baseline()
    else:
        unittest.main()
