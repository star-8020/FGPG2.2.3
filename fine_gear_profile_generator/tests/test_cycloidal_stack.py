"""The whole cycloidal reducer giving way: rings and beams against closed formulas and finite elements, the balance."""

import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from fine_gear_profile_generator.core import cycloidal_body as body
from fine_gear_profile_generator.core import cycloidal_load as load
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters, load_data, make_drive, report_lines
from fine_gear_profile_generator.core.cycloidal_body import Beam, Bodies, Ring
from fine_gear_profile_generator.core.cycloidal_load import Mesh, Places, Relief, Setup
from fine_gear_profile_generator.core.cycloidal_stack import Stack, WholeMesh

E, NU = 206e3, 0.3
SMALL = dict(pins=12, pin_circle=90.0, pin_diameter=10.0, eccentricity=2.0, disc_width=10.0, torque=60.0, bore=25.0,
             output_pins=8, output_circle=52.0, output_pin_diameter=6.0, bearing_stiffness=300.0)


def setup_of(discs=1, **changes):
    bodies = Bodies(housing_radius=60.0, length=10.0 * discs, bore=12.5, output_pin_radius=3.0,
                    **changes.pop("bodies", {}))
    return Setup(**{**dict(pins=12, pin_circle_radius=45.0, pin_radius=5.0, eccentricity=2.0, width=10.0, torque=60e3 * discs,
                           discs=discs, bearing_stiffness=3e5, output_pins=8, output_circle_radius=26.0, bodies=bodies), **changes})


class RingTests(unittest.TestCase):

    def test_even_pressure(self):
        """Lame: a tube under pressure inside, in plane strain."""

        a, b = 50.0, 60.0
        expected = (1 + NU) / E * a * ((1 - 2 * NU) * a * a + b * b) / (b * b - a * a)
        self.assertAlmostEqual(Ring(a, b, E).even[0] / expected, 1.0, places=9)
        # A torque on the edge, held at the other one: shear flow T / (2 pi r^2).
        expected = a / (2 * E / (2 * (1 + NU))) * (1 - a * a / (b * b))
        self.assertAlmostEqual(Ring(a, b, E).even[1] / expected, 1.0, places=9)

    def test_thin_ring_between_two_forces(self):
        """Its diameter grows by (pi / 4 - 2 / pi) F R^3 / (E I) (Roark, table 9.2, case 1)."""

        a, b = 99.5, 100.5
        give = Ring(a, b, E).give(np.array([0.0, np.pi]), np.ones(2), np.zeros(2), 0.02)
        expected = (np.pi / 4 - 2 / np.pi) * 100.0 ** 3 / (E / (1 - NU ** 2) / 12)
        self.assertAlmostEqual(give.sum() / expected, 1.0, delta=0.012)

    def test_works_both_ways(self):
        """What one place gives under a force at another is the same the other way round, and no load gives work back."""

        rng = np.random.default_rng(2)
        angle, lean = rng.uniform(0, 2 * np.pi, 9), rng.uniform(-0.6, 0.6, 9)
        for ring, spread in ((Ring(45, 60, E), 0.15), (Ring(45, 60, E, held=True), 0.15), (Ring(40, 12.5, E, twist_at=26.0), 0.0)):
            give = ring.give(angle, np.cos(lean), np.sin(lean), spread)
            np.testing.assert_allclose(give, give.T, atol=1e-12)
            if spread:
                self.assertGreater(np.linalg.eigvalsh(give)[0], 0)

    def test_beams(self):
        inertia, area = np.pi * 6.0 ** 4 / 64, np.pi * 9.0
        shear = body.SHEAR * 2 * (1 + NU) / (E * area)
        for both, bend, slide, moment in ((False, 20, 3, 2), (True, 720, 12, 12)):
            give, stress = Beam(6.0, 10.0, both).under(0.0, 10.0)
            self.assertAlmostEqual(give / (1000 / (bend * E * inertia) + 10 / slide * shear), 1.0, places=5)
            self.assertAlmostEqual(stress / (10 / moment * 3 / inertia), 1.0, places=3)
        # The second disc is farther from the end.
        self.assertGreater(Beam(6.0, 20.0, False).under(10.0, 10.0)[0], 5 * Beam(6.0, 20.0, False).under(0.0, 10.0)[0])


class HousingTests(unittest.TestCase):
    """The plain ring that stands for a housing with half round seats, against finite elements."""

    @staticmethod
    def elements(pins, circle, radius, outside, lean):
        """Displacement of every seat along the direction ``lean`` from its outward radius, per force (spread as a cosine
        over half the seat) there at the first one; six-node triangles, plane strain, 1 mm thick."""

        around, land, deep, step = 20, 6, 10, 2 * np.pi / pins
        seat = circle + radius * np.exp(1j * np.linspace(-np.pi / 2, np.pi / 2, around + 1))
        half = np.angle(seat[-1])
        between = abs(seat[-1]) * np.exp(1j * np.linspace(half, step - half, land + 1)[1:-1])
        inner = np.concatenate([np.concatenate([seat, between]) * np.exp(1j * step * k) for k in range(pins)])
        share = np.concatenate([np.linspace(-0.3, 0.3, around + 1), 0.3 + 0.4 * np.linspace(0, 1, land + 1)[1:-1]])
        outer = outside * np.exp(1j * step * np.concatenate([k + share for k in range(pins)]))
        q = (np.linspace(0, 1, deep + 1) ** 1.6)[:, None]
        corner = ((1 - q) * inner + q * outer).ravel()
        n = len(inner)
        i = np.arange(n)
        cells = []
        for a in range(deep):
            one, two, three, four = a * n + i, a * n + (i + 1) % n, (a + 1) * n + (i + 1) % n, (a + 1) * n + i
            cells += [np.stack([one, three, two], -1), np.stack([one, four, three], -1)]
        cells = np.vstack(cells)
        sides = np.sort(np.vstack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), 1)
        sides, where, count = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
        middle = corner[sides].mean(1)
        # Middle nodes of the edges on their circles.
        edge = np.flatnonzero(count == 1)
        for k in edge:
            z = middle[k]
            if abs(z) > 0.5 * (circle + radius + outside):
                middle[k] = z * outside / abs(z)
            else:
                turn = np.exp(1j * step * np.round(np.angle(z) / step))
                local = z / turn - circle
                if local.real > 1e-6 and abs(abs(local) - radius) < 0.05 * radius:
                    middle[k] = (circle + local * radius / abs(local)) * turn
        nodes = np.concatenate([corner, middle])
        cells = np.hstack([cells, where.reshape(3, -1).T + len(corner)])
        size = len(nodes)
        place = np.stack([nodes.real, nodes.imag], -1)
        elastic = E / ((1 + NU) * (1 - 2 * NU)) * np.array([[1 - NU, NU, 0], [NU, 1 - NU, 0], [0, 0, 0.5 - NU]])
        stiff = 0
        for a, b in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
            c = 1 - a - b
            slope = np.array([[1 - 4 * c] * 2, [4 * a - 1, 0], [0, 4 * b - 1], [4 * (c - a), -4 * a], [4 * b, 4 * a],
                              [-4 * b, 4 * (c - b)]])
            jacobian = np.einsum('ka,eki->eai', slope, place[cells])
            g = np.einsum('eia,ka->eki', np.linalg.inv(jacobian), slope)
            strain = np.zeros((len(cells), 3, 12))
            strain[:, 0, 0::2], strain[:, 1, 1::2] = g[..., 0], g[..., 1]
            strain[:, 2, 0::2], strain[:, 2, 1::2] = g[..., 1], g[..., 0]
            stiff = stiff + np.einsum('eji,jk,ekl,e->eil', strain, elastic, strain, np.linalg.det(jacobian) / 6)
        free = np.stack([2 * cells, 2 * cells + 1], -1).reshape(len(cells), 12)
        K = sparse.csc_matrix((stiff.ravel(), (np.repeat(free, 12, 1).ravel(), np.tile(free, (1, 12)).ravel())))
        # The outside carries the net force and torque and stays free otherwise: five of its waves are held.
        rim = np.flatnonzero(np.abs(nodes) > outside - 1e-6)
        way = nodes[rim] / outside
        held = np.zeros((5, 2 * size))
        for row, one in enumerate((1j * way, way * way.real, way * way.imag, 1j * way * way.real, 1j * way * way.imag)):
            held[row, 2 * rim], held[row, 2 * rim + 1] = one.real, one.imag
        held *= K.diagonal().mean() / np.sqrt(len(rim))
        solver = splu(sparse.bmat([[K, sparse.csc_matrix(held.T)], [sparse.csc_matrix(held), None]]).tocsc())

        def load(k):
            turn, force = np.exp(1j * step * k), np.zeros(2 * size)
            for one in edge:
                a, b, m = (*sides[one], one + len(corner))
                if abs(abs(nodes[m] / turn - circle) - radius) > 1e-6 * circle or (nodes[m] / turn).real < circle - 1e-9:
                    continue
                for x, w in ((-np.sqrt(0.6), 5 / 9), (0.0, 8 / 9), (np.sqrt(0.6), 5 / 9)):
                    shape = x * (x - 1) / 2, x * (x + 1) / 2, 1 - x * x
                    gamma = np.angle(sum(s * nodes[j] for s, j in zip(shape, (a, b, m), strict=True)) / turn - circle)
                    push = max(np.cos(gamma - lean), 0.0) * np.exp(1j * gamma) * turn * w
                    for s, j in zip(shape, (a, b, m), strict=True):
                        force[2 * j] += s * push.real
                        force[2 * j + 1] += s * push.imag
            along = turn * np.exp(1j * lean)
            return force / (force[0::2].sum() * along.real + force[1::2].sum() * along.imag)
        loads = [load(k) for k in range(pins)]
        moved = solver.solve(np.concatenate([loads[0], np.zeros(5)]))[:2 * size]
        return np.array([one @ moved for one in loads])

    def test_against_finite_elements(self):
        for circle, radius, outside in ((45.0, 5.0, 60.0), (45.0, 3.5, 55.0)):
            for lean in (0.0, 0.5):
                exact = self.elements(12, circle, radius, outside, lean)
                ring = Ring(body.housing_radius(12, circle, radius), outside, E)
                found = ring.give(2 * np.pi * np.arange(12) / 12, np.full(12, np.cos(lean)), np.full(12, np.sin(lean)),
                                  body.SEAT_SPREAD * radius / circle)[:, 0]
                np.testing.assert_allclose(found, exact, atol=0.1 * np.abs(exact).max())


class BalanceTests(unittest.TestCase):

    def mesh(self, setup, relief=(0.002, 0.001, -0.003, 0.001), positions=6):
        places = Stack(setup, positions)
        return load.relieved_mesh(setup, places, Relief(relief), np.zeros(places.psi.shape))

    def test_forces_torques_and_contacts(self):
        """Every disc is in balance, all discs together carry the torque, and each pin is pressed in as far as turn, shift and
        what gives say."""

        for discs, clearance in ((1, 0.0), (2, 0.0), (2, 0.02), (3, 0.0)):
            setup = setup_of(discs, bodies=dict(output_clearance=clearance))
            mesh = self.mesh(setup)
            for torque in (60e3, 1800.0, -60e3, 0.0):
                state = mesh.balance(torque)
                self.assertTrue(state.converged)
                places, force = mesh.places, state.force
                self.assertTrue((force >= 0).all() and (state.output >= 0).all())
                own = (force * places.lever).reshape(6, discs, 12).sum(-1)
                np.testing.assert_allclose(own.sum(1), torque * discs, atol=abs(torque) * 1e-4 + 2)
                centres = 26 * np.exp(2j * np.pi * np.arange(8) / 8)
                for m, place in enumerate(places.each):
                    holes = centres * np.exp(2j * np.pi * m / (discs * 11))
                    arm = -(np.conj(holes) * place.eccentric[:, None]).imag
                    np.testing.assert_allclose((state.output[:, m] * arm).sum(1), own[:, m], atol=abs(torque) * 1e-4 + 2)
                    part = slice(12 * m, 12 * m + 12)
                    pull = np.stack([(force[:, part] * n[:, part]).sum(1) for n in (places.nx, places.ny)], -1)
                    push = -state.output[:, m].sum(1) * place.eccentric
                    np.testing.assert_allclose(3e5 * state.shift[:, m] + pull, np.stack([push.real, push.imag], -1), atol=0.1)
                # The contacts: turn and shift of the disc less what housing and discs give.
                turn = state.unknowns[:, mesh._turns] / mesh._scale
                shift = np.repeat(state.shift, 12, axis=1)
                depth = (turn * places.lever + shift[..., 0] * places.nx + shift[..., 1] * places.ny - mesh.gap
                         - np.einsum('ipq,iq->ip', mesh._give, force))
                np.testing.assert_allclose(mesh._contact(depth)[0], force, atol=0.1)

    def test_the_turn_is_that_of_the_torque(self):
        """Castigliano: work put in between two torques is the stored energy; here by the turn alone, which must grow with the
        torque and match the work of all forces on their ways."""

        mesh = self.mesh(setup_of(2), relief=(0.0,))
        torques = np.linspace(2e3, 60e3, 30)
        states = [mesh.balance(t) for t in torques]
        turn = np.array([s.turn for s in states])
        self.assertTrue((np.diff(turn, axis=0) > 0).all())
        put_in = (0.5 * (torques[1:] + torques[:-1]) * 2)[:, None] * np.diff(turn, axis=0)

        def stored(s):
            give = np.einsum('ip,ipq,iq->i', s.force, mesh._give, s.force)
            shift = np.repeat(s.shift, 12, axis=1)
            depth = (s.unknowns[:, mesh._turns] / mesh._scale * mesh.places.lever + shift[..., 0] * mesh.places.nx
                     + shift[..., 1] * mesh.places.ny - mesh.gap - np.einsum('ipq,iq->ip', mesh._give, s.force))
            return (mesh._contact(depth)[2].sum(1) + 0.5 * give + 0.5 * 3e5 * (s.shift ** 2).sum((1, 2))
                    + (0.5 * s.output ** 2 / mesh._stiff.reshape(2, -1)).sum((1, 2)))
        np.testing.assert_allclose(put_in.sum(0), stored(states[-1]) - stored(states[0]), rtol=2e-3)

    def test_rigid_bodies_are_the_simple_reducer(self):
        """Without output pins, and with housing and discs that give nothing."""

        setup = setup_of(1, output_pins=0)
        places = Stack(setup, 6)
        gap = Relief((0.002, 0.001, -0.003))(places.psi)
        with mock.patch.object(WholeMesh, "_bodies_give", lambda self: np.zeros((6, 12, 12))):
            whole = WholeMesh(setup, places, gap, places.curvature).balance(60e3)
        simple = replace(setup, bodies=None)
        one = Places(simple, 6)
        plain = Mesh(simple, one, Relief((0.002, 0.001, -0.003))(one.psi), one.curvature).balance(60e3)
        np.testing.assert_allclose(np.sort(whole.force), np.sort(plain.force), rtol=2e-3, atol=0.5)
        np.testing.assert_allclose(whole.turn, plain.turn, rtol=1e-3)

    def test_slopes_of_the_search(self):
        for discs in (1, 2):
            search = load._Search(setup_of(discs, disc_error=0.002))
            x = np.array([2e-3, 1e-3, -5e-4, 7e-4, 2e-4, -3e-4, 1e-4])
            slopes = search.measure(x)[1]
            numeric = np.array([(search.measure(x + h)[0] - search.measure(x - h)[0]) / 2e-7
                                for h in np.eye(len(x)) * 1e-7]).T
            np.testing.assert_allclose(slopes, numeric, atol=5e-3 * np.abs(numeric).max(1, keepdims=True).max())


class ReducerTests(unittest.TestCase):

    def test_what_gives_lowers_the_pressure_and_turns_further(self):
        rigid = make_drive(CycloidalParameters(**SMALL, profile="balanced")).load
        found = {}
        for name, more in (("held", dict(housing_outside="held")), ("free", {}), ("soft", dict(housing_modulus=70.0)),
                           ("one end", dict(output_pin_ends="one"))):
            drive = make_drive(CycloidalParameters(**SMALL, profile="balanced", elasticity="whole", housing_diameter=120.0, **more))
            self.assertTrue(drive.load.converged)
            self.assertEqual(drive.load.largest_play, 0.0)
            found[name] = drive.load
            self.assertLess(drive.load.peak_pressure, rigid.peak_pressure)
        turns = [rigid.turn, *(found[name].turn for name in ("held", "free", "soft"))]
        self.assertEqual(turns, sorted(turns))
        self.assertGreater(found["one end"].turn, found["free"].turn)
        self.assertGreater(found["one end"].output_stress, 5 * found["free"].output_stress)
        self.assertIn("output_pin_force_N", load_data(found["free"]))
        self.assertIn("What gives", "\n".join(report_lines(drive)))

    def test_limits(self):
        for more, text in ((dict(elasticity="whole", bore=0.0), "needs the bore"),
                           (dict(elasticity="whole", housing_diameter=101.0), "behind the seats"),
                           (dict(elasticity="whole", torque=None), "needs the output torque"),
                           (dict(housing_modulus=70.0), "without --cycloid-elasticity whole"),
                           (dict(output_pin_ends="one"), "without --cycloid-elasticity whole"),
                           (dict(elasticity="all"), "must be one of")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                make_drive(CycloidalParameters(**{**SMALL, **more}))


if __name__ == "__main__":
    unittest.main()
