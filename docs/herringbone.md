# Herringbone gears

A herringbone (double helical) gear is two helical gears of opposite hand side by side on one
body. FGPG makes both gears of a pair this way when `herringbone` is on (`--herringbone`, or the
folded section *Herringbone, 3D* of the gear 1 frame in the GUI), and a [rack](rack.md#herringbone) with its pinion too. The 2D section, the DXF and the
transverse values are those of the helical pair; the herringbone shape is in the 3D model, the
STEP files and the report.

No standard gives the shape of a herringbone gear's middle. The helices themselves follow
ISO 21771-1 (the helix, 4.4.7 and Annex E; the transverse section, as for any helical gear).
ISO 6336-1 names the total face width B (with the gap) and the face width of one helix b_B;
FGPG uses those names. The middle zone, the gap depth and the middle relief below are FGPG's
choices.

## Shape

- **Two mirror-image helices:** each gear is symmetric about the middle plane of its face width
  (y = B/2 from face I). The face I half is the helix of the gear's hand (`helix_hand` for gear 1;
  an external mate has the other hand, a ring the same); the face II half is its mirror image.
  Every transverse section is the exact section of the gear, turned about the axis: the section at
  depth y takes the helix turn at e(y) = B/2 - |y - B/2| (`model3d.herringbone_depth`).
- **Both gears' middle planes coincide.** With different face widths the axial offset of gear 2
  must be (b1 - b2)/2 (FGPG refuses any other offset: an offset takes up the backlash on opposite
  flanks of the two halves, about offset x tan β along the pitch circle, and then the halves
  interfere). A herringbone pair cannot be put together by sliding one gear along the axis.
- **With a gap** (`herringbone_gap` > 0, for the hob's or grinding wheel's run-out): each helix is
  b_B = (B - gap)/2 wide and can be hobbed. The gap's bottom is a cylinder `herringbone_groove_depth`
  below the root circle (default 0.25 m_n; above the root circle of a ring gear). Its width for the
  run-out is not checked.
- **Without a gap** (`herringbone_gap` = 0, as a shaper or a machining centre cuts it): the halves
  meet in the middle. With `herringbone_round` = 0 the flank lines meet at a sharp corner (as a
  Sykes-type shaper cuts it). With `herringbone_round` = L > 0 the helix turns back along a smooth
  curve over L either side of the middle plane:

  e = B/2 - 3L/8 - 3 d^2/(4L) + d^4/(8 L^3)   for d = |y - B/2| < L,

  which meets the straight helix at d = L with the same value, slope and second derivative (0).
  The helix angle and the rate at which it changes are therefore continuous, and the loft through
  the sections follows the true flank within 0.01 µm in and around the zone. The mate uses the same
  curve with its own hand, so the pair's sections are in mesh at every depth (the same travel along
  both pitch circles): rounding the *path* keeps every section an exact involute, unlike rounding
  the flank itself.

  A parabola over ±L (slope continuous only) has 2/3 of the quartic's curvature at the middle, so
  it lets a ball end mill 1.5 times as large through for the same L, but it gives up L/2 instead of
  3L/8 of the turn and its curvature jumps at the joins. For the same end mill the quartic needs a
  zone 1.5 times as long and gives up about 12 % more overlap. The quartic was chosen for the
  continuous curvature (no step in the flank's curvature or in the machine's acceleration at the
  joins); the loft is accurate with either, as it is split at the joins.

## Solid and frame

- **Middle plane z = 0:** a herringbone gear's own frame (`<name>_gear1.step`, `_gear2.step`) has
  its middle plane, where the helix angle changes sign, at z = 0; face I is at z = B/2 and face II
  at z = -B/2. Everything along the face width (gap, rounded zone, middle relief, section stations)
  is placed symmetrically about it. In `<name>.step` both gears' middle planes are at z = 0.
- **Symmetric by construction, one solid:** the faces of the face I half (end face, lofted teeth,
  bore or rim, half of the gap) are built once and mirrored about z = 0, and all the faces are sewn
  into one closed solid: no face lies in the middle plane, and the gap version is one body through
  the core. With a rounded middle, the teeth's faces next to the middle plane are one loft through
  it, over stations mirrored about it, so the flank has no seam edge in the middle plane; the solid
  is symmetric there to about 1e-13 mm. The lofted pieces meet at the ends of the rounded zone
  (z = ±L), as the pieces of any lofted FGPG gear meet at a change of its modifications: tangent
  there within about 0.01° (0.008° in the tests). One loft over the whole width was tried and
  gives up to 1 µm error near the faces (the stations are unevenly spaced), so the pieces stay.
  With a sharp apex the mirrored faces meet at the apex's corner by design.
- **Accuracy:** between the lofted sections, in the rounded zone and at its joins, the solid is
  within 0.01 µm of the true sections (about 0.003 µm next to the joins in the tests).

## What the middle zone changes

- **Helix angle:** in the zone the helix angle falls to 0 at the middle plane with the transverse
  section unchanged, so the normal module, normal pressure angle and normal tooth thickness are the
  nominal ones only outside it.
- **Overlap ratio:** ε_β is that of one helix (ISO 6336), over b_B less 3L/8 for the rounded middle,
  which turns less. The load is carried by both helices: the contact stress and the load capacity
  use 2 b_B (B - gap), and the sum of the contact lines is twice that of one helix.
- **Curvature for a ball end mill:** at the middle plane the axis and the profile are the flank's
  principal directions, and the curvature along the axis is 1.5 tan β cos α_t / L at every radius
  (a flank point at radius r_y moves along the pitch-line direction with acceleration
  r_y e'' tan β / r, and its normal component is r_y cos α_y = r_b times that over r_y). A ball end
  mill that cuts the concave flank there needs a radius below L / (1.5 tan β cos α_t); the report
  gives this radius and warns when `mating_tool_radius` does not fit. The tooth space and fillet
  must fit the tool too (the machining-centre checks, made on one helix).

## Flank line modifications (crowning)

Crowning and the other flank line modifications of ISO 21771-1, 8.4 act on each helix as on a
helical gear of width b_B: they are given over b_B from the helix's outer face (ISO's face I of
that helix; face II is the middle plane, or the gap's edge) and mirrored about the middle plane, so
the crowning of both helices opens the backlash towards the middle by itself. Two mirrored crowning
curves would meet at the middle plane with a kink (a parabola of height C over b_B ends with slope
4C/b_B); within the rounded zone the amount is instead the quadratic in the distance d from the
middle plane with the helix's amount and slope at d = L and slope 0 at d = 0. The flank is then
tangent-continuous, material only comes off, and the amount at the middle plane is a little below
the plain crowning value: A(L) - A'(L) L/2 against A(0) (the report gives both). With a sharp apex
there is no zone to smooth in, and the mirrored amounts meet at the apex.

A triangular end relief (8.5.2) is constant along the lines of contact of the face I helix and mirrored
too. It follows the turn of each section, e(y) included, so it needs no smoothing of its own: where the
turn has slope 0 at the middle plane, so has the relief.

## Middle relief (backlash at the middle)

With halves that meet, the exact shape is in contact up to the middle plane, where an error in
making or assembly would touch first. `herringbone_relief` C (mm, default 0) takes material off
both flanks of both gears there: C (1 - (d/l)^2)^2 normal to the involute in the transverse plane,
C at the middle plane and falling with slope 0 to 0 at d = l (`herringbone_relief_length`, default
the rounding L). It is the same either side of the middle plane, and every section keeps its
involute (each flank is turned by C / r_b). The backlash at the middle plane grows by 2C. It adds
to the crowning (the amounts add up, ISO 21771-1, 8.6), as an extra amount at the middle only.

## Checks (`tests/test_herringbone.py`)

- Turn symmetric about the middle plane; face I half the plain helix; quartic continuous to the
  second derivative at the joins; mates travel equally along their pitch circles (equal and
  unequal face widths, ring gear).
- No overlap of the two sections through one pitch of rotation at heights across the rounded
  zone and its joins, and the gap that of the face I pair at the same mesh position (wider by 2C
  with a middle relief).
- Crowning of each helix: symmetric, the helix's own amount outside the zone, slope 0 at the
  middle plane and tangent-continuous at the joins; the crowned pair clears through the mesh cycle.
- Solids: one valid solid, no face in the middle plane, the right volume; sections between the
  lofted ones within 0.01 µm, inside the zone and at its joins (plain and crowned); sections at z and
  -z the same, halves of equal volume, mirrored surface points on the surface (with and without a
  gap, ring, relief, crowned); the placed pair does not touch and comes as close as the drawn
  sections; re-read from STEP: one solid per gear, valid, same volume and still symmetric.
- The machining-centre check and tool path cover one helix; the middle zone is not in them.
- A staggered herringbone (halves offset by half a pitch) is left out: it is not symmetric about
  the middle plane.
