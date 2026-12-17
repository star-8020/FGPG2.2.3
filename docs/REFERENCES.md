# References

FGPG implements methods described in the documents below. The documents themselves are
copyrighted and are not included in this repository. Obtain them from their publishers.

| Document | Author / publisher | Year | Used for | Where to obtain |
|---|---|---|---|---|
| *Determining the Shaper Cut Helical Gear Fillet Profile*, Gear Technology, September/October 2006, pp. 57–67 | George Lian; published in Gear Technology with the permission of the copyright holder, the American Gear Manufacturers Association (AGMA) | 2006 | Shaper-cutter root fillet (`shaper_trochoid`); its table 1 is compared in the README | Gear Technology magazine archive, https://www.geartechnology.com |
| *Form Diameter of Gears*, Gear Technology, May/June 1989 (equation 2) | Harlan Van Gerpen, C. Kent Reece | 1989 | Start of involute of a shaper-cut gear, used to check `shaper_trochoid` (`tests/test_shaper_fillet.py`) | Gear Technology magazine archive, https://www.geartechnology.com |
| *Gear Technical Reference*, "Calculation of Gear Dimensions" (tables 4.3, 4.6, 4.7) and the article on internal ring gears | KHK (Kohara Gear Industry) | online | Worked examples in `tests/test_external_references.py`; internal-gear interference conditions (involute, trochoid and trimming interference) | https://khkgears.net |
| *Gear Technical Reference*, "Gear Tooth Thickness" (tables 5.10, 5.13, 5.14, 5.17, 5.18: span measurement, ideal pin diameter, measurement over and between pins) | KHK (Kohara Gear Industry) | online | Inspection dimensions (`core/inspection.py`) and the worked examples in `tests/test_inspection.py` | https://khkgears.net; table numbers as in KHK's PDF edition of the *Gear Technical Reference* |
| *Elements of Metric Gear Technology*, section 5.2 (c) "Trimming interference", equations 5-9 and 5-10, tables 5-3a and 5-3b | SDP/SI (Stock Drive Products / Sterling Instrument) | online | Radial assembly (trimming interference) check of internal pairs (`gear_math.trimming_margin`) and the table checks in `tests/test_external_references.py` | https://www.sdp-si.com (technical section of the D805/D815 catalogues) |
| ISO 21771-1:2024, *Gears — Cylindrical involute gears and gear pairs — Part 1: Concepts and geometry* (clauses 5.3.8, 5.5.2, 5.5.5, 11 and Annex A) | ISO | 2024 | Terms and fillet geometry of the mating-optimised fillet (`core/mating_fillet.py`): circular-arc fillet and full root radius, root form diameter, start of active profile, form over dimension, tip clearance; start of involute of a shaper-cut gear (clause 11) in `tests/test_shaper_fillet.py` | ISO store, https://www.iso.org, or a national standards body |
| ISO 6336-3:2019, *Calculation of load capacity of spur and helical gears — Part 3: Calculation of tooth bending strength* (method B) | ISO | 2019 | Form factor and stress correction factor used to compare fillets (`core/root_strength.py`) | ISO store, https://www.iso.org |
| AGMA 918-A93, *A Summary of Numerical Examples Demonstrating the Procedures for Calculating Geometry Factors for Spur and Helical Gears* (AGMA Information Sheet) | American Gear Manufacturers Association | 1993 | Worked examples (tables 2B and 8B) in `tests/test_external_references.py` | AGMA store, https://www.agma.org |

Version notes: AGMA 918-A93 is the 1993 edition (suffix A93). Check the AGMA store for the
current status of the document before relying on it.
