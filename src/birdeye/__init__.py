"""birdeye -- automatic bird-eye focus culling (local, offline, macOS).

Analyses RAW / JPG photos in a folder one by one: finds the bird, locates the
eye, assigns a 0-100 focus score and one of three grades (Sharp / Check / Blurry),
skips frames that are not birds (No bird),
and can produce an HTML report, a CSV manifest and XMP rating sidecars
(original files are never modified).
"""

__version__ = "1.5.0"
